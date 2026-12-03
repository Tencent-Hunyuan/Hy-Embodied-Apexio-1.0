"""checkpoint init: every mapped field takes its pose100 slot, the rest start at 0; cameras keep the pretrained
weights of the camera they name (G2: all three unchanged; a head-only body: the head's), others start fresh.

The trainer's step arithmetic and start checks, on CPU.

A run directory carries the cognition_sys1 processor it trained with, and loading the run uses that copy.

Every rank runs in rank 0's run directory, by its absolute path, and a run started in the same second takes the next
name; a rank that does not see the directory, or finds another resume state, stops every rank (two gloo ranks). Every
rank's log lines name it.

Absent cameras as the pretraining saw them: ``skip_absent_views`` / ``mask_absent_cameras`` True drop them, False
keeps them (black images in the cognition_sys1 chat; black-image tokens among the attention keys)."""

import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from omegaconf import OmegaConf

from apexio_peraction.data.embodiment import load_embodiment
from apexio_peraction.model.cognition_sys1 import (
    PROCESSOR_DIR,
    VLMCollator,
    use_pretrained_processor,
    use_run_processor,
)
from apexio_peraction.model.config import CognitionSys1Config
from apexio_peraction.model.core import PerActionCore
from apexio_peraction.train.optim import accumulation_windows, opt_steps_at
from apexio_peraction.train.pretrain_slicing import slice_cameras, slice_state_dict
from apexio_peraction.train.run_dir import create_run_dir, save_cognition_sys1_processor

HIDDEN, WIDTH, C, TOKENS = 4, 6, 5, 16  # a 4x4 camera grid: wrists 2x2-merged to 4 tokens
G2 = load_embodiment("agibot_g2_eef")
DEC = "peraction.query_decoder."


def _pretrained(dim=100):
    cols = torch.arange(dim, dtype=torch.float32).expand(HIDDEN, dim).clone()  # input column j holds j
    sd = {f"peraction.{n}.weight": cols.clone() for n in ("action_in", "action_cond_in", "state_in", "state_tgt_in")}
    for n in ("action_out", "state_out"):
        sd[f"peraction.{n}.weight"] = cols.T.clone()  # output row j holds j
        sd[f"peraction.{n}.bias"] = torch.arange(dim, dtype=torch.float32)
    sd["peraction.other.weight"] = torch.ones(3)
    sd["peraction.camera_embed"] = torch.arange(3, dtype=torch.float32)[:, None].expand(3, HIDDEN).clone()
    for i in range(3):
        sd[f"{DEC}cur_in.{i}.weight"], sd[f"{DEC}cur_in.{i}.bias"] = (
            torch.full((WIDTH, C), i + 1.0),
            torch.full((WIDTH,), i + 1.0),
        )
        sd[f"{DEC}out.{i}.weight"], sd[f"{DEC}out.{i}.bias"] = (
            torch.full((C, WIDTH), i + 1.0),
            torch.full((C,), i + 1.0),
        )
    sd[f"{DEC}pos"] = torch.arange(TOKENS + 4 + 4, dtype=torch.float32)[:, None].expand(-1, WIDTH).clone()
    return sd


def _body(cameras):

    from apexio_peraction.data.embodiment import CONFIG_DIR

    spec = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "agibot_g2_eef.yaml"))
    return load_embodiment({**spec, "cameras": cameras})


def _cams(sd, emb):
    return slice_cameras(sd, emb, tokens=TOKENS, merge=2, num_future=1)


def test_g2_dims_take_the_pose100_hand_slots():
    out = slice_state_dict(_pretrained(), G2)
    left, right = torch.arange(7, 16, dtype=torch.float32), torch.arange(47, 56, dtype=torch.float32)  # xyz + rot6d
    action = torch.zeros(G2.action_dim)
    action[0:9], action[9:18], action[18], action[19] = left, right, 16, 56  # apertures
    state = torch.zeros(G2.state_dim)
    state[0:9], state[15:24], state[39], state[40] = left, right, 16, 56
    assert torch.equal(out["peraction.action_in.weight"][0], action)
    assert torch.equal(out["peraction.state_tgt_in.weight"][0], state)
    assert torch.equal(out["peraction.action_out.weight"][:, 0], action)
    assert torch.equal(out["peraction.state_out.bias"], state)
    assert torch.equal(out["peraction.other.weight"], torch.ones(3))


def test_robotwin_6_joint_arms_take_the_first_joint_slots():
    emb = load_embodiment("robotwin_joint14")
    out = slice_state_dict(_pretrained(), emb)
    # pose100 index of each arm's 6 joints (first 6 of 7 slots) and aperture
    want = torch.tensor([0, 1, 2, 3, 4, 5, 16, 40, 41, 42, 43, 44, 45, 56], dtype=torch.float32)
    assert torch.equal(out["peraction.action_in.weight"][0], want)
    assert torch.equal(out["peraction.state_out.bias"], want)


def test_torso_joints_and_lift_pose100_slots():
    spec = {
        "name": "humanoid_torso",
        "cameras": {"head": {"video": "v"}},
        "state": [["torso", 3, "joint_position"], ["lift", 1, "other"]],
        "action": [["torso", 3, "joint_position"], ["lift", 1, "other"]],
        "pretrain_slots": {"torso": "torso_joints", "lift": "torso_lift"},
    }
    out = slice_state_dict(_pretrained(), load_embodiment(spec))
    want = torch.tensor([29, 30, 31, 39], dtype=torch.float32)
    assert torch.equal(out["peraction.action_in.weight"][0], want)
    assert torch.equal(out["peraction.state_out.bias"], want)


def test_a_field_longer_or_a_pose_shorter_than_its_slot_is_refused():
    spec = {
        "name": "x",
        "cameras": {"head": {"video": "v"}},
        "state": [["j", 8, "joint_position"], ["p", 9, "eef_pose"]],
        "action": [["j", 8, "joint_position"]],
    }
    with pytest.raises(ValueError, match="not a 8-D"):
        slice_state_dict(_pretrained(), load_embodiment({**spec, "pretrain_slots": {"j": "left_arm_joints"}}))
    spec = {**spec, "state": [["h", 6, "other"]], "action": [["h", 6, "other"]]}
    with pytest.raises(ValueError, match="not a 6-D"):
        slice_state_dict(_pretrained(), load_embodiment({**spec, "pretrain_slots": {"h": "left_eef_pose"}}))


@pytest.mark.parametrize("name", ["s_qwen35", "nano_hy05", "s_hy05", "m_hy05"])
def test_the_model_config_is_composed_as_hydra_does(name):
    hydra = pytest.importorskip("hydra")

    from apexio_peraction.train.pretrain_slicing import MODEL_DIR, load_model_config

    with hydra.initialize_config_dir(config_dir=str(MODEL_DIR.parent), version_base=None):
        want = hydra.compose("train", overrides=["embodiment=agibot_g2_eef", f"model={name}"]).model
    assert OmegaConf.to_container(load_model_config(name)) == OmegaConf.to_container(want)


@pytest.mark.parametrize("exp, emb", [("g2", "agibot_g2_eef"), ("robotwin", "robotwin_joint14")])
def test_experiment_recipes_compose_in_hydra(exp, emb):
    hydra = pytest.importorskip("hydra")

    from apexio_peraction.train.pretrain_slicing import MODEL_DIR

    with hydra.initialize_config_dir(config_dir=str(MODEL_DIR.parent), version_base=None):
        cfg = hydra.compose("train", overrides=[f"+experiment={exp}"])
    assert cfg.embodiment.name == load_embodiment(emb).name
    assert cfg.model.cognition_sys1.kind == "qwen"
    # RoboTwin's budget (examples/benchmarks/robotwin): 50 epochs, no step cap; a real robot: min(35000 steps, 10 epochs)
    budget = (50, None) if exp == "robotwin" else (10, 35000)
    assert (cfg.training.num_epochs, cfg.training.max_steps) == budget


def test_an_80_d_checkpoint_is_refused():
    with pytest.raises(ValueError, match="expected 100"):
        slice_state_dict(_pretrained(80), G2)


def test_g2_cameras_keep_every_pretrained_weight():
    sd = _pretrained()
    out = _cams(sd, G2)
    assert out.keys() == sd.keys() and all(torch.equal(out[k], sd[k]) for k in sd)


def test_a_head_only_body_keeps_the_head():
    out = _cams(_pretrained(), _body({"head": {"video": "observation.images.head", "pretrain": "head"}}))
    assert torch.equal(out["peraction.camera_embed"], torch.zeros(1, HIDDEN))
    assert torch.equal(out[f"{DEC}cur_in.0.weight"], torch.full((WIDTH, C), 1.0)) and f"{DEC}cur_in.1.weight" not in out
    assert torch.equal(out[f"{DEC}pos"], _pretrained()[f"{DEC}pos"][:TOKENS])


def test_a_new_camera_starts_fresh_and_a_merge_mismatch_is_refused():
    out = _cams(
        _pretrained(),
        _body(
            {"front": {"video": "v.front"}, "gripper": {"video": "v.grip", "merge": True, "pretrain": "right_wrist"}}
        ),
    )
    assert out["peraction.camera_embed"].shape == (2, HIDDEN) and torch.equal(
        out["peraction.camera_embed"][1], torch.full((HIDDEN,), 2.0)
    )
    assert not out[f"{DEC}out.0.weight"].any() and torch.equal(out[f"{DEC}out.1.weight"], torch.full((C, WIDTH), 3.0))
    assert out[f"{DEC}pos"].shape == (TOKENS + 4, WIDTH) and torch.equal(
        out[f"{DEC}pos"][TOKENS:], _pretrained()[f"{DEC}pos"][TOKENS + 4 :]
    )
    with pytest.raises(ValueError, match="same merge"):
        _cams(_pretrained(), _body({"head": {"video": "v", "merge": True, "pretrain": "head"}}))


def test_opt_steps_follow_the_accumulation_windows():
    """10 batches an epoch, 4 per window: windows of 4, 4, 2, so 3 optimizer steps an epoch, not 2.5."""
    batches, grad_accum, steps = 10, 4, 0
    for global_step in range(1, 3 * batches + 1):
        epoch_batch = (global_step - 1) % batches
        windows = accumulation_windows(range(batches), 0, grad_accum, len)
        steps += next(itertools.islice(windows, epoch_batch, None))[3]  # sync = an optimizer step at this batch
        assert opt_steps_at(global_step, batches, grad_accum) == steps, global_step
    assert steps == 9


def test_the_logged_lr_is_the_base_lr_not_cognition_sys1s_scaled_one():
    from types import SimpleNamespace

    from apexio_peraction.train.optim import base_lr

    groups = [{"name": "cognition_sys1", "lr": 3.5e-6}, {"name": "peraction", "lr": 3.5e-5}]
    assert base_lr(SimpleNamespace(param_groups=groups)) == 3.5e-5


def test_the_reader_and_the_model_read_one_image_size():

    from apexio_peraction.cli.train import check_image_size

    cfg = OmegaConf.create(
        {
            "model": {"vision": {"image_height": 192, "image_width": 256}},
            "data": {"image_height": 192, "image_width": 256},
        }
    )
    check_image_size(cfg)
    cfg.data.image_width = 320
    with pytest.raises(ValueError, match="192x320"):
        check_image_size(cfg)


class StubProcessor:
    def __init__(self) -> None:
        self.saved = 0

    def save_pretrained(self, path) -> None:
        self.saved += 1
        Path(path).mkdir()
        (Path(path) / "tokenizer.json").write_text("{}")


def test_training_writes_the_processor_once(tmp_path):
    processor = StubProcessor()
    model = SimpleNamespace(cognition_sys1=SimpleNamespace(processor=processor))
    save_cognition_sys1_processor(str(tmp_path), model)
    save_cognition_sys1_processor(str(tmp_path), model)
    assert processor.saved == 1 and (tmp_path / PROCESSOR_DIR / "tokenizer.json").is_file()


def test_a_cognition_sys1_without_processor_writes_nothing(tmp_path):
    save_cognition_sys1_processor(str(tmp_path), SimpleNamespace(cognition_sys1=SimpleNamespace()))
    assert not (tmp_path / PROCESSOR_DIR).exists()


def test_a_run_started_in_the_same_second_takes_the_next_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first, second = (create_run_dir("runs", "2026-01-01_00-00-00") for _ in range(2))
    assert first == str(tmp_path / "runs" / "2026-01-01_00-00-00")
    assert second == f"{first}_2" and Path(second).is_dir()


def _setup_run_dir_as(rank, tmp):
    """Rank ``rank`` of two (gloo) runs ``Trainer.setup_run_dir`` in each case below and records what it returned or
    raised in ``<tmp>/<case>_rank<rank>.json``."""
    import datetime
    import json
    import os

    import torch.distributed as dist

    from apexio_peraction.train.trainer import Trainer

    timeout = datetime.timedelta(seconds=60)  # a rank left waiting fails the test instead of hanging it
    dist.init_process_group("gloo", init_method=f"file://{tmp}/store", rank=rank, world_size=2, timeout=timeout)
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(is_main_process=rank == 0),
        architecture=SimpleNamespace(),
        dataset=None,
        _hsdp=False,
        cfg=OmegaConf.create({"training": {"output_path": "runs"}}),
    )
    isfile = os.path.isfile
    for case, cwd, resume in (
        ("cwd", f"node{rank}", None),  # each node launched from another working directory
        ("blind", "node0", None),  # rank 1 does not see what rank 0 writes
        ("resume", f"node{rank}", "runs/old"),  # the relative resume path holds a state on rank 0's side only
    ):
        os.chdir(os.path.join(tmp, cwd))
        if case == "blind" and rank == 1:
            os.path.isfile = lambda p: not p.endswith("config.yaml") and isfile(p)
        try:
            out = {"returned": Trainer.setup_run_dir(trainer, False, resume)}
        except Exception as e:
            out = {"raised": f"{type(e).__name__}: {e}"}
        os.path.isfile = isfile
        with open(os.path.join(tmp, f"{case}_rank{rank}.json"), "w", encoding="utf-8") as f:
            json.dump(out, f)
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def two_ranks(tmp_path_factory):
    """``{case: [rank 0's outcome, rank 1's]}`` of ``_setup_run_dir_as``."""
    import json

    import torch.multiprocessing as mp

    tmp = tmp_path_factory.mktemp("ranks")
    (tmp / "node1").mkdir()
    state = tmp / "node0" / "runs" / "old" / "accel_state_step_10"
    state.mkdir(parents=True)
    (state / "trainer_state.json").write_text("{}")
    mp.spawn(_setup_run_dir_as, args=(str(tmp),), nprocs=2)
    cases = ("cwd", "blind", "resume")
    return {case: [json.loads((tmp / f"{case}_rank{r}.json").read_text()) for r in (0, 1)] for case in cases}


def test_every_rank_runs_in_rank_0s_run_dir_whatever_its_working_directory(two_ranks):
    (run_dir, state), other = (outcome["returned"] for outcome in two_ranks["cwd"])
    assert other == [run_dir, None] and state is None
    assert Path(run_dir).is_absolute() and (Path(run_dir) / "config.yaml").is_file()


def test_a_rank_that_does_not_see_the_run_dir_stops_every_rank(two_ranks):
    for outcome in two_ranks["blind"]:
        assert outcome["raised"].startswith("RuntimeError: ranks [1] do not see"), outcome


def test_ranks_that_find_different_resume_states_stop_together(two_ranks):
    for outcome in two_ranks["resume"]:
        assert outcome["raised"].startswith("RuntimeError: ranks [1] find another resume state"), outcome


def test_every_rank_names_itself_in_its_log_lines(monkeypatch):
    hydra = pytest.importorskip("hydra")
    import logging

    from apexio_peraction.train.pretrain_slicing import MODEL_DIR

    monkeypatch.setenv("RANK", "11")
    with hydra.initialize_config_dir(config_dir=str(MODEL_DIR.parent), version_base=None):
        cfg = hydra.compose("train", overrides=["embodiment=agibot_g2_eef"], return_hydra_config=True)
    line = logging.Formatter(cfg.hydra.job_logging.formatters.simple.format).format(
        logging.LogRecord("x", logging.INFO, __file__, 0, "hello", None, None)
    )
    assert "[rank 11][x][INFO] - hello" in line


def test_every_node_logs_its_launch_into_its_own_hydra_directory(monkeypatch):
    """Two nodes started in the same second on a shared disk wrote one ``.hydra/`` and one of them died (EEXIST)."""
    hydra = pytest.importorskip("hydra")

    from apexio_peraction.train.pretrain_slicing import MODEL_DIR

    monkeypatch.setenv("GROUP_RANK", "1")
    with hydra.initialize_config_dir(config_dir=str(MODEL_DIR.parent), version_base=None):
        cfg = hydra.compose("train", overrides=["embodiment=agibot_g2_eef"], return_hydra_config=True)
    assert cfg.hydra.run.dir.endswith("_node1") and cfg.hydra.run.dir.startswith("outputs/")


def _cfg(processor_path=None):
    sys1 = {"model_path": "Qwen/Qwen3.5-2B", **({"processor_path": processor_path} if processor_path else {})}
    cfg = OmegaConf.create({"cognition_sys1": sys1})
    OmegaConf.set_struct(cfg, True)  # a Hydra config: the key may be new to it
    return cfg


def _init(tmp_path, pretrained_dir):
    import torch
    from safetensors.torch import save_file

    path = str(tmp_path / "init.safetensors")
    save_file(
        {"w": torch.zeros(1)}, path, metadata={} if pretrained_dir is None else {"pretrained_dir": pretrained_dir}
    )
    return path


def test_post_training_finds_the_pretrained_directorys_processor(tmp_path):
    (tmp_path / "pre" / PROCESSOR_DIR).mkdir(parents=True)
    cfg = _cfg()
    use_pretrained_processor(cfg, _init(tmp_path, str(tmp_path / "pre")))
    assert cfg.cognition_sys1.processor_path == str(tmp_path / "pre" / PROCESSOR_DIR)


def test_an_explicit_processor_path_or_no_record_keeps_the_config(tmp_path):
    (tmp_path / "pre" / PROCESSOR_DIR).mkdir(parents=True)
    explicit = _cfg("mine")
    use_pretrained_processor(explicit, _init(tmp_path, str(tmp_path / "pre")))
    assert explicit.cognition_sys1.processor_path == "mine"
    unrecorded = _cfg()
    use_pretrained_processor(unrecorded, _init(tmp_path, None))
    assert OmegaConf.select(unrecorded, "cognition_sys1.processor_path") is None


def test_post_training_reads_the_encoder_the_pretrained_directory_ships(tmp_path):
    (tmp_path / "pre" / "umt5-small-trim32k").mkdir(parents=True)
    bundled = OmegaConf.create({"cognition_sys1": {"model_path": "umt5-small-trim32k", "processor_path": "mine"}})
    use_pretrained_processor(bundled, _init(tmp_path, str(tmp_path / "pre")))
    assert bundled.cognition_sys1.model_path == str(tmp_path / "pre" / "umt5-small-trim32k")
    assert bundled.cognition_sys1.processor_path == "mine"
    hub = _cfg()
    use_pretrained_processor(hub, _init(tmp_path, str(tmp_path / "pre")))
    assert hub.cognition_sys1.model_path == "Qwen/Qwen3.5-2B"


def test_a_moved_pretrained_directory_is_an_error_not_another_processor(tmp_path):
    with pytest.raises(FileNotFoundError, match="gone"):
        use_pretrained_processor(_cfg(), _init(tmp_path, str(tmp_path / "moved")))


@pytest.mark.parametrize("in_run", [True, False])
def test_loading_a_run_uses_its_processor(tmp_path, in_run):
    if in_run:
        (tmp_path / PROCESSOR_DIR).mkdir()
    cfg = _cfg()
    use_run_processor(cfg, str(tmp_path))
    got = OmegaConf.select(cfg, "cognition_sys1.processor_path")
    assert got == (str(tmp_path / PROCESSOR_DIR) if in_run else None)


class StubEncoder:
    """One 1x2x2 image grid per shown image, as the processor's outputs are split per sample."""

    def __init__(self, skip: bool) -> None:
        self.cfg = CognitionSys1Config(skip_absent_views=skip)

    def __call__(self, images, prompts, *, augment, shown, names):
        n = images.shape[0] * images.shape[1] if shown is None else int(shown.sum())
        return {
            "input_ids": torch.zeros(images.shape[0], 3, dtype=torch.long),
            "pixel_values": torch.zeros(n * 4, 2),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * n),
        }


@pytest.mark.parametrize("skip, images_per_sample", [(True, [1, 3]), (False, [3, 3])])
def test_the_cognition_sys1_sees_absent_views_only_when_not_skipped(skip, images_per_sample):
    samples = [
        {
            "cognition_sys1_images": torch.zeros(3, 3, 4, 4, dtype=torch.uint8),
            "instruction": "p",
            "camera_mask": torch.tensor(m),
        }
        for m in ([True, False, False], [True, True, True])
    ]
    out = VLMCollator(StubEncoder(skip), augment=False)(samples)
    assert [len(s["cognition_sys1_inputs"]["image_grid_thw"]) for s in out] == images_per_sample


@pytest.mark.parametrize("mask", [True, False])
def test_absent_camera_tokens_are_hidden_only_when_masked(mask):
    layout = SimpleNamespace(length=6, blocks=[SimpleNamespace(name="v_ctx", start=0, end=6)])  # 2 frames x 3 tokens
    model = SimpleNamespace(
        cfg=SimpleNamespace(vision=SimpleNamespace(mask_absent_cameras=mask)), cam_tokens=(2, 1), frame_tokens=3
    )
    keys = PerActionCore._camera_keys(model, {"camera_mask": torch.tensor([[True, False]])}, layout, "cpu")
    if mask:
        assert keys[0, 0, 0].tolist() == [True, True, False, True, True, False]
    else:
        assert keys is None


def test_pad_batch_cycles_samples():
    from apexio_peraction.train.prediction_visualizer import pad_batch

    assert pad_batch([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert pad_batch([1, 2], 0) == [1, 2]
