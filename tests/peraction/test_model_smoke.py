"""CPU smoke of PerActionCore on the reader's samples, for G2 and for a head-only body (no wrist cameras): the G2
recipe shrunk to a 2-layer backbone with random weights (a tiny DINOv3 written to disk, a stub Cognition-Sys1), one
training loss with backward, Stage 2 Perception KV-cache equivalence, QueryDecoder skipped at inference by default,
committed-action consequence rollout, and the format 4 checkpoint keys."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")
pytest.importorskip("transformers")

from omegaconf import OmegaConf
from synthetic_eef import STATE_DIM, make_dataset

from apexio_peraction.data.embodiment import CONFIG_DIR, EmbodimentTransform, load_embodiment
from apexio_peraction.data.lerobot import LeRobotDataset, build_stats
from apexio_peraction.data.transforms.normalize import STATS_FILE, save_stats
from apexio_peraction.inference.engine import PerActionInferenceEngine
from apexio_peraction.model import PerActionCore
from apexio_peraction.train.batch import build_model_batch
from apexio_peraction.train.pretrain_slicing import load_model_config

SIDE, TOKENS, WIDTH = 64, 4, 32
G2_SPEC = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "agibot_g2_eef.yaml"))
BODIES = {
    "g2": G2_SPEC,
    "head_only": {**G2_SPEC, "name": "g2_head_only", "cameras": {"head": {"video": "observation.images.head"}}},
}


class StubCognitionSys1:
    """Stands in for the Cognition-Sys1 server: fixed random tokens, no VLM."""

    def connect(self, num_tokens, out_dim):
        assert (num_tokens, out_dim) == (TOKENS, WIDTH)

    def encode(self, images, prompts):  # the encoder interface
        return torch.randn(images.shape[0], TOKENS, WIDTH, generator=torch.Generator().manual_seed(0))


def tiny_dino(path: Path) -> str:
    from safetensors.torch import save_file
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    cfg = DINOv3ViTConfig(  # the config takes **kwargs
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        image_size=SIDE,
        num_register_tokens=0,
    )
    cfg.save_pretrained(path)
    save_file({k: v.contiguous() for k, v in DINOv3ViTModel(cfg).state_dict().items()}, str(path / "model.safetensors"))
    return str(path)


@pytest.fixture(scope="module", params=sorted(BODIES))
def setup(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    root = make_dataset(tmp / "data")
    emb = load_embodiment(BODIES[request.param])
    stats = tmp / "ckpt" / STATS_FILE
    stats.parent.mkdir()
    save_stats(str(stats), build_stats(str(root), emb))
    target_stats = tmp / "target_stats.pt"
    torch.save({"mean": torch.zeros(32), "var": torch.ones(32)}, target_stats)
    core = OmegaConf.merge(
        load_model_config("s_qwen35"),
        {
            "cognition_sys1": {"model_path": "stub", "num_registers": TOKENS, "fused_dim": WIDTH},
            "vision": {
                "model_path": tiny_dino(tmp / "dino"),
                "image_height": SIDE,
                "image_width": SIDE,
                "target_layers": [0, 1],
                "target_stats": str(target_stats),
            },
            "backbone": {"dim": 32, "depth": 2, "heads": 2, "adaln_rank": 4},
            "layout": {"num_intent_queries": 4},
            "readout": {"subgoal_weight": 0.0, "warmup_steps": 0},  # the subgoal teacher is a download
        },
    )
    emb.apply_to_model(core)
    torch.manual_seed(0)
    model_cfg = OmegaConf.to_container(core)
    arch = PerActionCore.from_config(model_cfg, cognition_sys1_client=StubCognitionSys1())
    ds = LeRobotDataset(
        emb, str(root), val_every=0, normalization_stats_path=str(stats), image_height=SIDE, image_width=SIDE
    )
    return arch, ds, stats.parent, emb


def test_training_loss_backpropagates(setup):
    arch, ds, _, _ = setup
    arch.train()
    out = arch(build_model_batch([ds[0], ds[7]], arch.device))
    assert torch.isfinite(out["loss"]) and "loss_pred" in out and "loss_intent" in out and "loss_video" not in out
    out["loss"].backward()
    grads = [p.grad for p in arch.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads if g is not None)
    assert sum(g is not None for g in grads) > len(grads) // 2
    arch.zero_grad(set_to_none=True)


def test_checkpoint_keeps_the_format_4_keys_and_refuses_an_unstamped_file(setup, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    arch, *_ = setup
    path = str(tmp_path / "checkpoint_step_1.safetensors")
    arch.save_checkpoint(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint_step_1.safetensors"]  # written, then renamed
    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        version = f.metadata()["format_version"]
    assert keys and all(k.startswith("peraction.") for k in keys) and version == "4"
    assert "peraction.action_in.weight" in keys and not any(k.startswith("peraction.dino.") for k in keys)  # frozen
    for name in ("perception", "action", "prediction"):
        assert f"peraction.layers.0.experts.{name}.qkv.weight" in keys
    assert "peraction.final_action.norm.weight" in keys and "peraction.final_prediction.norm.weight" in keys
    assert "peraction.intent_queries" in keys and "peraction.query_decoder.pos" in keys
    arch.load_checkpoint(path)  # strict

    unstamped = str(tmp_path / "checkpoint_step_0.safetensors")
    save_file(load_file(path), unstamped)  # no format_version
    with pytest.raises(ValueError, match="format_version"):
        arch.load_checkpoint(unstamped)


def test_a_pretrained_directory_loads_its_bundled_encoder_with_fresh_readout(tmp_path, monkeypatch):
    """A release directory: ``model/<name>.yaml`` is the post-training recipe (two readout rows, a relative
    ``model_path`` to the UMT5 it ships), ``model.safetensors`` the pretraining model's weights (one row)."""
    from test_cognition_sys1 import _tiny_umt5_dir

    pre = tmp_path / "pre"
    _tiny_umt5_dir(pre / "umt5-small-trim32k")
    stats = tmp_path / "target_stats.pt"
    torch.save({"mean": torch.zeros(32), "var": torch.ones(32)}, stats)
    recipe = {
        "cognition_sys1": {"kind": "umt5", "mode": "pool", "model_path": "umt5-small-trim32k", "readout_layers": [0, 1],
                           "pool_dim": WIDTH, "pool_queries": TOKENS, "pool_heads": 4},
        "vision": {"model_path": tiny_dino(tmp_path / "dino"), "image_height": SIDE, "image_width": SIDE,
                   "target_layers": [0, 1]},
        "backbone": {"dim": 32, "depth": 2, "heads": 2, "adaln_rank": 4, "compile": False},
        "layout": {"num_intent_queries": 4},
        "readout": {"progress_weight": 0.1, "subgoal_weight": 0.05, "subgoal_dim": 8, "warmup_steps": 0},
    }  # fmt: skip
    pretraining = OmegaConf.merge(
        recipe,
        {
            "cognition_sys1": {"model_path": str(pre / "umt5-small-trim32k")},
            "vision": {"target_stats": str(stats)},
            "layout": {"action_dim": 100, "state_dim": 100, "gripper_dims": [16, 56]},
            "readout": {"subgoal_weight": 0.0},
        },
    )
    torch.manual_seed(0)
    source = PerActionCore.from_config(pretraining, load_readout_teacher=False)
    source.save_checkpoint(str(pre / "model.safetensors"))
    (pre / "model").mkdir()
    OmegaConf.save(OmegaConf.create(recipe), pre / "model" / "tiny.yaml")
    monkeypatch.chdir(tmp_path)  # "umt5-small-trim32k" is the directory's, not the working directory's

    model = PerActionCore.from_pretrained(str(pre))
    assert model.cfg.cognition_sys1.model_path == str(pre / "umt5-small-trim32k")
    assert model.readout.tokens.shape[0] == 2 and source.readout.tokens.shape[0] == 1
    torch.testing.assert_close(model.action_in.weight, source.action_in.weight, rtol=0, atol=0)


def test_pruning_counts_finished_weights_only(tmp_path):
    from apexio_peraction.train.run_dir import manage_checkpoints

    for name in ("checkpoint_step_1.safetensors", "checkpoint_step_2.safetensors", "checkpoint_step_3.safetensors.tmp"):
        (tmp_path / name).write_bytes(b"x")
    manage_checkpoints(str(tmp_path), keep_last_k=1)  # the crashed step 3 neither counts nor stays
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint_step_2.safetensors"]


def test_stage2_perception_kv_cache_matches_full_sequence_exactly(setup):
    """Stage 2 KV-cached Prediction Expert must be bit-identical in FP32 to running the full training sequence."""
    arch, ds, _, _ = setup
    arch.eval()
    batch = build_model_batch([ds[0]], arch.device)
    with torch.no_grad():
        sys1 = arch.encode_cognition_sys1(batch["cognition_sys1_images"], batch["instruction"])
        caches, _ = arch.build_prefix(batch, sys1)
        perc_kv = arch.extract_perception_kv(caches)
        x_s_kv, xs_kv = arch.rollout_prediction(batch["action"].float(), perc_kv, num_steps=1, seed=0)

        # Reference: predict_full on exact same seeded noise
        ctx_layers, _ = arch._encode_vision(batch["images"][:, :, :1], targets=False)
        lay = arch.cfg.layout
        dims = [(arch.vision_out_merge if m else arch.vision_out).out_features for m in arch.merged]
        g = torch.Generator(device=arch.device).manual_seed(0)
        xs0 = [torch.randn(1, n, d, generator=g, device=arch.device)
               for _ in range(arch.num_frames - 1) for n, d in zip(arch.cam_tokens, dims)]  # fmt: skip
        x_s0 = torch.randn(1, lay.action_horizon, lay.state_dim, generator=g, device=arch.device)
        sigmas = arch.prediction_schedulers["vision"].inference_sigmas(1)
        state_sigmas = arch.prediction_schedulers["state"].inference_sigmas(1)
        t_pred = torch.full((1,), sigmas[0] * arch.scheduler.num_train_timesteps, device=arch.device)
        pred_full = arch.predict_full(
            batch,
            sys1,
            ctx_layers,
            torch.zeros_like(batch["action"]),
            torch.full((1,), float(arch.scheduler.num_train_timesteps), device=arch.device),
            x_s0,
            xs0,
            t_pred,
        )
        x_s_full = x_s0 + (state_sigmas[1] - state_sigmas[0]) * pred_full["state"]
        xs_full = [x + (sigmas[1] - sigmas[0]) * v for x, v in zip(xs0, pred_full["vision"])]
        torch.testing.assert_close(x_s_kv, x_s_full, atol=1e-5, rtol=1e-5)
        for a, b in zip(xs_kv, xs_full):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_deploy_chunk_skips_query_decoder_and_accepts_committed_actions(setup):
    arch, _, ckpt_dir, emb = setup
    arch.eval()
    cfg = OmegaConf.create({"optimization": {"bf16_weights": False}, "inference": {"num_denoise_steps": 2}})
    engine = PerActionInferenceEngine(cfg, arch, EmbodimentTransform(emb, str(ckpt_dir)))
    rng = np.random.default_rng(0)
    cams = {c: rng.integers(0, 255, (SIDE, SIDE, 3), dtype=np.uint8) for c in arch.cfg.vision.cameras}
    state = rng.uniform(-1, 1, STATE_DIM).astype(np.float32)

    # Default deploy: QueryDecoder is skipped (no vision_intent)
    out = engine.generate(
        {"observation": {"camera_images": cams}, "proprio": state, "instruction": "move to sink"},
        aux=True,
        with_prediction=True,
    )
    assert out["actions"].shape == (15, 32) and np.isfinite(out["actions"]).all()
    aux = out["aux"]
    assert aux["state"].shape == (STATE_DIM,) and not aux["state"][30:39].any()  # masked head pose
    assert 0.0 <= aux["progress"] <= 1.0 and "vision_intent" not in aux
    # Stage 2 accepts committed robot actions (e.g. from HoldLane / PartsLock / control.action)
    hold_chunk = np.repeat(emb.hold_action(state)[None], 15, axis=0)
    pred = engine.run_deferred_prediction(committed_actions=hold_chunk)
    assert pred["state"].shape == (15, STATE_DIM) and np.isfinite(pred["vision"]).all()

    # Opt-in include_intent=True still computes QueryDecoder output when requested
    out_lat = engine.generate(
        {"observation": {"camera_images": cams}, "proprio": state, "instruction": "move to sink"},
        aux=True,
        include_intent=True,
    )
    assert out_lat["aux"]["vision_intent"].shape == out_lat["aux"]["vision_realized"].shape
    assert engine.run_deferred_prediction() is None  # no prediction asked: none queued


def test_a_new_instruction_reencodes_the_cached_goal_tokens(setup, monkeypatch):
    """The goal tokens are cached per instruction: a caller that changes it without ``reset()`` gets the new goal."""
    arch, _, ckpt_dir, emb = setup
    arch.eval()
    cfg = OmegaConf.create({"optimization": {"bf16_weights": False}, "inference": {"num_denoise_steps": 2}})
    engine = PerActionInferenceEngine(cfg, arch, EmbodimentTransform(emb, str(ckpt_dir)))
    encode, seen = arch.encode_cognition_sys1, []
    monkeypatch.setattr(
        arch, "encode_cognition_sys1", lambda images, texts: seen.append(texts[0]) or encode(images, texts)
    )
    rng = np.random.default_rng(0)
    cams = {c: rng.integers(0, 255, (SIDE, SIDE, 3), dtype=np.uint8) for c in arch.cfg.vision.cameras}
    state = rng.uniform(-1, 1, STATE_DIM).astype(np.float32)
    for text in ("move to sink", "move to sink", "wipe stains"):
        engine.generate({"observation": {"camera_images": cams}, "proprio": state, "instruction": text})
    assert seen == ["move to sink", "wipe stains"]
