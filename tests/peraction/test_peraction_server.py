"""The PerAction server serves one client at a time: a second connection gets ``busy``, not a share of the episode."""

import os
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from omegaconf import OmegaConf
from websockets.sync.client import connect

from apexio.wire._websocket import open_connection
from apexio.wire.array_codec import packb, unpackb
from apexio_peraction.serve.core import PerActionServer


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _open(port):
    for _ in range(100):
        try:
            return open_connection(f"ws://127.0.0.1:{port}", open_timeout=1)
        except OSError:
            time.sleep(0.05)
    raise TimeoutError("policy server did not start")


def test_a_second_client_is_refused_until_the_first_leaves():
    model = SimpleNamespace(
        device=torch.device("cpu"),
        cfg=SimpleNamespace(
            vision=SimpleNamespace(cameras=("head",), image_height=8, image_width=8),
            layout=SimpleNamespace(state_dim=3),
        ),
    )
    engine = SimpleNamespace(model=model, reset=lambda: None)
    server = PerActionServer(engine, OmegaConf.create({}))
    port = _free_port()
    threading.Thread(target=server.run, args=("127.0.0.1", port), daemon=True).start()

    first = _open(port)
    first.send(packb({"type": "reset"}))
    assert unpackb(first.recv(timeout=5))["type"] == "reset_ack"
    with connect(f"ws://127.0.0.1:{port}") as second:
        reply = unpackb(second.recv(timeout=5))
    assert (reply["type"], reply["code"]) == ("error", "busy")
    first.send('{"type": "reset"}')  # protocol 2: binary frames only
    assert unpackb(first.recv(timeout=5))["code"] == "obs_validation_error"
    first.close()
    for _ in range(100):  # the server notices the close
        third = _open(port)
        third.send(packb({"type": "reset"}))
        if unpackb(third.recv(timeout=5))["type"] == "reset_ack":
            break
        third.close()
        time.sleep(0.05)
    else:
        raise AssertionError("the server kept refusing after the first client left")
    third.close()


def test_a_new_prompt_or_a_new_client_starts_a_new_episode():
    import numpy as np

    resets = []
    server = PerActionServer(SimpleNamespace(), OmegaConf.create({}))
    server._policy = SimpleNamespace(
        predict=lambda obs, count, aux, with_prediction, include_intent=False: ([np.zeros(3)] * count, None),
        reset=lambda: resets.append(1),
    )
    server._observation_preprocessor = SimpleNamespace(preprocess=lambda obs: obs)
    for prompt in ("move to sink", "move to sink", "move to home", "move to home"):
        server.predict({"instruction": prompt})
    assert len(resets) == 1  # only where the sentence changed
    server.reset()
    server.predict({"instruction": "move to sink"})  # after a reset: nothing to compare with
    assert len(resets) == 2

    server.engine = SimpleNamespace(model=SimpleNamespace(device=torch.device("cpu")))
    port = _free_port()
    threading.Thread(target=server.run, args=("127.0.0.1", port), daemon=True).start()
    _open(port).close()
    for _ in range(100):  # the server notices the close
        if len(resets) == 3:
            break
        time.sleep(0.05)
    assert len(resets) == 3 and server._instruction is None


def test_a_one_step_request_still_gets_actions():
    """docs/protocols/policy.md: every ``action`` reply carries ``actions`` (control reads nothing else)."""
    import numpy as np

    server = PerActionServer(SimpleNamespace(), OmegaConf.create({}))
    server._policy = SimpleNamespace(
        predict=lambda obs, count, aux, with_prediction, include_intent=False: ([np.zeros(3)] * count, None)
    )
    server._observation_preprocessor = SimpleNamespace(preprocess=lambda obs: obs)
    assert server.predict({"count": 1})["actions"] == [[0.0, 0.0, 0.0]]


def test_warmup_runs_both_request_paths_twice_then_starts_a_clean_episode():
    """The compiled passes are captured before the port opens: control's path (Stage 2 deferred) and a robot client's
    plain request, each recorded on its own."""
    import numpy as np

    calls = []
    engine = SimpleNamespace(
        model=SimpleNamespace(cfg=SimpleNamespace(layout=SimpleNamespace(action_horizon=15))),
        run_deferred_prediction=lambda committed_actions=None: calls.append("stage2"),
    )
    server = PerActionServer(engine, OmegaConf.create({}))
    server._policy = SimpleNamespace(
        predict=lambda obs, count, aux, with_prediction, include_intent=False: (
            calls.append(("plan", count, with_prediction, {c: im.shape for c, im in obs["images"].items()}))
            or ([np.zeros(3)] * count, None)
        ),
        reset=lambda: calls.append("reset"),
    )
    server._observation_preprocessor = SimpleNamespace(preprocess=lambda obs: obs)
    server.handshake = lambda: {"cameras": ["head_camera"], "image_size": [8, 6], "layout": {"state_dim": 3}}
    server.warmup()
    plan, plain = ("plan", 15, True, {"head_camera": (8, 6, 3)}), ("plan", 15, False, {"head_camera": (8, 6, 3)})
    assert calls == [plan, "stage2", plan, "stage2", plain, plain, "reset"]
    assert server._served == 0 and server._instruction is None


def test_serve_core_warms_up_before_it_binds(monkeypatch):
    from apexio_peraction.cli.main import build_parser

    calls = []
    fake = SimpleNamespace(warmup=lambda: calls.append("warmup"), run=lambda host, port: calls.append(("run", port)))
    monkeypatch.setattr("apexio_peraction.serve.core.build_server_from_config", lambda **kwargs: fake)
    args = build_parser().parse_args(["serve", "core", "--checkpoint-dir", "RUN", "--port", "8850"])
    args.func(args)
    assert calls == ["warmup", ("run", 8850)]


CKPT = os.environ.get("APEXIO_PERACTION_CHECKPOINT")


def test_a_request_gets_at_most_one_new_chunk():
    """A second chunk in one request would be planned from that request's observation once it is a chunk old."""
    import numpy as np

    from apexio_peraction.inference.preprocessor import ObservationValidationError
    from apexio_peraction.inference.runner import ActionChunkRunner

    plans = []
    engine = SimpleNamespace(generate=lambda c, **k: plans.append(c) or {"actions": [np.zeros(2)] * 4}, reset=None)
    runner = ActionChunkRunner(engine)
    assert len(runner.predict({"state": 0}, 3)[0]) == 3
    assert len(runner.predict({"state": 1}, 4)[0]) == 4  # the leftover action, then one chunk from this observation
    with pytest.raises(ObservationValidationError, match="more than one chunk"):
        runner.predict({"state": 2}, 9)
    assert len(plans) == 3


def test_serve_config_validates_yaml_and_rejects_unknown_keys():
    from omegaconf import OmegaConf

    from apexio_peraction.serve.config import ServeConfig

    serve_yaml = Path(__file__).resolve().parents[2] / "packages/apexio-peraction/apexio_peraction/configs/serve.yaml"
    cfg = ServeConfig.from_dict(OmegaConf.load(serve_yaml))
    assert cfg.server.port == 8848 and cfg.inference.num_denoise_steps == 4 and cfg.optimization.compile.enabled is True
    with pytest.raises(ValueError, match="unknown keys"):
        ServeConfig.from_dict({"unknown_top_key": 1})
    with pytest.raises(ValueError, match="must be positive"):
        ServeConfig.from_dict({"inference": {"num_denoise_steps": 0}})


def test_resolve_artifact_dir_guards_pretrained_and_supports_hf_repo(tmp_path, monkeypatch):
    from apexio_peraction.artifacts import is_pretrained_dir, resolve_artifact_dir
    from apexio_peraction.errors import CheckpointError
    from apexio_peraction.inference.loader import resolve_run_dir

    # Local pretrained base dir (Type B: pose100)
    pre_dir = tmp_path / "base"
    pre_dir.mkdir()
    (pre_dir / "model.safetensors").write_bytes(b"fake")
    assert not is_pretrained_dir(pre_dir)  # no model/<name>.yaml
    (pre_dir / "model").mkdir()
    assert is_pretrained_dir(pre_dir)
    (pre_dir / "config.yaml").write_text("model: {}\n")
    assert not is_pretrained_dir(pre_dir)  # a run directory whose weights are model.safetensors
    (pre_dir / "config.yaml").unlink()
    assert resolve_artifact_dir(pre_dir) == pre_dir.resolve()
    with pytest.raises(CheckpointError, match="pose100 pretrained base"):
        resolve_run_dir(pre_dir)

    # Remote HF repo_id routes through huggingface_hub.snapshot_download
    run_dir = tmp_path / "hf_cache"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("model: {}\n")
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(run_dir)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    resolved = resolve_run_dir("tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin")
    assert resolved == run_dir.resolve()
    assert calls[0]["repo_id"] == "tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin"


@pytest.mark.skipif(
    not CKPT or not torch.cuda.is_available(),
    reason="GPU check: APEXIO_PERACTION_CHECKPOINT=<a G2 checkpoint directory>",
)
def test_gpu_a_changed_prompt_is_the_episode_a_reset_would_start():
    """On the real model: an obs with a new prompt gives, bit for bit, what the same obs gives after an explicit reset;
    without the reset the old instruction would have kept driving."""
    import numpy as np

    from apexio_peraction.cli.main import build_parser
    from apexio_peraction.serve.core import build_server_from_config, resolve_serve_config

    name = next(p.name for p in sorted(Path(CKPT).glob("checkpoint_step_*.safetensors")))
    args = build_parser().parse_args(
        ["serve", "core", "--checkpoint-dir", CKPT, "--checkpoint-file", name, "--compile-enabled=false"]
    )
    cfg, ckpt_dir = resolve_serve_config(args)
    server = build_server_from_config(
        cfg=cfg, checkpoint_dir=ckpt_dir, device="cuda:0", checkpoint_file=args.checkpoint_file
    )
    rng = np.random.default_rng(0)
    images = {
        f"{c}_camera": rng.integers(0, 255, (400, 640, 3), dtype=np.uint8)
        for c in ("head", "left_wrist", "right_wrist")
    }
    state = rng.uniform(-1, 1, 56).astype(np.float32)
    state[[39, 40]] = 0.5

    def ask(prompt, seed, count=15):
        torch.manual_seed(seed)
        reply = server.predict(
            {"type": "obs", "images": dict(images), "instruction": prompt, "state": state.tolist(), "count": count}
        )
        return np.asarray(reply["actions"], np.float32)

    server.reset()
    ask("move to sink", 1)
    implicit = ask("move to home", 2)  # no reset sent: the server starts the episode itself
    server.reset()
    ask("move to sink", 1)
    server.reset()
    explicit = ask("move to home", 2)
    assert np.array_equal(implicit, explicit)
    server.reset()
    ask("move to sink", 1)
    assert not np.array_equal(ask("move to sink", 2), implicit)  # the instruction is what differs, not the seed
    server.reset()
    assert ask("move to sink", 3, count=1).shape == (1, 32)  # one action: still under "actions"
