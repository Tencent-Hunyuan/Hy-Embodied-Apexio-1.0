"""CognitionSys1 tests: HY-Embodied-0.5 MoT support, ``pool_trainable`` (VLM + UMT5), and readout-off 3B handoff."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from omegaconf import OmegaConf
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel

from apexio_peraction.model import PerActionConfig, PerActionCore
from apexio_peraction.model.cognition_sys1 import (
    PROCESSOR_DIR,
    RemoteCognitionSys1,
    UMT5CognitionSys1,
    VLMCognitionSys1,
    VLMInputEncoder,
)
from apexio_peraction.model.cognition_sys1.hy_mot import (
    flash_attn_func,
    flash_attn_varlen_func,
    mask_apply,
    modality_attention_mask,
    register_hunyuan_vl_mot,
    unfreeze_vision_tower,
)
from apexio_peraction.model.config import CognitionSys1Config
from apexio_peraction.serve.cognition_sys1 import load_cognition_sys1
from apexio_peraction.serve.core import PerActionServer

SYSTEM = (
    "Interpret the manipulation task using the episode-start images. Preserve the manipulated object, its "
    "destination, and any explicitly stated spatial, ordering, or arm constraints."
)


class _StubDino(torch.nn.Module):
    def __init__(self, hidden: int = 32, patch: int = 16) -> None:
        super().__init__()
        self.hidden = hidden
        self.patch = patch

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        n, _, h, w = images.shape
        return torch.zeros(n, (h // self.patch) * (w // self.patch), self.hidden, device=images.device)


class _StubCognitionSys1(torch.nn.Module):
    frozen = False

    def __init__(self, out_dim: int = 16, tokens: int = 4) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.tokens = tokens

    def fsdp_units(self) -> list:
        return []

    def forward(self, images, prompts, enc=None):
        return torch.zeros(len(prompts), self.tokens, self.out_dim)


class _RecordingProcessor:
    def __init__(self) -> None:
        self.messages = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        assert not tokenize and add_generation_prompt
        self.messages = messages
        return "rendered"


def _tiny_umt5_dir(root: Path) -> Path:
    vocab = {
        "<pad>": 0,
        "</s>": 1,
        "<unk>": 2,
        "pick": 3,
        "up": 4,
        "the": 5,
        "red": 6,
        "cup": 7,
        "open": 8,
        "drawer": 9,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    cfg = UMT5Config(
        vocab_size=len(vocab),
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        feed_forward_proj="gated-gelu",
        relative_attention_num_buckets=8,
    )
    torch.manual_seed(0)
    UMT5EncoderModel(cfg).save_pretrained(root)
    tok.save_pretrained(root)
    np.save(root / "vocab_map.npy", np.arange(len(vocab), dtype=np.int64))
    return root


# ------------------------------------------------------------------ HY-Embodied-0.5 MoT


def test_config_validation_for_hy_umt5_and_readout():
    for kind in ("qwen", "hy"):
        PerActionConfig.from_dict({"cognition_sys1": {"kind": kind}, "layout": {"gripper_dims": [6, 13]}}).validate()
    PerActionConfig.from_dict(
        {
            "cognition_sys1": {"kind": "umt5", "mode": "pool", "pool_trainable": True},
            "layout": {"gripper_dims": [6, 13]},
            "readout": {"progress_weight": 0.0, "subgoal_weight": 0.0},
        }
    ).validate()
    with pytest.raises(ValueError, match="qwen\\|hy\\|umt5"):
        PerActionConfig.from_dict({"cognition_sys1": {"kind": "other"}, "layout": {"gripper_dims": [6]}}).validate()
    with pytest.raises(ValueError, match="pool mode only"):
        PerActionConfig.from_dict(
            {"cognition_sys1": {"kind": "umt5", "mode": "register"}, "layout": {"gripper_dims": [6]}}
        ).validate()
    with pytest.raises(ValueError, match=">= 0"):
        PerActionConfig.from_dict({"readout": {"progress_weight": -0.1}, "layout": {"gripper_dims": [6]}}).validate()


def test_hy_mot_register_and_sdpa_kernels():
    register_hunyuan_vl_mot()
    from apexio_peraction._vendor.hunyuan_vl_mot import (
        modeling_hunyuan_vl_mot as modeling,
    )

    assert modeling._mask_apply is mask_apply
    assert modeling.flash_attn_func is flash_attn_func
    assert modeling.flash_attn_varlen_func is flash_attn_varlen_func

    # Modality mask: causal text, bidirectional image span [2, 4), left-pad at index 0 stays finite
    attn_dict = {
        "v_seqlens": [torch.tensor([[2, 4]]), torch.tensor([[1, 3]])],
        "padding_mask": torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
    }
    mask = modality_attention_mask(attn_dict, batch=2, q_len=6, kv_len=6, device=torch.device("cpu"))
    assert mask.shape == (2, 1, 6, 6)
    assert bool(mask[0, 0, 0, 0]) and not bool(mask[0, 0, 1, 0])  # left-pad row sees itself; real rows ignore pad
    assert bool(mask[0, 0, 2, 3]) and not bool(mask[0, 0, 2, 1])  # image tokens attend bidirectionally inside span only
    assert bool(mask[0, 0, 4, 2]) and not bool(mask[0, 0, 4, 5])  # text after image is causal
    assert modality_attention_mask(attn_dict, 2, 6, 6, torch.device("cpu")) is mask  # memoized per forward

    # mask_apply routes text and vision rows to their own projections
    x = torch.randn(2, 5, 8)
    vis = torch.tensor([[0, 1, 1, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.bool)
    t_lin, v_lin = torch.nn.Linear(8, 6), torch.nn.Linear(8, 6)
    (got,) = mask_apply(x, vis, [t_lin], [v_lin], out_dims=[6])
    want = torch.where(vis.unsqueeze(-1), v_lin(x), t_lin(x))
    torch.testing.assert_close(got, want)

    # ViT varlen SDPA: equal-length batched path and unequal-length path
    q, k, v = (torch.randn(6, 2, 4) for _ in range(3))
    out_eq = flash_attn_varlen_func(q, k, v, torch.tensor([0, 3, 6]), torch.tensor([0, 3, 6]))
    out_neq = flash_attn_varlen_func(q, k, v, torch.tensor([0, 2, 6]), torch.tensor([0, 2, 6]))
    assert out_eq.shape == q.shape and out_neq.shape == q.shape
    assert torch.isfinite(out_eq).all() and torch.isfinite(out_neq).all()


def test_hy_mot_unfreeze_vision_tower_enables_gradients():
    class _FakeVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.merger = lambda x, _s: x
            self.requires_grad_(False)

        def _forward_func(self, images, cal_attn_pool=False):
            return self.proj(images), [(1, 1)], None

        @torch.no_grad()
        def forward(self, images, cal_attn_pool=False):
            feats, sizes, _ = self._forward_func(images, cal_attn_pool=cal_attn_pool)
            return [self.merger(feats, sizes)]

    vis = _FakeVisual()
    unfreeze_vision_tower(vis)
    assert vis.proj.weight.requires_grad
    out = vis(torch.randn(1, 2, 4))[0]
    out.sum().backward()
    assert vis.proj.weight.grad is not None and vis.proj.weight.grad.abs().sum() > 0


def test_bare_system_prompt_and_hy_position_ids():
    proc = _RecordingProcessor()
    enc = VLMInputEncoder(proc, CognitionSys1Config(prompt_template="task_views", system_prompt=SYSTEM), ("head",))
    enc.render_prompt("pick the cup", 1)
    assert proc.messages[0]["content"] == SYSTEM  # bare string for HY; Qwen renders identically

    for hy in (True, False):
        sys1 = VLMCognitionSys1.__new__(VLMCognitionSys1)
        torch.nn.Module.__init__(sys1)
        sys1.mode = "register"
        sys1.is_hy = hy
        sys1.cfg = CognitionSys1Config(kind="hy" if hy else "qwen", mode="register", num_registers=2)
        sys1.register_buffer("register_ids", torch.tensor([10, 11], dtype=torch.long), persistent=False)
        sys1._vision_split = [None]
        seen = {}
        sys1.backbone = lambda s=seen, **kw: s.update(kw)
        sys1._recorder = contextlib.nullcontext()
        sys1._recorder.outputs = lambda: [torch.zeros(1, 7, 4)]
        sys1.fusion = torch.nn.Module()
        sys1.fusion.proj = torch.nn.Linear(4, 4)
        sys1.fusion.forward = lambda xs: xs[0]

        batch_enc = {
            "input_ids": torch.tensor([[0, 0, 5, 6, 7]]),
            "attention_mask": torch.tensor([[0, 0, 1, 1, 1]]),
        }
        sys1(None, None, enc=batch_enc)
        if hy:
            assert seen["position_ids"].tolist() == [[0, 0, 0, 1, 2, 3, 4]]
        else:
            assert "position_ids" not in seen


def test_hy_register_id_clash_and_remote_cognition_sys1():
    sys1 = VLMCognitionSys1.__new__(VLMCognitionSys1)
    sys1.is_hy = True
    sys1.cfg = CognitionSys1Config(kind="hy", mode="register", num_registers=2)
    sys1.encoder = SimpleNamespace(render_prompt=lambda _p, _n: "probe")
    ok_tok = SimpleNamespace(tokenizer=lambda _t, add_special_tokens=False: {"input_ids": [1, 2, 3]})
    assert sys1._register_ids(ok_tok, vocab=10, n_views=3).tolist() == [8, 9]
    bad_tok = SimpleNamespace(tokenizer=lambda _t, add_special_tokens=False: {"input_ids": [1, 9]})
    with pytest.raises(ValueError, match="emitted by the chat template"):
        sys1._register_ids(bad_tok, vocab=10, n_views=3)

    for kind in ("qwen", "hy"):
        remote = RemoteCognitionSys1(
            CognitionSys1Config(kind=kind, mode="register", fused_dim=16), fetch=lambda *_: None
        )
        assert remote.out_dim == 16
    with pytest.raises(ValueError, match="multimodal VLMs only"):
        RemoteCognitionSys1(CognitionSys1Config(kind="umt5", mode="pool"), fetch=lambda *_: None)


def test_load_cognition_sys1_uses_run_processor_before_building_config(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    import apexio_peraction.model.cognition_sys1 as sys1_mod

    (tmp_path / PROCESSOR_DIR).mkdir()
    cfg = {
        "model": {
            "cognition_sys1": {"kind": "hy", "model_path": "unused"},
            "layout": {"gripper_dims": [0]},
        }
    }
    OmegaConf.save(OmegaConf.create(cfg), tmp_path / "config.yaml")
    save_file({"peraction.cognition_sys1.w": torch.zeros(1)}, str(tmp_path / "checkpoint_step_1.safetensors"),
              metadata={"format_version": "4"})  # fmt: skip

    seen = {}

    class _FakeVLMCognitionSys1(torch.nn.Module):
        frozen = False
        out_dim = 16

        def __init__(self, sys1_cfg, views):
            super().__init__()
            seen["processor_path"] = sys1_cfg.processor_path
            self.w = torch.nn.Parameter(torch.zeros(1))

    monkeypatch.setattr(sys1_mod, "VLMCognitionSys1", _FakeVLMCognitionSys1)
    load_cognition_sys1(str(tmp_path), device="cpu")
    assert seen["processor_path"] == str(tmp_path / PROCESSOR_DIR)

    umt5_cfg = OmegaConf.create(
        {
            "model": {
                "cognition_sys1": {"kind": "umt5", "mode": "pool", "model_path": "unused"},
                "layout": {"gripper_dims": [0]},
            }
        }
    )
    OmegaConf.save(umt5_cfg, tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="multimodal VLMs only"):
        load_cognition_sys1(str(tmp_path), device="cpu")


# ------------------------------------------------------------------ pool_trainable


def test_umt5_pool_frozen_and_trainable_with_checkpoint_roundtrip(tmp_path):
    umt5_dir = _tiny_umt5_dir(tmp_path / "umt5")
    base = {
        "cognition_sys1": {
            "kind": "umt5",
            "mode": "pool",
            "model_path": str(umt5_dir),
            "readout_layers": [0, 1],
            "pool_dim": 32,
            "pool_queries": 4,
            "pool_heads": 4,
            "pool_depth": 2,
        },
        "vision": {"image_height": 32, "image_width": 32, "target_layers": [0]},
        "backbone": {"dim": 32, "depth": 1, "heads": 4, "adaln_rank": 4, "compile": False},
        "layout": {
            "action_dim": 4,
            "state_dim": 4,
            "gripper_dims": [3],
            "num_intent_queries": 2,
            "action_horizon": 2,
        },
        "readout": {"progress_weight": 0.1, "subgoal_weight": 0.0, "warmup_steps": 0},
    }

    frozen_core = PerActionCore(
        PerActionConfig.from_dict(base), vision_encoder=_StubDino(hidden=32), load_readout_teacher=False
    )
    assert frozen_core.cognition_sys1.frozen
    assert "cognition_sys1.backbone." in frozen_core.checkpoint_excluded_prefixes()
    assert any(m is frozen_core.cognition_sys1.backbone for m in frozen_core.frozen_modules())
    assert {g["name"] for g in frozen_core.param_groups()} == {"peraction"}

    trainable_cfg = OmegaConf.to_container(OmegaConf.merge(base, {"cognition_sys1": {"pool_trainable": True}}))
    core = PerActionCore(
        PerActionConfig.from_dict(trainable_cfg), vision_encoder=_StubDino(hidden=32), load_readout_teacher=False
    )
    sys1 = core.cognition_sys1
    assert isinstance(sys1, UMT5CognitionSys1) and not sys1.frozen
    assert sys1.backbone.dtype == torch.float32
    emb = sys1.backbone.get_input_embeddings().weight
    assert not emb.requires_grad
    assert all(p.requires_grad for p in sys1.backbone.parameters() if p is not emb)
    assert "cognition_sys1.backbone." not in core.checkpoint_excluded_prefixes()
    assert all(m is not sys1.backbone for m in core.frozen_modules())
    groups = {g["name"]: g for g in core.param_groups()}
    assert groups["cognition_sys1"]["lr_scale"] == core.cfg.cognition_sys1.lr_scale
    assert {id(p) for p in groups["cognition_sys1"]["params"]} == {
        id(p) for p in sys1.backbone.parameters() if p.requires_grad
    }

    core.train()
    sys1(None, ["pick up the red cup", "open the drawer"]).sum().backward()
    assert sys1.backbone.encoder.block[0].layer[0].SelfAttention.q.weight.grad is not None and emb.grad is None

    # Tied weights (shared.weight / encoder.embed_tokens.weight) must save and reload strictly in safetensors
    ckpt = str(tmp_path / "umt5_trainable.safetensors")
    core.save_checkpoint(ckpt)
    reloaded = PerActionCore(
        PerActionConfig.from_dict(trainable_cfg), vision_encoder=_StubDino(hidden=32), load_readout_teacher=False
    )
    reloaded.load_checkpoint(ckpt)
    torch.testing.assert_close(
        reloaded.cognition_sys1.backbone.encoder.block[0].layer[0].SelfAttention.q.weight,
        sys1.backbone.encoder.block[0].layer[0].SelfAttention.q.weight,
    )


def test_vlm_cognition_sys1_pool_trainable_properties():
    for pool_trainable in (False, True):
        sys1 = VLMCognitionSys1.__new__(VLMCognitionSys1)
        torch.nn.Module.__init__(sys1)
        sys1.mode = "pool"
        sys1.is_hy = True
        sys1.cfg = CognitionSys1Config(kind="hy", mode="pool", pool_trainable=pool_trainable)
        layer = torch.nn.Linear(4, 4)
        vblk = torch.nn.Linear(4, 4)
        sys1.backbone = SimpleNamespace(
            language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer])),
            visual=SimpleNamespace(vision_tower=SimpleNamespace(blocks=[vblk])),
        )
        assert sys1.frozen is (not pool_trainable)
        assert sys1.fsdp_units() == ([layer, vblk] if pool_trainable else [])


def test_the_core_waits_for_a_cognition_sys1_server_still_loading(monkeypatch):
    """A split deployment starts both servers together: the core retries a refused connection while Cognition-Sys1
    loads (minutes), up to ``connect_wait_s``; a reconnect mid-run does not wait."""
    from apexio.wire.array_codec import packb
    from apexio_peraction.inference import cognition_sys1_client as mod

    clock, refusals = [0.0], [2]

    class Ws:
        def send(self, _):
            pass

        def recv(self, timeout=None):
            return packb({"num_tokens": 2, "out_dim": 4})

    def open_connection(url, **_):
        if refusals[0]:
            refusals[0] -= 1
            raise ConnectionRefusedError(url)
        return Ws()

    monkeypatch.setattr("apexio.wire._websocket.open_connection", open_connection)
    monkeypatch.setattr(
        mod, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    )
    client = mod.CognitionSys1Client("ws://127.0.0.1:8849", connect_wait_s=60.0)
    assert client.connect(2, 4)["num_tokens"] == 2 and clock[0] == 10.0
    refusals[0] = 100
    with pytest.raises(ConnectionRefusedError):
        client.connect(2, 4)
    assert 60.0 <= clock[0] - 10.0 < 70.0
    clock[0], refusals[0] = 0.0, 1
    with pytest.raises(ConnectionRefusedError):
        client.connect(2, 4, wait_s=0.0)
    assert clock[0] == 0.0


def test_a_hub_id_cognition_sys1_reads_its_weights_from_the_downloaded_snapshot(tmp_path, monkeypatch):
    """The released model yamls name the VLM by hub id (``tencent/HY-Embodied-0.5``): its safetensors are globbed in the
    snapshot the id resolves to, not in a directory of that name under the working directory (which loaded nothing)."""
    from apexio_peraction.model.cognition_sys1 import load_vlm_backbone

    resolved = []

    def resolve(path, **_):
        resolved.append(str(path))
        raise FileNotFoundError("resolved")

    monkeypatch.setattr("apexio_peraction.artifacts.resolve_artifact_dir", resolve)
    with pytest.raises(FileNotFoundError, match="resolved"):
        load_vlm_backbone("tencent/HY-Embodied-0.5", torch.bfloat16)
    assert resolved == ["tencent/HY-Embodied-0.5"]


# ------------------------------------------------------------------ readout-off & 3B pretrained handoff


def test_readout_off_model_and_handoff_to_readout_enabled_post_train(tmp_path):
    base = {
        "cognition_sys1": {"num_registers": 4, "fused_dim": 16},
        "vision": {"image_height": 32, "image_width": 32, "target_layers": [0]},
        "backbone": {"dim": 32, "depth": 1, "heads": 4, "adaln_rank": 4, "compile": False, "attention": "sdpa"},
        "layout": {
            "action_dim": 4,
            "state_dim": 4,
            "gripper_dims": [3],
            "num_intent_queries": 2,
            "action_horizon": 2,
        },
        "readout": {"progress_weight": 0.0, "subgoal_weight": 0.0, "warmup_steps": 0},
    }
    pre = PerActionCore(
        PerActionConfig.from_dict(base),
        cognition_sys1=_StubCognitionSys1(out_dim=16, tokens=4),
        vision_encoder=_StubDino(hidden=32),
        load_readout_teacher=False,
    )
    pre.target_mean.zero_()
    pre.target_var.fill_(1.0)
    assert pre.readout.num_tokens == 0 and not pre.readout.has_progress
    assert not any(k.startswith("readout.") for k in pre.state_dict())

    batch = {
        "images": torch.zeros(2, 3, 2, 3, 32, 32, dtype=torch.uint8),
        "video_mask": torch.ones(2, 2, dtype=torch.bool),
        "cognition_sys1_images": torch.zeros(2, 3, 3, 32, 32, dtype=torch.uint8),
        "instruction": ["pick cup", "open drawer"],
        "state": torch.zeros(2, 4),
        "state_future": torch.zeros(2, 2, 4),
        "state_future_mask": torch.ones(2, 2, 4, dtype=torch.bool),
        "action": torch.zeros(2, 2, 4),
        "action_mask": torch.ones(2, 2, 4, dtype=torch.bool),
    }
    out = pre(batch)
    assert torch.isfinite(out["loss"]) and "loss_progress" not in out
    out["loss"].backward()

    sample_out = pre.sample_with_aux(batch, num_steps=2)
    assert sample_out.actions.shape == (2, 2, 4) and sample_out.aux.readout == {}

    server = PerActionServer(SimpleNamespace(model=pre), OmegaConf.create({}))
    assert "progress" not in server._capabilities()

    ckpt = str(tmp_path / "pretrain_no_readout.safetensors")
    pre.save_checkpoint(ckpt)
    pre.load_checkpoint(ckpt)  # strict round-trip when readout stays off

    post_cfg = PerActionConfig.from_dict(
        OmegaConf.to_container(OmegaConf.merge(base, {"readout": {"progress_weight": 0.1}}))
    )
    post = PerActionCore(
        post_cfg,
        cognition_sys1=_StubCognitionSys1(out_dim=16, tokens=4),
        vision_encoder=_StubDino(hidden=32),
        load_readout_teacher=False,
    )
    with pytest.raises(RuntimeError, match=r"init_weights_new_prefixes=\[readout\.\]"):
        post.load_checkpoint(ckpt)
    post.load_checkpoint(ckpt, new_prefixes=("readout.",))


# ------------------------------------------------------------------ optional real-checkpoint checks

HY_DIR = os.environ.get("APEXIO_PERACTION_HY_EMBODIED")
RYNN_DIR = os.environ.get("APEXIO_PERACTION_RYNNBRAIN")


@pytest.mark.skipif(
    not HY_DIR or not Path(HY_DIR, "chat_template.jinja").is_file(), reason="set APEXIO_PERACTION_HY_EMBODIED"
)
def test_real_hy_processor_template_and_roundtrip(tmp_path):
    from transformers import AutoProcessor

    register_hunyuan_vl_mot()
    proc = AutoProcessor.from_pretrained(HY_DIR)
    proc.tokenizer.padding_side = "left"
    views = ("head", "left_wrist", "right_wrist")
    cfg = CognitionSys1Config(kind="hy", prompt_template="task_views", system_prompt=SYSTEM)
    enc = VLMInputEncoder(proc, cfg, views)
    text = enc.render_prompt("Stack the red cup on the blue cup.", 3)
    assert SYSTEM in text and text.count("<｜hy_place▁holder▁no▁666｜>") == 3
    assert "\nHead camera: " in text and "\nLeft-wrist camera: " in text and "/no_think" in text

    saved = tmp_path / PROCESSOR_DIR
    proc.save_pretrained(saved)
    reloaded = AutoProcessor.from_pretrained(saved)
    reloaded.tokenizer.padding_side = "left"
    enc2 = VLMInputEncoder(reloaded, cfg, views)
    assert enc2.render_prompt("Stack the red cup on the blue cup.", 3) == text

    imgs = torch.randint(0, 255, (2, 3, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    prompts = ["pick up the cup", "stack the red cup on the blue cup"]
    out1, out2 = enc(imgs, prompts, augment=False), enc2(imgs, prompts, augment=False)
    assert out1.keys() == out2.keys()
    assert all(torch.equal(out1[k], out2[k]) for k in out1)


@pytest.mark.skipif(
    not RYNN_DIR or not Path(RYNN_DIR, "chat_template.jinja").is_file(), reason="set APEXIO_PERACTION_RYNNBRAIN"
)
def test_real_qwen_template_matches_bare_system_string():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(RYNN_DIR)
    tpl = Path(RYNN_DIR, "chat_template.jinja").read_text(encoding="utf-8")
    user = [{"type": "image"}, {"type": "text", "text": "pick the cup"}]
    bare = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        chat_template=tpl,
    )
    legacy = tok.apply_chat_template(
        [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        chat_template=tpl,
    )
    assert bare == legacy
