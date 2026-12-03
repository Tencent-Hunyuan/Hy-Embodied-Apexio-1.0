"""Action Expert readout block R: subgoal progress and an auxiliary subgoal embedding.

The R tokens are processed by the Action Expert and never noised; they read the perception rows and Cognition-Sys1
tokens and are invisible to perception and prediction rows (see ``mot.BLOCKS``). A head and its token exist only when
its loss weight is > 0. Labels are optional per sample; missing labels contribute zero loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from apexio_peraction.model.components.mot import RMSNorm
from apexio_peraction.model.config import PROMPT_PREFIX, ReadoutConfig


def encode_two_hot(values: torch.Tensor, bins: int) -> torch.Tensor:
    """``values`` in [0, 1] -> ``[..., bins]`` weights on the two nearest of ``bins`` evenly spaced centres."""
    pos = values.clamp(0.0, 1.0) * (bins - 1)
    lo = pos.floor().long().clamp(max=bins - 2)
    frac = (pos - lo.float()).unsqueeze(-1)
    out = torch.zeros(*values.shape, bins, device=values.device, dtype=torch.float32)
    out.scatter_(-1, lo.unsqueeze(-1), 1.0 - frac)
    out.scatter_add_(-1, lo.unsqueeze(-1) + 1, frac)
    return out


class SubgoalTeacher(nn.Module):
    """Frozen text embedder (last-token hidden, L2-normalised)."""

    def __init__(self, model_path: str) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        self.model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16)
        self.model.requires_grad_(False)
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)

    def train(self, mode: bool = True) -> SubgoalTeacher:
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, texts: list[str], device) -> torch.Tensor:
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        hidden = self.model(**enc).last_hidden_state[:, -1]
        return F.normalize(hidden.float(), dim=-1)


def _mlp(dim: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, out))


class ReadoutHead(nn.Module):  # used through its own methods, not forward
    def __init__(
        self,
        cfg: ReadoutConfig,
        dim: int,
        *,
        load_teacher: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.has_subgoal = cfg.subgoal_weight > 0
        self.has_progress = cfg.progress_weight > 0
        self.num_tokens = int(self.has_subgoal) + int(self.has_progress)
        self.tokens = nn.Parameter(torch.randn(self.num_tokens, dim) * 0.02) if self.num_tokens else None
        self.norm = RMSNorm(dim) if self.num_tokens else None
        self.teacher = SubgoalTeacher(cfg.subgoal_teacher) if load_teacher and self.has_subgoal else None
        if self.teacher is not None and self.teacher.dim != cfg.subgoal_dim:
            raise ValueError(f"readout.subgoal_dim {cfg.subgoal_dim} != {cfg.subgoal_teacher} width {self.teacher.dim}")
        if self.has_subgoal:
            self.subgoal_head = _mlp(dim, cfg.subgoal_dim)
        if self.has_progress:
            self.progress_head = _mlp(dim, cfg.progress_bins)
            self.register_buffer("progress_centers", torch.linspace(0.0, 1.0, cfg.progress_bins), persistent=False)

    def heads(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """``h [B, num_tokens, D]`` (last-layer readout rows) -> predictions."""
        if not self.num_tokens:
            return {}
        h = self.norm(h)
        out, i = {}, 0
        if self.has_subgoal:
            out["subgoal"] = F.normalize(self.subgoal_head(h[:, i]).float(), dim=-1)
            i += 1
        if self.has_progress:
            logits = self.progress_head(h[:, i]).float()
            out["progress_logits"] = logits
            out["progress"] = logits.softmax(-1) @ self.progress_centers
        return out

    def _teacher_text(self, text: str) -> str:
        return text[len(PROMPT_PREFIX) :] if text.startswith(PROMPT_PREFIX) else text

    def losses(self, pred: dict[str, torch.Tensor], batch: dict, norm: dict | None = None) -> dict[str, torch.Tensor]:
        """``norm``: optional ``{progress}`` mean denominator (``model.losses.valid_mean``)."""
        if not self.num_tokens:
            return {}
        from apexio_peraction.model.losses import valid_mean

        any_pred = next(iter(pred.values()))
        zero = any_pred.sum() * 0.0
        norm = norm or {}
        out = {}
        if self.has_progress:
            out["loss_progress"] = zero
            valid = batch.get("progress_valid")
            if valid is not None:
                valid = valid.bool()
                # unlabelled samples get a dummy target so no NaN leaks into the gradient through the masked mean
                progress = torch.where(valid, batch["step_progress"].float(), 0.0)
                ce = -(encode_two_hot(progress, self.cfg.progress_bins) * pred["progress_logits"].log_softmax(-1)).sum(
                    -1
                )
                out["loss_progress"] = valid_mean(ce, valid, norm.get("progress"))
        if self.has_subgoal:
            out["loss_subgoal"] = zero
            if self.teacher is not None:
                subgoals = batch.get("subgoal_text") or [None] * len(batch["instruction"])
                texts = [self._teacher_text(s if s else p) for s, p in zip(subgoals, batch["instruction"])]
                target = self.teacher(texts, pred["subgoal"].device)
                logits = pred["subgoal"] @ target.t() / self.cfg.subgoal_temperature
                # Paraphrases of one episode's instruction (or one text) are not negatives of each other;
                # episodes of the same task may differ in objects, so they stay negatives.
                groups = batch.get("episode_path") or texts
                same = torch.tensor([[a == b for b in groups] for a in groups], device=logits.device)
                eye = torch.eye(len(texts), dtype=torch.bool, device=logits.device)
                logits = logits.masked_fill(same & ~eye, float("-inf"))
                labels = torch.arange(len(texts), device=logits.device)
                out["loss_subgoal"] = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        return out

    def weighted(self, losses: dict[str, torch.Tensor], ramp: float = 1.0) -> torch.Tensor:
        c = self.cfg
        total = sum(
            w * losses[k]
            for k, w in (("loss_progress", c.progress_weight), ("loss_subgoal", c.subgoal_weight))
            if k in losses
        )
        return ramp * total
