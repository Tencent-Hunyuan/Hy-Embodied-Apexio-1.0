"""The z-score normalizer of every embodiment (training and deploy), and the stats file.

``(x - mean) / std``, optionally followed by an invertible soft tail (``soft_tail=c``, ``soft_tail_scale=s``):
identity for ``|z| <= c``, ``sign(z) * (c + s * asinh((|z| - c) / s))`` beyond, so rare far-tail values stay
representable without dominating the loss.
"""

from collections.abc import Sequence

import numpy as np

NORM_EPS = 1e-6  # ``Normalizer``'s floor under std (the stats builder floors std on its own)

# Stats under which normalizing a value leaves it as it is: rotations (rot6d) reach the model unchanged.
ROT6D_PASSTHROUGH = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}


def pin_rot6d_identity(stats: dict, dims: Sequence[int]) -> None:
    """Set every statistic of the rot6d ``dims`` of a flat stats dict to ``ROT6D_PASSTHROUGH``, in place; position
    and gripper dims keep theirs."""
    for name, passthrough in ROT6D_PASSTHROUGH.items():
        column = stats[name]
        for d in dims:
            column[d] = passthrough


# A stats dict may carry the state's own stats under this key: the state input is normalized with them, the model's
# action output unnormalized with the top-level ones.
_NORMALIZE_STATS_KEY = "_normalize_stats"


# Inverse inputs are capped at the image of this raw |z| so a wild prediction cannot blow up via sinh.
SOFT_TAIL_MAX_Z = 50.0


def soft_tail(z: np.ndarray, c: float, s: float) -> np.ndarray:
    a = np.abs(z)
    return np.where(a <= c, z, np.sign(z) * (c + s * np.arcsinh((a - c) / s))).astype(np.float32)


def soft_tail_inv(y: np.ndarray, c: float, s: float) -> np.ndarray:
    cap = c + s * np.arcsinh((SOFT_TAIL_MAX_Z - c) / s)
    a = np.minimum(np.abs(y), cap)
    return np.where(a <= c, y, np.sign(y) * (c + s * np.sinh((a - c) / s))).astype(np.float32)


def _mean_and_inv_std(block: dict, eps: float) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(block["mean"], dtype=np.float32)
    inv_std = 1.0 / np.maximum(np.asarray(block["std"], dtype=np.float32), eps)
    return mean, inv_std


class Normalizer:
    """``stats``: ``{mean, std}`` of the actions, and optionally the state's own under ``_normalize_stats`` (without
    them the state uses the actions'). ``normalize`` maps a state into model units, ``unnormalize`` the model's actions
    back. ``soft_tail``: the z beyond which values are asinh-compressed (``None``: off); ``soft_tail_scale``: its width.
    Without stats both directions return their input."""

    def __init__(
        self,
        stats: dict[str, np.ndarray] | None = None,
        eps: float = NORM_EPS,
        soft_tail: float | None = None,  # the keyword is public
        soft_tail_scale: float = 2.0,
    ):
        self.tail = None if soft_tail is None else (float(soft_tail), float(soft_tail_scale))
        self.action_stats = {k: v for k, v in (stats or {}).items() if k != _NORMALIZE_STATS_KEY}
        self.state_stats = (stats or {}).get(_NORMALIZE_STATS_KEY, self.action_stats)
        self.action_mean = self.action_inv_std = self.state_mean = self.state_inv_std = None
        if stats:
            self.action_mean, self.action_inv_std = _mean_and_inv_std(self.action_stats, eps)
            self.state_mean, self.state_inv_std = _mean_and_inv_std(self.state_stats, eps)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        if self.state_inv_std is None:
            return x
        z = ((x - self.state_mean) * self.state_inv_std).astype(np.float32)
        return z if self.tail is None else soft_tail(z, *self.tail)

    def normalize_action(self, x: np.ndarray) -> np.ndarray:
        """Inverse of ``unnormalize``: aligned relative actions -> normalised model action space."""
        if self.action_inv_std is None:
            return np.asarray(x, dtype=np.float32)
        z = ((np.asarray(x, dtype=np.float32) - self.action_mean) * self.action_inv_std).astype(np.float32)
        return z if self.tail is None else soft_tail(z, *self.tail)

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        if self.action_inv_std is None:
            return x
        if self.tail is not None:
            x = soft_tail_inv(np.asarray(x, dtype=np.float32), *self.tail)
        return (x / self.action_inv_std) + self.action_mean


STATS_FILE = "normalization_stats.safetensors"  # in a checkpoint directory


def stats_recipe(path: str) -> dict:
    """The reader settings the action stats were computed with (``step`` / ``horizon``; empty for a file written
    before they were recorded)."""
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        return dict(f.metadata() or {})


def save_stats(path: str, stats: dict[str, dict], recipe: dict | None = None) -> None:
    """``{group: {key: array}}`` (``build_stats``) -> safetensors, one tensor per ``group/key``."""
    from safetensors.numpy import save_file

    from apexio_peraction.artifacts import share_like_open

    tensors = {f"{g}/{k}": np.ascontiguousarray(np.asarray(v)) for g, d in stats.items() for k, v in d.items()}
    save_file(tensors, path, metadata={k: str(v) for k, v in (recipe or {}).items()} or None)
    share_like_open(path)


def load_stats(path: str) -> dict[str, dict]:
    """Inverse of ``save_stats``. Pickled ``.npy`` stats (before format 2 stamping) are refused, not unpickled:
    loading one would run whatever code it carries."""
    from safetensors.numpy import load_file

    if not str(path).endswith(".safetensors"):
        raise ValueError(
            f"{path}: normalization stats are a .safetensors file; build it with `apexio-peraction data stats` "
            "(a pickled .npy is not read)"
        )
    out: dict[str, dict] = {}
    for name, value in load_file(path).items():
        group, key = name.rsplit("/", 1)
        out.setdefault(group, {})[key] = value
    return out


def load_mode_stats(stats_path: str, action_mode: str) -> dict | None:
    """The ``action_mode`` (embodiment) group of a stats file, for ``Normalizer``; ``None`` when the file has none. Its
    ``<action_mode>_state`` group, when there is one, rides along under ``_normalize_stats``."""
    groups = load_stats(stats_path)
    actions = groups.get(action_mode)
    if not isinstance(actions, dict):
        return None
    out = dict(actions)
    state_group = f"{action_mode}_state"
    if state_group in groups:
        if not isinstance(groups[state_group], dict):
            raise TypeError(f"{stats_path}:{state_group} must be a stats dict")
        out[_NORMALIZE_STATS_KEY] = groups[state_group]
    return out
