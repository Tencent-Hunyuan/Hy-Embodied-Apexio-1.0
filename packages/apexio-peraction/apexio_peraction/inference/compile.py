"""Deploy-time ``torch.compile`` of the three PerAction steps, as ``optimization.compile`` says:
``{enabled, prefix: {enabled, torch_mode, dynamic}, denoise: {...}, prediction: {...}}``."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

STEPS = ("prefix", "denoise", "prediction")  # each is PerActionCore.compile_<step>
_ON = frozenset({"1", "true", "yes", "on", "enable", "enabled"})
_OFF = frozenset({"0", "false", "no", "off", "disable", "disabled"})
_DEFAULT_MODE = "reduce-overhead"  # one CUDA graph per step: shapes are fixed per request
_TORCH_DEFAULT_MODE = ("", "none", "None", "null", "Null")  # a torch_mode of these leaves torch.compile's own


def _read(node: Any, key: str) -> Any:
    """``node[key]`` of a dict, ``node.<key>`` of anything else; ``None`` when absent."""
    if node is None:
        return None
    if isinstance(node, dict):
        return node.get(key)
    try:
        return getattr(node, key)
    except (AttributeError, KeyError):
        return None


def _flag(value: Any, default: bool) -> bool:
    """A yes / no setting: a bool, a number, or 0 / 1, true / false, yes / no, on / off; ``None`` is ``default``. Any
    other string counts as true unless it is empty."""
    if value is None:
        return default
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ("0", "false", "no", "off"):
            return False
        if word in ("1", "true", "yes", "on"):
            return True
    return bool(value)


def parse_compile_enabled(value: Any) -> bool:
    """``optimization.compile.enabled`` (or ``--compile-enabled``) as a bool: a bool, 0 / 1, or true / false and its
    synonyms (yes / no, on / off, enable(d) / disable(d)). Anything else raises ``ValueError``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return value == 1
    word = str(value).strip().lower().replace("-", "_")
    if word in _ON:
        return True
    if word in _OFF:
        return False
    raise ValueError(f"compile enabled must be true or false, got {value!r}")


def compile_enabled(compile_cfg: Any, default: bool = False, *, strict: bool = False) -> bool:
    """Whether ``optimization.compile`` turns compiling on; without an ``enabled`` key, ``default``. A value that is not
    a yes / no raises when ``strict``, else reads as ``default``."""
    value = _read(compile_cfg, "enabled")
    if value is None:
        return default
    try:
        return parse_compile_enabled(value)
    except ValueError:
        if strict:
            raise
        return default


def step_compile_kwargs(compile_cfg: Any, step: str) -> dict[str, Any] | None:
    """The ``torch.compile`` kwargs of one step's section, ``None`` when the section turns it off. A section is on, in
    ``reduce-overhead`` mode and with static shapes unless it says otherwise."""
    section = _read(compile_cfg, step)
    if not _flag(_read(section, "enabled"), default=True):
        return None
    dynamic = _read(section, "dynamic")
    options: dict[str, Any] = {"dynamic": _flag(False if dynamic is None else dynamic, default=True)}
    mode = _read(section, "torch_mode")
    mode = _DEFAULT_MODE if mode is None else mode
    if mode not in _TORCH_DEFAULT_MODE:
        options["mode"] = str(mode)
    return options


def apply_compile(model, compile_cfg: Any) -> None:
    """Compile a ``PerActionCore``'s context prefix (DINO + prefix layers), its action denoising step and its
    consequence prediction step as their sections say, or leave all three eager when ``enabled`` is off. Compiling is
    lazy: the prediction step only builds once a consequence rollout runs."""
    for step in STEPS:
        getattr(model, f"compile_{step}")(None)
    if not compile_enabled(compile_cfg, strict=True):
        return
    for step in STEPS:
        options = step_compile_kwargs(compile_cfg, step)
        if options is None:
            logger.info("PerAction %s: eager (optimization.compile.%s.enabled is off)", step, step)
            continue
        getattr(model, f"compile_{step}")(options)
        logger.info("PerAction %s: torch.compile(%s)", step, options)
