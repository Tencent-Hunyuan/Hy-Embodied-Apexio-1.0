"""The XPolicyLab RoboTwin adapter starts ``apexio-peraction serve core`` with the protocol's settings from deploy.yml."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import yaml

POLICY = Path(__file__).resolve().parents[2] / "examples/benchmarks/robotwin/xpolicylab/ApexioPerAction"


class _Started(Exception):
    pass


def _server_command(monkeypatch, tmp_path, cfg: dict) -> list[str]:
    stubs = {
        "XPolicyLab": types.ModuleType("XPolicyLab"),
        "XPolicyLab.model_template": types.SimpleNamespace(ModelTemplate=object),
        "XPolicyLab.utils": types.ModuleType("XPolicyLab.utils"),
        "XPolicyLab.utils.checkpoint_resolver": types.SimpleNamespace(resolve_checkpoint_root=lambda *a, **k: tmp_path),
        "XPolicyLab.utils.process_data": types.SimpleNamespace(
            get_robot_action_dim_info=lambda env: {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("xpolicylab_apexio_peraction_model", POLICY / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    seen = []

    def popen(cmd, **kwargs):
        seen.append(cmd)
        raise _Started

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    with pytest.raises(_Started):
        module.Model({**cfg, "action_type": "joint", "env_cfg_type": "aloha_agilex"})
    return seen[0]


def test_the_server_runs_fp32_weights_as_the_published_numbers_did(monkeypatch, tmp_path):
    deploy = yaml.safe_load((POLICY / "deploy.yml").read_text())
    cmd = _server_command(monkeypatch, tmp_path, deploy)
    assert "optimization.bf16_weights=false" in cmd and "--compile-enabled=false" in cmd
    assert cmd[cmd.index("--num-denoise-steps") + 1] == "10"
    cmd = _server_command(monkeypatch, tmp_path, {**deploy, "bf16_weights": True})
    assert "optimization.bf16_weights=true" in cmd
