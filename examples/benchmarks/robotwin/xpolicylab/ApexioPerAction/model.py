"""XPolicyLab adapter for apexio PerAction on RoboTwin 2.0 (``aloha_agilex``, ``action_type=joint``).

Uses only apexio's public surface: it starts ``apexio-peraction serve core`` (a child process on this policy GPU, loopback port)
and speaks the policy protocol to it with ``apexio.wire.policy.PolicyClient``, the path a robot deploy takes.
``reset`` per episode; per ``get_action`` one ``obs``: ``cam_head`` / ``cam_left_wrist`` / ``cam_right_wrist``
fitted to the handshake's ``image_size``, the bare instruction and the 14-D state ``[left arm 6, left gripper,
right arm 6, right gripper]`` (the order of XPolicyLab's LeRobot export and of ``configs/embodiment/robotwin_joint14.yaml``);
the reply's ``replan_steps`` actions go back as XPolicyLab joint action dicts.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

POLICY_DIR = Path(__file__).resolve().parent
# XPolicyLab camera -> the checkpoint's policy-protocol camera (<embodiment camera>_camera)
CAMERAS = {"cam_head": "head_camera", "cam_left_wrist": "left_wrist_camera", "cam_right_wrist": "right_wrist_camera"}
SIDES = ("left", "right")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rgb(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr.astype(np.uint8, copy=False))


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        self.cfg = dict(model_cfg)
        if self.cfg.get("action_type") != "joint":
            raise ValueError(f"ApexioPerAction serves joint checkpoints (action_type=joint), got {self.cfg.get('action_type')!r}")
        dims = get_robot_action_dim_info(self.cfg["env_cfg_type"])
        self.arm_dims, self.ee_dims = list(dims["arm_dim"]), list(dims["ee_dim"])
        if len(self.arm_dims) != 2:
            raise ValueError(f"ApexioPerAction is dual-arm, {self.cfg['env_cfg_type']} has {dims}")
        from apexio.wire.policy import PolicyClient, fit_image

        self._fit = fit_image
        ckpt = resolve_checkpoint_root(self.cfg, POLICY_DIR / "checkpoints", policy_dir=POLICY_DIR)
        ckpt_dir, ckpt_file = (ckpt.parent, ckpt.name) if ckpt.suffix == ".safetensors" else (ckpt, None)
        steps = int(self.cfg.get("denoise_steps") or 10)
        compile_on = str(self.cfg.get("compile", False)).strip().lower() in ("1", "true", "yes", "on")
        bf16 = str(self.cfg.get("bf16_weights", False)).strip().lower() in ("1", "true", "yes", "on")
        port = _free_port()
        cmd = [sys.executable, "-m", "apexio_peraction.cli", "serve", "core", "--checkpoint-dir", str(ckpt_dir), "--host", "127.0.0.1",
               "--port", str(port), "--num-denoise-steps", str(steps), f"--compile-enabled={str(compile_on).lower()}",
               f"optimization.bf16_weights={str(bf16).lower()}"]
        if ckpt_file:
            cmd += ["--checkpoint-file", ckpt_file]
        print(f"[ApexioPerAction] starting {' '.join(cmd)}", flush=True)
        # PR_SET_PDEATHSIG: the server dies with this process even on SIGKILL (no orphan left on the GPU)
        self._server = subprocess.Popen(cmd, env=dict(os.environ),
                                        preexec_fn=lambda: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM))
        atexit.register(self.close)
        timeout = float(self.cfg.get("server_timeout_s") or 1200)
        deadline = time.monotonic() + timeout
        while True:  # the server binds its port only once the model is loaded and warmed up
            if self._server.poll() is not None:
                raise RuntimeError(f"apexio-peraction serve core exited with {self._server.returncode} before it was ready")
            try:
                self.client = PolicyClient(f"127.0.0.1:{port}", open_timeout=5)
                break
            except OSError:
                if time.monotonic() > deadline:
                    self.close()
                    raise TimeoutError(f"apexio-peraction serve core not ready on port {port} after {timeout:.0f} s")
                time.sleep(2)
        pong = self.client.handshake()
        want = sum(self.arm_dims) + sum(self.ee_dims)
        layout = pong["layout"]
        if (layout["action_dim"], layout["state_dim"]) != (want, want) or sorted(pong["cameras"]) != sorted(CAMERAS.values()):
            raise ValueError(f"{ckpt_dir} does not fit {self.cfg['env_cfg_type']} ({want}-D joints, cameras "
                             f"{sorted(CAMERAS.values())}): {layout}, {pong['cameras']}")
        self.image_size = pong["image_size"]
        self.replan_steps = int(self.cfg.get("replan_steps") or 15)
        self._obs = None
        print(f"[ApexioPerAction] serving {ckpt_dir} ({ckpt_file or 'latest'}) on 127.0.0.1:{port}, "
              f"embodiment={pong['embodiment']}, denoise_steps={steps}, replan_steps={self.replan_steps}", flush=True)

    def close(self) -> None:
        server = getattr(self, "_server", None)
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()

    def update_obs(self, obs):
        self._obs = obs

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise NotImplementedError("ApexioPerAction keeps one episode per policy server (eval_batch: false)")
        self._obs = obs_list[0]

    def get_action(self):
        if self._obs is None:
            raise RuntimeError("get_action called before update_obs")
        obs = self._obs
        instruction = obs.get("instruction") or obs.get("instructions") or ""
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else ""
        st = obs["state"]
        state = np.concatenate([np.asarray(st[f"{s}_{k}"], dtype=np.float32).reshape(-1)
                                for s in SIDES for k in ("arm_joint_state", "ee_joint_state")])
        images = {dst: self._fit(_rgb(obs["vision"][src]["color"]), *self.image_size) for src, dst in CAMERAS.items()}
        reply = self.client.send({"type": "obs", "instruction": str(instruction).strip(), "state": state.tolist(),
                                  "count": self.replan_steps, "images": images})
        out, cuts = [], np.cumsum([0, self.arm_dims[0], self.ee_dims[0], self.arm_dims[1], self.ee_dims[1]])
        for a in reply.get("actions") or [reply["action"]]:
            a = np.asarray(a, dtype=np.float32)
            parts = [a[cuts[i]:cuts[i + 1]] for i in range(4)]
            out.append({f"{s}_{k}": parts[2 * j + i] for j, s in enumerate(SIDES)
                        for i, k in enumerate(("arm_joint_state", "ee_joint_state"))})
        return out

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and len(list(env_idx_list)) != 1:
            raise NotImplementedError("ApexioPerAction keeps one episode per policy server (eval_batch: false)")
        return [self.get_action()]

    def reset(self):
        self._obs = None
        self.client.send({"type": "reset"})
