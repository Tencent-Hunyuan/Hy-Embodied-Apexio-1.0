"""Local Apexio closed-loop stack launcher (no extra dependencies).

Brings up the full stratified loop in dependency order with prefixed live logs, health-probed startup,
and clean SIGTERM shutdown on Ctrl-C:

    # Mode 1: mock policy, no GPU (Operator Console at http://127.0.0.1:8800)
    python tools/launch_demo.py

    # Mode 2: real PerAction model (local run dir or Hugging Face repo ID)
    python tools/launch_demo.py --checkpoint-dir tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin

    # Optional: connect a live OpenAI-compatible VLM for Cognition-Sys2
    APEXIO_COGNITION_SYS2_API_KEY=... python tools/launch_demo.py \\
        --cognition-sys2-model gpt-4o --cognition-sys2-base-url https://api.openai.com/v1
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = ROOT / "examples" / "robots" / "robotwin" / "profile.yaml"

_COLORS = {
    "peraction": "\033[35m",
    "control": "\033[36m",
    "hub": "\033[34m",
    "trigger": "\033[33m",
    "sys2": "\033[32m",
    "console": "\033[96m",
    "robot": "\033[90m",
}
_RESET = "\033[0m"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _port(requested: int, name: str) -> int:
    """``requested``, or a free port when it is 0 or already taken (9100, the hub's, is also node_exporter's)."""
    if not requested:
        return _free_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as the servers bind: a TIME_WAIT port is free
        try:
            s.bind(("127.0.0.1", requested))
            return requested
        except OSError:
            pass
    port = _free_port()
    print(f"[demo] port {requested} ({name}) is in use: {port} instead", flush=True)
    return port


def _wait_ws(host: str, port: int, timeout_s: float, *, proc: subprocess.Popen | None = None, name: str = "") -> None:
    from websockets.sync.client import connect

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name or 'process'} exited early with code {proc.returncode}")
        try:
            with connect(f"ws://{host}:{port}", open_timeout=0.5, close_timeout=0.5, proxy=None):
                return
        except Exception:
            time.sleep(0.1)
    raise TimeoutError(f"timed out waiting for {name or 'service'} on ws://{host}:{port}")


def _wait_http_ok(url: str, timeout_s: float, *, proc: subprocess.Popen | None = None, name: str = "") -> None:
    deadline = time.monotonic() + timeout_s
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name or 'process'} exited early with code {proc.returncode}")
        try:
            with opener.open(url, timeout=1.0) as resp:
                if 200 <= resp.status < 300:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.15)
    raise TimeoutError(f"timed out waiting for {name or url} ({url})")


def _start_mock_policy_server(layout, port: int, horizon: int, fps: float):
    """Lightweight Policy Protocol v3 WebSocket server for local demos without a GPU."""
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    from apexio.wire import array_codec
    from apexio.wire.policy import (
        MSG_ACTION,
        MSG_OBS,
        MSG_PING,
        MSG_PONG,
        MSG_PREDICTION,
        MSG_PREDICTION_ACK,
        MSG_RESET,
        MSG_RESET_ACK,
        handshake_payload,
    )

    pong = handshake_payload(
        capabilities=["state", "vision_realized", "predicted_state", "vision_prediction", "progress"],
        action_dim=layout.model_action_dim,
        state_dim=layout.state_dim,
        gripper_dims=list(layout.gripper_action),
        state_gripper_dims=list(layout.gripper_state),
        state_fields=[(name, dim) for name, dim, _ in layout.state_fields],
        action_fields=[(name, dim) for name, dim, _ in layout.model_action_fields],
        cameras=[cam.policy_name for cam in layout.cameras],
        image_size=(192, 256),
        frame_offsets=(0, horizon),
        control_fps=fps,
        embodiment=layout.embodiment or "mock",
    )

    def handler(ws) -> None:
        step = 0
        pending_pred: dict[str, Any] | None = None
        try:
            for raw in ws:
                req = array_codec.unpackb(bytes(raw))
                kind = req.get("type", MSG_OBS)
                if kind == MSG_PING:
                    ws.send(array_codec.packb({"type": MSG_PONG, **pong}))
                elif kind == MSG_RESET:
                    step = 0
                    pending_pred = None
                    ws.send(array_codec.packb({"type": MSG_RESET_ACK}))
                elif kind == MSG_PREDICTION:
                    tag = req.get("tag")
                    ws.send(array_codec.packb({"type": MSG_PREDICTION_ACK}))
                    if tag is not None:
                        pending_pred = {
                            "tag": tag,
                            "state": np.zeros((horizon, layout.state_dim), dtype=np.float16),
                            "vision": np.zeros((12, 8), dtype=np.float16),
                            "prediction_ms": 0.5,
                        }
                elif kind == MSG_OBS:
                    count = int(req.get("count", 1))
                    step += count
                    phase = 0.05 * math.sin(step * 0.08)
                    action = np.full(layout.model_action_dim, phase, dtype=np.float32)
                    for gi in layout.gripper_action:
                        action[gi] = 0.5 + 0.4 * math.sin(step * 0.04)
                    actions = [action.tolist() for _ in range(count)]
                    reply: dict[str, Any] = {
                        "type": MSG_ACTION,
                        "action": actions[0],
                        "actions": actions,
                        "step": step,
                        "latency_ms": 1.0,
                    }
                    if req.get("aux"):
                        progress = min(0.95, (step % 180) / 180.0)
                        reply["aux"] = {
                            "tag": req["aux"].get("tag"),
                            "progress": progress,
                            "state": np.zeros(layout.state_dim, dtype=np.float16),
                            "field_ids": np.zeros(12, dtype=np.int16),
                            "vision_realized": np.zeros((12, 8), dtype=np.float16),
                        }
                        if pending_pred is not None:
                            reply["aux_prediction"], pending_pred = pending_pred, None
                    ws.send(array_codec.packb(reply))
        except ConnectionClosed:
            pass

    ws_log = logging.getLogger("apexio.mock_policy.ws")
    ws_log.setLevel(logging.CRITICAL)
    server = serve(handler, "127.0.0.1", port, max_size=32 * 1024 * 1024, ping_interval=None, logger=ws_log)
    threading.Thread(target=server.serve_forever, name="mock-policy", daemon=True).start()
    return server


def _run_mock_robot(host: str, port: int, layout, hz: float, stop: threading.Event, use_color: bool) -> None:
    """Synthetic robot client pushing live animated frames + state over Robot Protocol v2."""
    from apexio.wire.robot.client import WebSocketClientTransport
    from apexio.wire.robot.schema import ControlRequest, GoalSpec, ObservationFrame

    client = WebSocketClientTransport(host=host, port=port, connect_timeout_s=15.0)
    prefix = f"{_COLORS['robot']}[robot]{_RESET}" if use_color else "[robot]"
    try:
        client.set_goal("demo-goal", GoalSpec(language="demo: wave arms smoothly"))
        print(f"{prefix} connected to ws://{host}:{port}, streaming synthetic observations at {hz:.0f} Hz", flush=True)
        step = 0
        period = 1.0 / max(hz, 1.0)
        cam_names = [cam.name for cam in layout.cameras]
        while not stop.is_set():
            t0 = time.monotonic()
            # Generate lightweight 120x160 RGB frames with a moving bar so Console looks alive
            bar = (step * 4) % 160
            images = {}
            for idx, cam in enumerate(cam_names):
                frame = np.full((120, 160, 3), 24 + idx * 18, dtype=np.uint8)
                frame[:, bar : min(160, bar + 16), idx % 3] = 220
                images[cam] = frame
            state = tuple(0.05 * math.sin(step * 0.08 + i * 0.2) for i in range(layout.state_dim))
            obs = ObservationFrame(step=step, state=state, images=images, timestamp_ns=time.time_ns())
            client.predict(ControlRequest(request_id=f"demo-{step}", history=(obs,)))
            step += 1
            remaining = period - (time.monotonic() - t0)
            if remaining > 0:
                stop.wait(remaining)
    except Exception as exc:
        if not stop.is_set():
            print(f"{prefix} stopped: {exc}", file=sys.stderr, flush=True)
    finally:
        client.close()


class _ProcessGroup:
    """Starts child processes with prefixed log streaming and guarantees reverse-order shutdown."""

    def __init__(self, *, use_color: bool) -> None:
        self.use_color = use_color
        self.procs: list[tuple[str, subprocess.Popen]] = []

    def spawn(self, name: str, cmd: list[str], *, env: dict[str, str]) -> subprocess.Popen:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        self.procs.append((name, proc))
        threading.Thread(target=self._pump, args=(name, proc), name=f"log-{name}", daemon=True).start()
        return proc

    def _pump(self, name: str, proc: subprocess.Popen) -> None:
        color = _COLORS.get(name, "") if self.use_color else ""
        reset = _RESET if self.use_color else ""
        tag = f"{color}[{name:>9}]{reset}"
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(f"{tag} {line}")
        sys.stdout.flush()

    def stop_all(self) -> None:
        for _, proc in reversed(self.procs):
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic() + 3.0
        for _, proc in reversed(self.procs):
            if proc.poll() is None:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    proc.kill()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="launch_demo.py",
        description="Launch a complete local Apexio stack (a mock policy without a GPU by default, or a PerAction checkpoint).",
    )
    p.add_argument("--profile", default=str(DEFAULT_PROFILE), help="deployment profile YAML")
    p.add_argument(
        "--checkpoint-dir",
        default=None,
        help="local PerAction run dir or Hugging Face repo_id (e.g. tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin); "
        "omit for the mock policy (no GPU)",
    )
    p.add_argument("--device", default="cuda:0", help="GPU device when --checkpoint-dir is given")
    p.add_argument(
        "--compile-enabled", action="store_true", help="enable torch.compile CUDA graphs with --checkpoint-dir"
    )
    p.add_argument("--cognition-sys2-model", default="", help="OpenAI-compatible model for Cognition-Sys2 oneshot mode")
    p.add_argument(
        "--cognition-sys2-base-url", default="", help="OpenAI-compatible base URL for Cognition-Sys2 oneshot mode"
    )
    p.add_argument("--console-port", type=int, default=8800, help="Operator Console HTTP port (0 = auto free port)")
    p.add_argument("--control-port", type=int, default=9000, help="Robot Protocol v2 port (0 = auto free port)")
    p.add_argument("--health-port", type=int, default=9001, help="Control health /info port (0 = auto free port)")
    p.add_argument("--hub-port", type=int, default=9100, help="Stream hub port (0 = auto free port)")
    p.add_argument("--stream-port", type=int, default=9101, help="Control internal stream port (0 = auto free port)")
    p.add_argument("--gateway-port", type=int, default=9300, help="Cognition-Sys2 gateway port (0 = auto free port)")
    p.add_argument("--policy-port", type=int, default=8848, help="Policy server port (0 = auto free port)")
    p.add_argument("--no-mock-robot", action="store_true", help="do not start the synthetic robot client")
    p.add_argument("--robot-hz", type=float, default=10.0, help="synthetic robot client frame rate (Hz)")
    p.add_argument(
        "--exit-after-s", type=float, default=0.0, help="auto-exit cleanly after this many seconds (for smoke tests)"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    from apexio.control.config import ControlConfig

    args = build_parser().parse_args(argv)
    profile_path = str(Path(args.profile).resolve())
    cfg = ControlConfig.from_profile(profile_path)
    if cfg.layout is None:
        raise SystemExit(f"{profile_path} must define control.layout")

    policy_port = _port(args.policy_port, "policy")
    control_port = _port(args.control_port, "control")
    health_port = _port(args.health_port, "health")
    stream_port = _port(args.stream_port, "stream")
    hub_port = _port(args.hub_port, "hub")
    gateway_port = _port(args.gateway_port, "gateway")
    console_port = _port(args.console_port, "console")

    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "APEXIO_LOG_COLOR": "0"}
    env.pop("PYTHONPATH", None)
    group = _ProcessGroup(use_color=use_color)
    mock_policy = None
    stop = threading.Event()

    def _on_signal(*_a) -> None:
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)

    shared_overrides = [
        "control.host=127.0.0.1",
        f"control.port={control_port}",
        f"control.health_port={health_port}",
        f"control.stream_port={stream_port}",
        f"control.policy.url=127.0.0.1:{policy_port}",
        "hub.host=127.0.0.1",
        f"hub.port={hub_port}",
        "hub.recording.dir=",
    ]

    try:
        if args.checkpoint_dir:
            p_proc = group.spawn(
                "peraction",
                [
                    sys.executable,
                    "-m",
                    "apexio_peraction",
                    "serve",
                    "core",
                    "--checkpoint-dir",
                    args.checkpoint_dir,
                    "--device",
                    args.device,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(policy_port),
                    f"--compile-enabled={'true' if args.compile_enabled else 'false'}",
                ],
                env=env,
            )
            # the server binds once loaded and warmed up: ~3.5 min for m on a BW1000, more with --compile-enabled
            _wait_ws("127.0.0.1", policy_port, 1800.0, proc=p_proc, name="peraction")
        else:
            mock_policy = _start_mock_policy_server(
                cfg.layout, policy_port, cfg.policy.actions_per_chunk, cfg.policy.control_fps
            )
            _wait_ws("127.0.0.1", policy_port, 5.0, name="mock-policy")

        c_proc = group.spawn(
            "control",
            [sys.executable, "-m", "apexio", "control", "--profile", profile_path, *shared_overrides],
            env=env,
        )
        _wait_http_ok(f"http://127.0.0.1:{health_port}/readyz", 20.0, proc=c_proc, name="control")

        h_proc = group.spawn(
            "hub",
            [sys.executable, "-m", "apexio", "hub", "--profile", profile_path, *shared_overrides],
            env=env,
        )
        _wait_ws("127.0.0.1", hub_port, 15.0, proc=h_proc, name="hub")

        group.spawn(
            "trigger",
            [
                sys.executable,
                "-m",
                "apexio",
                "trigger",
                "--profile",
                profile_path,
                "--stream",
                f"ws://127.0.0.1:{hub_port}",
                *shared_overrides,
            ],
            env=env,
        )

        sys2_overrides = [f"cognition_sys2.gateway.port={gateway_port}"]
        if args.cognition_sys2_model and args.cognition_sys2_base_url:
            sys2_overrides += [
                "cognition_sys2.mode=oneshot",
                f"cognition_sys2.model={args.cognition_sys2_model}",
                f"cognition_sys2.base_url={args.cognition_sys2_base_url}",
            ]
        else:
            sys2_overrides += ["cognition_sys2.mode=external"]
        s2_proc = group.spawn(
            "sys2",
            [
                sys.executable,
                "-m",
                "apexio",
                "cognition-sys2",
                "--profile",
                profile_path,
                "--stream",
                f"ws://127.0.0.1:{hub_port}",
                *shared_overrides,
                *sys2_overrides,
            ],
            env=env,
        )
        if not (args.cognition_sys2_model and args.cognition_sys2_base_url):
            _wait_ws("127.0.0.1", gateway_port, 15.0, proc=s2_proc, name="cognition-sys2")

        con_proc = group.spawn(
            "console",
            [
                sys.executable,
                "-m",
                "apexio",
                "console",
                "--profile",
                profile_path,
                "--stream",
                f"ws://127.0.0.1:{hub_port}",
                f"console.port={console_port}",
                *shared_overrides,
            ],
            env=env,
        )
        _wait_http_ok(f"http://127.0.0.1:{console_port}/api/snapshot", 15.0, proc=con_proc, name="console")

        robot_thread = None
        if not args.no_mock_robot:
            robot_thread = threading.Thread(
                target=_run_mock_robot,
                args=("127.0.0.1", control_port, cfg.layout, args.robot_hz, stop, use_color),
                name="mock-robot",
                daemon=True,
            )
            robot_thread.start()

        mode_desc = f"PerAction ({args.checkpoint_dir})" if args.checkpoint_dir else "mock policy, no GPU"
        print(
            "\n" + "=" * 64 + "\n"
            f"Apexio local stack ready ({mode_desc})\n"
            f"  Operator Console : http://127.0.0.1:{console_port}\n"
            f"  Control /info    : http://127.0.0.1:{health_port}/info\n"
            f"  Stream Hub       : ws://127.0.0.1:{hub_port}\n"
            f"  Sys2 Gateway     : ws://127.0.0.1:{gateway_port}\n"
            "Press Ctrl-C to stop all processes cleanly.\n" + "=" * 64 + "\n",
            flush=True,
        )

        deadline = time.monotonic() + args.exit_after_s if args.exit_after_s > 0 else None
        while not stop.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break
            for name, proc in group.procs:
                rc = proc.poll()
                if rc is not None:
                    print(f"[launcher] {name} exited with code {rc}; shutting down stack.", file=sys.stderr, flush=True)
                    return rc or 1
            stop.wait(0.25)
        return 0
    finally:
        stop.set()
        group.stop_all()
        if mock_policy is not None:
            mock_policy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
