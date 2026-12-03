"""End to end: a scripted PerAction websocket server <- ``python -m apexio control`` <- a real Robot Protocol v2 client."""

import json
import socket
import time
import urllib.request

import numpy as np
from conftest import G2_STATE_DIM, control_and_hub, fake_policy_server, free_port, hub_stream

from apexio.wire.policy import fetch_info
from apexio.wire.robot.client import WebSocketClientTransport
from apexio.wire.robot.schema import ControlRequest, ObservationFrame


def _lan_address():
    """This host's address on its default route, or None without one (a UDP connect sends nothing)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            address = s.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


def _accepts(host, port):
    try:
        socket.create_connection((host, port), timeout=1).close()
    except OSError:
        return False
    return True


def test_control_cli_serves_robot_protocol_v2_through_the_remote_policy(tmp_path):
    policy_port = free_port()
    server = fake_policy_server(policy_port)
    remote = None
    try:
        with control_and_hub(policy_port, tmp_path) as ports:
            client = WebSocketClientTransport(host="127.0.0.1", port=ports.wire, connect_timeout_s=10)
            assert client.metadata().action_dim == 35 and client.metadata().model_kind == "peraction"
            images = {c: np.zeros((8, 8, 3), np.uint8) for c in ("head", "left_wrist", "right_wrist")}
            frame = ObservationFrame(
                step=1, state=tuple([0.0] * G2_STATE_DIM), images=images, timestamp_ns=time.time_ns()
            )
            response = client.predict(ControlRequest(request_id="r0", history=(frame,)))
            assert len(response.chunk.actions) == 15
            client.close()
            # GET /info on the health port: the wire contract, the layout and the policy handshake control accepted
            with urllib.request.urlopen(f"http://127.0.0.1:{ports.health}/info", timeout=5) as reply:
                info = json.loads(reply.read())
            assert info["server"] == "apexio control" and info["wire"]["action_dim"] == 35
            assert info["layout"]["embodiment"] == info["wire"]["embodiment"]
            assert info["policy"]["handshake"]["layout"]["state_dim"] == G2_STATE_DIM
            assert info["policy"]["info"] == f"http://127.0.0.1:{policy_port}/info"
            assert fetch_info(f"127.0.0.1:{policy_port}") is None  # a policy server without /info: nothing, no error
            lan = _lan_address()  # control.host=127.0.0.1: the health port stays on loopback with the wire port
            assert lan is None or not _accepts(lan, ports.health)
            remote = hub_stream(ports.hub, ["meta.*"])
            deadline = time.monotonic() + 10
            # seeded state reaches the hub's subscribers, and so does the hub's own run record (through control)
            while remote.latest("meta.skills.instructions") is None or remote.latest("meta.run.hub") is None:
                assert time.monotonic() < deadline
                time.sleep(0.05)
    finally:
        if remote is not None:
            remote.close()
        server.shutdown()
    assert list((tmp_path / "rec").rglob("meta.skills*"))  # the hub recorded it
