"""Alert forwarder: an e-stop, a rejected command or a component that went silent becomes one alert line.

    python examples/plugins/alert.py --stream ws://ROBOT:9100 [--silent-s 5]

Subscribes to four sparse channels only (never images). Replace ``send`` with a chat webhook or a pager.
"""

import argparse
import time

from apexio.stream.transport import RemoteStream


def send(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("--stream", required=True)
    p.add_argument("--silent-s", type=float, default=5.0)
    a = p.parse_args(argv)
    channels = ("control.command", "control.report", "system.event", "diagnostics.health")
    stream = RemoteStream(a.stream, subscribe=list(channels), since="now")
    cursors = {c: stream.channel(c).cursor("now") for c in channels}
    last_seen, silent = {}, set()
    try:
        while True:
            for item in cursors["control.command"].poll():
                if item.value.kind in ("estop", "estop_release"):
                    send(f"{item.value.kind} by {item.value.issuer}")
            for item in cursors["control.report"].poll():
                if item.value.status == "rejected":
                    send(f"command {item.value.cmd_id} rejected: {item.value.detail}")
            for item in cursors["system.event"].poll():
                if item.value.payload.get("source"):
                    send(f"external event from {item.value.payload['source']}: {item.value.text or item.value.kind}")
            for item in cursors["diagnostics.health"].poll():
                last_seen[item.value.role] = time.monotonic()
                if item.value.role in silent:
                    silent.discard(item.value.role)
                    send(f"{item.value.role} is back")
            for role, t in last_seen.items():
                if role not in silent and time.monotonic() - t > a.silent_s:
                    silent.add(role)
                    send(f"{role} has been silent for {a.silent_s:.0f} s")
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()


if __name__ == "__main__":
    main()
