"""ROS 2 (rclpy) side of the example robot client: subscriptions, publishers, the e-stop topic, the control loop.

source /opt/ros/<distro>/setup.bash
python examples/clients/ros/ros2_node.py --config examples/clients/ros/configs/robotwin.yaml
"""

import argparse
import sys
import threading

import client
import messages
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("--config", required=True)
    p.add_argument(
        "--probe", type=float, metavar="SECONDS", help="report the topics and their sync, no server, no publishing"
    )
    p.add_argument("--hold", action="store_true", help="no server: publish the measured state as the command")
    p.add_argument(
        "--interact", action="store_true", help="switch / restart the task from the terminal (config `tasks`)"
    )
    args = p.parse_args(argv)
    client.setup_logging()
    cfg = client.load_config(args.config)

    # Ctrl+C reaches the loop as KeyboardInterrupt with the context still valid, so close() can stop the base
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("apexio_robot_client")
    clock = node.get_clock()

    def now():
        return clock.now().nanoseconds * 1e-9

    sync = client.ObservationSynchronizer(cfg)
    for topic, entries in client.sources(cfg).items():
        cls = messages.msg_class(messages.READ_TYPES[entries[0][1]])
        # best effort receives from reliable and best-effort publishers alike; reliable would miss best-effort cameras
        node.create_subscription(
            cls, topic, lambda msg, e=entries: client.feed(sync, e, msg, now()), qos_profile_sensor_data
        )
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    def spin() -> None:
        try:
            executor.spin()
        except Exception:
            if rclpy.ok():
                raise

    threading.Thread(target=spin, daemon=True).start()
    if args.probe:
        try:
            return client.probe(cfg, sync, now, rclpy.ok, args.probe)
        finally:
            executor.shutdown()
            rclpy.try_shutdown()
    pubs = {
        name: (spec, messages.msg_class(messages.WRITE_TYPES[spec["type"]])) for name, spec in cfg["action"].items()
    }
    pubs = {name: (spec, cls, node.create_publisher(cls, spec["topic"], 10)) for name, (spec, cls) in pubs.items()}
    names = {
        name: node.create_publisher(pubs[name][1], spec["names_topic"], 10)
        for name, spec in cfg["action"].items()
        if spec.get("names_topic")
    }

    def publish(fields: dict) -> None:
        stamp = clock.now().to_msg()
        for name, value in fields.items():
            spec, cls, pub = pubs[name]
            if name in names:  # a driver that takes the joint names next to each command
                names[name].publish(messages.write("joint_state", cls, [], spec, stamp))
            pub.publish(messages.write(spec["type"], cls, value, spec, stamp))

    try:
        runner = client.RosClientRunner(cfg, client.build_backend(cfg, args.hold), sync, publish, now)
    except client.ClientHaltError as e:
        client.log.error("%s", e)
        return 1
    if cfg.get("estop_topic"):
        from std_msgs.msg import Bool

        def on_estop(msg) -> None:
            runner.estop = bool(msg.data)

        node.create_subscription(Bool, cfg["estop_topic"], on_estop, 10)
    if args.interact:
        threading.Thread(target=client.interact, args=(runner, cfg["tasks"]), daemon=True).start()
    try:
        return client.run(runner, rclpy.ok)
    except KeyboardInterrupt:
        return 0
    except Exception:
        if rclpy.ok():
            raise
        return 0  # shut down (Ctrl+C, SIGTERM) in the middle of a tick
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
