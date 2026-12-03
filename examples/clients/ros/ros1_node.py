"""ROS 1 (rospy) side of the example robot client: subscriptions, publishers, the e-stop topic, the control loop.

source /opt/ros/noetic/setup.bash      # rospy from a Python >= 3.10 (apexio's floor), e.g. a RoboStack env
python examples/clients/ros/ros1_node.py --config examples/clients/ros/configs/robotwin.yaml
"""

import argparse
import logging
import sys
import threading

import client
import messages
import rospy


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
    args = p.parse_args(rospy.myargv(sys.argv if argv is None else argv)[1:])
    cfg = client.load_config(args.config)

    rospy.init_node("apexio_robot_client", disable_signals=True)
    client.setup_logging()
    logging.getLogger("rospy").setLevel(logging.WARNING)
    now = rospy.get_time
    sync = client.ObservationSynchronizer(cfg)
    for topic, entries in client.sources(cfg).items():
        cls = messages.msg_class(messages.READ_TYPES[entries[0][1]])
        # queue_size 1 keeps only the newest message only if buff_size holds a whole image (rospy's 64 KB default does
        # not)
        rospy.Subscriber(
            topic, cls, lambda msg, e=entries: client.feed(sync, e, msg, now()), queue_size=1, buff_size=2**24
        )
    if args.probe:
        try:
            return client.probe(cfg, sync, now, lambda: not rospy.is_shutdown(), args.probe)
        finally:
            rospy.signal_shutdown("apexio robot client check done")
    pubs, names = {}, {}
    for name, spec in cfg["action"].items():
        cls = messages.msg_class(messages.WRITE_TYPES[spec["type"]])
        pubs[name] = (spec, cls, rospy.Publisher(spec["topic"], cls, queue_size=10))
        if spec.get("names_topic"):
            names[name] = rospy.Publisher(spec["names_topic"], cls, queue_size=10)

    def publish(fields: dict) -> None:
        stamp = rospy.Time.now()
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

        rospy.Subscriber(cfg["estop_topic"], Bool, on_estop, queue_size=10)
    if args.interact:
        threading.Thread(target=client.interact, args=(runner, cfg["tasks"]), daemon=True).start()
    try:
        return client.run(runner, lambda: not rospy.is_shutdown())
    except KeyboardInterrupt:
        return 0
    finally:
        rospy.signal_shutdown("apexio robot client exits")


if __name__ == "__main__":
    sys.exit(main())
