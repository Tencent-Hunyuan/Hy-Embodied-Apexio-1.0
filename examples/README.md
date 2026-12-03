# Examples

A robot reaches apexio through two layers: a **robot client**, the process that reads the robot's sensors and drives
its actuators at the control rate, and an **adapter** that connects that client to one of apexio's two robot-side
protocols:

| Protocol | Server | What the client gets |
|---|---|---|
| [Policy Protocol v3](../docs/protocols/policy.md) | `apexio-peraction serve core` | action chunks; the client's own loop does the rest |
| [Robot Protocol v2](../docs/protocols/robot.md) | `apexio control` | the whole loop: trigger, cognition_sys2, console, e-stop, recordings |

## 1. Does the robot have a client?

* **No, and it is driven over ROS 1 / ROS 2 topics**: [`clients/ros`](clients/ros/README.md). Both adapters
  are built in (`backend: policy` or `backend: control`), so it covers the second layer too.
* **No, and not over ROS**: write one, with the ROS-free core of `clients/ros/client.py` (`ObservationSynchronizer`,
  `RosClientRunner`) as the template.
* **Yes**: keep it and add an adapter (next section).

## 2. Which protocol does the adapter speak?

Either way, start from [`clients/minimal_loop.py`](clients/minimal_loop.py): one loop for both protocols, with two
functions to fill in (`Robot.read`, `Robot.apply`).

* **Policy protocol** (`minimal_loop.py policy HOST:8848`): a real adapter in
  [`benchmarks/robotwin`](benchmarks/robotwin/README.md), for a simulator that pauses for the policy.
* **Robot Protocol v2** (`minimal_loop.py control HOST:9000`): a real deployment in [`robots/agibot_g2`](robots/agibot_g2/README.md).
  `apexio control` also needs a profile whose `control.layout` matches the checkpoint: start from
  `robots/agibot_g2/profile.yaml` (skills) or `robots/robotwin/profile.yaml` (none).

| Example | Robot client | Protocol | Adapter |
|---|---|---|---|
| `clients/ros` | this example (ROS 1 / ROS 2) | either (`backend:`) | `ControlBackend` / `PolicyBackend` in `client.py` |
| `clients/ros/configs/g2.yaml` | this example, on an AgiBot G2 | policy | the same |
| `clients/minimal_loop.py` | yours | either (`control` / `policy`) | this file |
| `benchmarks/robotwin` | the environment's: XPolicyLab, RoboTwin's eval harness | policy | `xpolicylab/ApexioPerAction/model.py` |
| `robots/agibot_g2` | the G2's own (not in this repository), or `clients/ros` | Robot Protocol v2 | the G2 client's; this folder is the apexio side |
| `robots/robotwin` | `clients/ros` with `clients/ros/configs/robotwin.yaml`, `backend: control` | Robot Protocol v2 | `ControlBackend` |

Action space follows the deployment, not the adapter: **end-effector poses on a real robot** (`robots/agibot_g2`) with
**joint space in RoboTwin** (`benchmarks/robotwin`) is the configuration to aim for — eef hand poses survive the
differences between rigs, joints are what RoboTwin's demos and `--action-type joint` eval use.

[`plugins/`](plugins) is neither layer: devices and forwarders on the stream hub
([docs/guides/extending.md](../docs/guides/extending.md#plugins-and-devices)).
