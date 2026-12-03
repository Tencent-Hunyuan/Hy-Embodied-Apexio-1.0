"""ROS message <-> vector conversions, shared by ROS 1 and ROS 2: the message classes have the same fields in both.

Poses are xyz + rot6d, the first two columns of the rotation matrix (apexio's convention); ROS quaternions are xyzw.
Images come back RGB uint8 whatever their encoding (cv_bridge's usual ``bgr8`` would hand the model BGR).
"""

from __future__ import annotations

import importlib
import math

import numpy as np

# source kind -> message type it is read from
READ_TYPES = {
    "image": "sensor_msgs/Image",
    "compressed": "sensor_msgs/CompressedImage",
    "joint_state": "sensor_msgs/JointState",
    "pose": "geometry_msgs/PoseStamped",
    "odom_se2": "nav_msgs/Odometry",
    "odom_twist": "nav_msgs/Odometry",
    "pose_se2": "geometry_msgs/PoseStamped",
    "twist_stamped": "geometry_msgs/TwistStamped",
    "wrench": "geometry_msgs/WrenchStamped",
    "float_array": "std_msgs/Float64MultiArray",
    "float": "std_msgs/Float64",
}
# action kind -> message type it is published as, and the action field's dim (None: any)
WRITE_TYPES = {
    "joint_state": "sensor_msgs/JointState",
    "pose": "geometry_msgs/PoseStamped",
    "twist": "geometry_msgs/Twist",
    "twist_stamped": "geometry_msgs/TwistStamped",
    "float_array": "std_msgs/Float64MultiArray",
    "float": "std_msgs/Float64",
}
WRITE_DIMS = {"pose": 9, "twist": 3, "twist_stamped": 3, "float": 1, "float_array": None}
TWISTS = ("twist", "twist_stamped")  # base velocity commands: zero whenever no action goes out


def msg_class(type_name: str):
    package, name = type_name.split("/")
    return getattr(importlib.import_module(f"{package}.msg"), name)


def stamp_s(stamp) -> float:
    """``header.stamp`` in seconds (ROS 2 ``sec`` / ``nanosec``, ROS 1 ``secs`` / ``nsecs``); 0 when unset."""
    if hasattr(stamp, "sec"):
        return stamp.sec + stamp.nanosec * 1e-9
    return stamp.secs + stamp.nsecs * 1e-9


# ---------------------------------------------------------------------------------------------------------- rotations


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(m: np.ndarray) -> tuple:
    """Rotation matrix -> (x, y, z, w), w >= 0."""
    t = np.trace(m)
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4)
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[k] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
        q = (*v, (m[k, j] - m[j, k]) / s)
    return tuple(-c for c in q) if q[3] < 0 else q


def pose_vector(pose) -> np.ndarray:
    """geometry_msgs/Pose -> 9-D xyz + rot6d."""
    p, q = pose.position, pose.orientation
    m = quat_to_matrix(q.x, q.y, q.z, q.w)
    return np.array([p.x, p.y, p.z, *m[:, 0], *m[:, 1]], dtype=np.float32)


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


# -------------------------------------------------------------------------------------------------------------- images

_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}


def image_rgb(msg) -> np.ndarray:
    """sensor_msgs/Image -> HxWx3 uint8 RGB. Row padding (``step``) is honoured."""
    ch = _CHANNELS.get(msg.encoding)
    if ch is None:
        raise ValueError(f"image encoding {msg.encoding!r} is not one of {sorted(_CHANNELS)}")
    rows = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    img = rows[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    if ch == 1:
        return np.ascontiguousarray(np.repeat(img, 3, axis=2))
    if msg.encoding.startswith("bgr"):
        img = img[:, :, 2::-1]
    return np.ascontiguousarray(img[:, :, :3])


def compressed_rgb(msg) -> np.ndarray:
    import cv2

    bgr = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot decode a {msg.format!r} CompressedImage")
    return np.ascontiguousarray(bgr[:, :, ::-1])


# ---------------------------------------------------------------------------------------------------- read and write


def read(kind: str, msg, spec: dict):
    """One subscribed message -> an RGB image (camera kinds) or a float32 state vector."""
    if kind == "image":
        return image_rgb(msg)
    if kind == "compressed":
        return compressed_rgb(msg)
    if kind == "joint_state":
        by_name = dict(zip(msg.name, msg.position))
        missing = [n for n in spec["names"] if n not in by_name]
        if missing:
            raise ValueError(f"{spec['topic']}: JointState has no {missing} (has {list(msg.name)})")
        return np.array([by_name[n] for n in spec["names"]], dtype=np.float32)
    if kind == "pose":
        return pose_vector(msg.pose)
    if kind == "odom_se2":
        p = msg.pose.pose
        return np.array([p.position.x, p.position.y, yaw_of(p.orientation)], dtype=np.float32)
    if kind == "odom_twist":
        t = msg.twist.twist
        return np.array([t.linear.x, t.linear.y, t.angular.z], dtype=np.float32)
    if kind == "pose_se2":
        p = msg.pose
        return np.array([p.position.x, p.position.y, yaw_of(p.orientation)], dtype=np.float32)
    if kind == "twist_stamped":
        t = msg.twist
        return np.array([t.linear.x, t.linear.y, t.angular.z], dtype=np.float32)
    if kind == "wrench":
        f, m = msg.wrench.force, msg.wrench.torque
        return np.array([f.x, f.y, f.z, m.x, m.y, m.z], dtype=np.float32)
    if kind == "float_array":
        return np.asarray(msg.data, dtype=np.float32)
    if kind == "float":
        return np.array([msg.data], dtype=np.float32)
    raise ValueError(f"unknown source kind {kind!r}")


def write(kind: str, cls, values: np.ndarray, spec: dict, stamp):
    """One action field -> a message of ``cls``; ``stamp`` is the adapter's ``header.stamp`` value."""
    v = [float(x) for x in np.asarray(values).reshape(-1)]
    msg = cls()
    if kind == "joint_state":
        msg.header.stamp = stamp
        msg.name = list(spec["names"])
        msg.position = v
    elif kind == "pose":
        from apexio.motion import rot6d_to_matrix

        msg.header.stamp = stamp
        msg.header.frame_id = spec.get("frame_id", "")
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = v[:3]
        q = msg.pose.orientation
        q.x, q.y, q.z, q.w = matrix_to_quat(rot6d_to_matrix(v[3:9]))
    elif kind == "twist":
        msg.linear.x, msg.linear.y, msg.angular.z = v
    elif kind == "twist_stamped":
        msg.header.stamp = stamp
        msg.header.frame_id = spec.get("frame_id", "")
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = v
    elif kind == "float_array":
        msg.data = v
    elif kind == "float":
        msg.data = v[0]
    else:
        raise ValueError(f"unknown action kind {kind!r}")
    return msg
