"""Single-writer ownership lease on `/policy/owner` so only the newest policy server drives the robot."""

import os
import socket
import time

LEASE_TOPIC = '/policy/owner'
LEASE_ID = f'{time.time():.6f} {socket.gethostname()} {os.getpid()}'


def newest(leases):
    return max(leases, key=lambda item: float(item.split()[0]))


def stamp(msg):
    """Tag `msg` with this process's lease ID in `joint_trajectory.header.frame_id`."""
    msg.joint_trajectory.header.frame_id = LEASE_ID
    return msg


class LeasedPublisher:
    """Publisher that forwards chunks only while this process holds the newest lease."""

    def __init__(self, node, publisher):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self.node, self.publisher = node, publisher
        self.leases = {LEASE_ID}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, LEASE_TOPIC, lambda m: self._seen(m.data), latched)
        node.create_publisher(String, LEASE_TOPIC, latched).publish(String(data=LEASE_ID))

    @property
    def held(self):
        return newest(self.leases) == LEASE_ID

    def _seen(self, lease_id):
        was = self.held
        self.leases.add(lease_id)
        if was and not self.held:
            self.node.get_logger().warning(
                f'policy server {lease_id.split(" ", 1)[1]} took the lease: this server is silent'
            )

    def publish(self, msg):
        if self.held:
            self.publisher.publish(stamp(msg))


class LeaseGuard:
    """Consumer guard that accepts chunks only from the newest lease on `LEASE_TOPIC`."""

    def __init__(self, node):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self.node, self.leases, self._refused = node, set(), None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, LEASE_TOPIC, lambda m: self.leases.add(m.data), latched)

    def accepts(self, msg):
        sender = msg.joint_trajectory.header.frame_id
        if self.leases and sender == newest(self.leases):
            return True
        if sender != self._refused:
            self._refused = sender
            self.node.get_logger().warning(
                f'ignoring chunks from {sender or "an unleased server"}: only the newest policy server drives the robot'
            )
        return False
