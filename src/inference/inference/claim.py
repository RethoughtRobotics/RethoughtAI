"""Single-writer ownership lease on `/policy/owner` so only the newest policy server drives the robot."""

import os
import socket
import time

CLAIM_TOPIC = '/policy/owner'
CLAIM = f'{time.time():.6f} {socket.gethostname()} {os.getpid()}'  # this process's claim, the same for all its nodes


def newest(claims):
    """The claim with the latest start time."""
    return max(claims, key=lambda c: float(c.split()[0]))


class Claimed:
    """A chunk publisher that publishes only while this process holds the robot."""

    def __init__(self, node, publisher):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self.node, self.publisher = node, publisher
        self.claims = {CLAIM}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, CLAIM_TOPIC, lambda m: self._seen(m.data), latched)
        node.create_publisher(String, CLAIM_TOPIC, latched).publish(String(data=CLAIM))

    @property
    def held(self):
        return newest(self.claims) == CLAIM

    def _seen(self, claim):
        was = self.held
        self.claims.add(claim)
        if was and not self.held:
            self.node.get_logger().warning(f'policy server {claim.split(" ", 1)[1]} took the robot: this one is silent')

    def publish(self, msg):
        if self.held:
            self.publisher.publish(stamp(msg))


def stamp(msg):
    """A chunk (RobotTrajectory) marked as this process's: its joint_trajectory header's frame_id is the claim. The
    gripper joints it carries are frame-free, so the field holds the sender; poses keep their frame on
    multi_dof_joint_trajectory."""
    msg.joint_trajectory.header.frame_id = CLAIM
    return msg


class Owner:
    """For a chunk consumer: accepts(msg) only for a chunk stamped with the newest claim on CLAIM_TOPIC."""

    def __init__(self, node):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String

        self.node, self.claims, self._refused = node, set(), None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, CLAIM_TOPIC, lambda m: self.claims.add(m.data), latched)

    def accepts(self, msg):
        sender = msg.joint_trajectory.header.frame_id
        if self.claims and sender == newest(self.claims):
            return True
        if sender != self._refused:  # once per sender, not per chunk
            self._refused = sender
            self.node.get_logger().warning(
                f'ignoring chunks from {sender or "an unclaimed server"}: only the newest policy server drives the robot'
            )
        return False
