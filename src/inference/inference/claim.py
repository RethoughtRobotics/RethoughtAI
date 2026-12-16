"""One policy server publishes plans at a time: a semaphore on a latched topic, the newest server holding it.

A chunk carries no sender, so two servers on one chunk topic would interleave their plans on the robot. Each server
process claims the robot when it starts by publishing `<start time> <host> <pid>` on CLAIM_TOPIC (latched, so a server
started later still sees it), and publishes its chunks only while its claim is the newest it has seen: a new server
takes the robot, the one before it falls silent (and says so), and the policy runtime never has to choose.
"""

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
            self.publisher.publish(msg)
