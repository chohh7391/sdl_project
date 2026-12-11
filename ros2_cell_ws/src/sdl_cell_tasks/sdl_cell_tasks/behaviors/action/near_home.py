"""Go to a joint target through MoveIt, without the long minimum when the arm is already there.

The bridge slows every plan to the goal's minimum duration (12 s for a home). When a step
starts with the arm parked at home but a hair off it (> MoveIt's 0.001 rad joint tolerance),
MoveIt plans a 0.15 s move and the bridge stretches it to 12 s: 3 of 20 step starts in the
12-10 series waited 12.2 s for nothing (run_13, run_15, run_22). With SDL_HOME_NEAR_SEC set,
a target the arm is already within NEAR_RAD of on every joint gets that minimum instead.
Unset, or farther than NEAR_RAD, or with no joint state seen yet, the minimum is unchanged.
"""

import os

from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

from cho_task_manager.behaviors.action import JointSpaceActionBehavior

#: The farthest any joint may be from the target for the short minimum (0.57 deg).
NEAR_RAD = 0.01


class JointSpaceNearFastBehavior(JointSpaceActionBehavior):
    """JointSpaceActionBehavior whose minimum is SDL_HOME_NEAR_SEC when the arm is already near."""

    def __init__(self, *args, joint_state_topic='/joint_states', **kwargs):
        super().__init__(*args, **kwargs)
        self.far_duration = self.duration
        value = os.environ.get('SDL_HOME_NEAR_SEC', '').strip()
        self.near_sec = float(value) if value else None
        self.joint_state_topic = joint_state_topic
        self._latest = {}
        self._subscription = None

    def setup(self, **kwargs):
        super().setup(**kwargs)
        if self.near_sec is not None:
            self._subscription = self.node.create_subscription(
                JointState, self.joint_state_topic, self._on_joint_state, qos_profile_sensor_data)

    def _on_joint_state(self, msg):
        for name, position in zip(msg.name, msg.position):
            self._latest[name] = position

    def initialise(self):
        self.duration = self.far_duration
        target = self.target_joints
        if self.near_sec is not None and target is not None and target.name:
            missing = [n for n in target.name if n not in self._latest]
            if missing:
                self.node.get_logger().info(
                    f'[{self.name}] no joint state for {missing}: minimum {self.duration:g} s')
            else:
                off = max(abs(self._latest[n] - p) for n, p in zip(target.name, target.position))
                if off <= NEAR_RAD:
                    self.duration = self.near_sec
                self.node.get_logger().info(
                    f'[{self.name}] arm at most {off:.4f} rad from the target: minimum {self.duration:g} s')
        super().initialise()
