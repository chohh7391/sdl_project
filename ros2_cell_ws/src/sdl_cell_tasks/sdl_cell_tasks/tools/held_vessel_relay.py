# Copyright 2026 Hyunho Cho
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Republish one vessel's pose as the held vessel the pouring controller reads.

    ros2 run sdl_cell_tasks held_vessel_relay --ros-args -p source:=beaker1
    ros2 param set /held_vessel_relay source beaker3

The pouring controller takes the held vessel's pose from ONE topic, fixed when
it is configured (``geometry.vessel_pose_topic``, /perception/object_pose/
held_beaker). In the two-beaker cell that was always beaker1's. In round two's
workflow the source D is drawn from three beakers per run, each published under
its own name (config/perception/three_beakers.yaml), so this node forwards the
run's D there. ``source`` changes at run time; an empty or unknown source
forwards nothing, so the controller never measures the wrong vessel.

Each message is forwarded as it came, stamp and all: the controller judges a
pose's age by its stamp.
"""

import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

PREFIX = '/perception/object_pose/'


class HeldVesselRelay(Node):

    def __init__(self):
        super().__init__('held_vessel_relay')
        self.declare_parameter('vessels', ['beaker1', 'beaker2', 'beaker3'])
        self.declare_parameter('source', '')
        self.declare_parameter('output', PREFIX + 'held_beaker')
        self.vessels = list(self.get_parameter('vessels').value)
        self.source = ''
        self.forwarded = 0
        self.publisher = self.create_publisher(
            PoseStamped, self.get_parameter('output').value, qos_profile_sensor_data)
        for name in self.vessels:
            self.create_subscription(
                PoseStamped, PREFIX + name, lambda m, n=name: self._on_pose(n, m), qos_profile_sensor_data)
        self.add_on_set_parameters_callback(self._on_set)
        self._select(self.get_parameter('source').value)

    def _select(self, source):
        if source and source not in self.vessels:
            return False
        self.source = source
        self.get_logger().info(
            'held vessel: %s' % (PREFIX + source if source else 'none (forwarding nothing)'))
        return True

    def _on_set(self, parameters):
        for p in parameters:
            if p.name == 'source' and not self._select(p.value):
                return SetParametersResult(
                    successful=False, reason='source must be one of %s or empty' % self.vessels)
            if p.name in ('vessels', 'output'):
                return SetParametersResult(successful=False, reason='%s is fixed at start-up' % p.name)
        return SetParametersResult(successful=True)

    def _on_pose(self, name, message):
        if name == self.source:
            self.publisher.publish(message)
            self.forwarded += 1


def main(args=None):
    rclpy.init(args=args)
    node = HeldVesselRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
