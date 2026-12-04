#!/usr/bin/env python3
"""Tool-changer length from one touch-off: the closed AG-95 jaw tip held on the bench.

    jaw_touchoff.py [BENCH_Z]          (default -0.013; the bringup must be running)

Jog the CLOSED jaw tip onto the bench top on the pendant, tool roughly straight
down, start the bringup (it holds the pose), then run this. It reads tool_tcp
(the flange face, whatever the description hangs below it) and the tool axis
from TF, and

    L_real = (BENCH - p_z) / a_z        flange face -> closed jaw tip

where p is the flange face and a the tool axis (tool_tcp +z) in base_link. The
description's AG-95 reaches 200.8 mm past its own mounting face (meshes/ag95), so
fr5_stage1.config.yaml's tool_changer.length is L_real - 200.8 mm, less the D435
wrist mount's 4 mm ring when tool_changer.camera_mount_deg is set (the
description adds that itself).

2026-12-02, Magbot, no camera mount: L_real 371.6 mm -> length 0.1708.
"""
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

BENCH = float(sys.argv[1]) if len(sys.argv) > 1 else -0.013
TIP_MODEL = 0.2008          # closed jaw tip past the flange face, upstream meshes
GRASP_UPSTREAM = 0.190      # upstream grasp_link, for reference

rclpy.init()
node = Node('jaw_offset')
buf = Buffer()
TransformListener(buf, node)
joints = {}
node.create_subscription(JointState, '/joint_states',
                         lambda m: joints.update(zip(m.name, m.position)), qos_profile_sensor_data)

tf = None
for _ in range(100):
    rclpy.spin_once(node, timeout_sec=0.1)
    try:
        tf = buf.lookup_transform('world' if buf.can_transform('world', 'tool_tcp', rclpy.time.Time()) else 'base_link',
                                  'tool_tcp', rclpy.time.Time())
        if joints:
            break
    except Exception:
        pass
if tf is None:
    sys.exit('no transform to tool_tcp: is the bringup up?')

t, q = tf.transform.translation, tf.transform.rotation
x, y, z, w = q.x, q.y, q.z, q.w
a = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))   # tool_tcp +z in parent
p = (t.x, t.y, t.z)
tilt = math.degrees(math.acos(max(-1.0, min(1.0, -a[2]))))
tip = tuple(p[i] + TIP_MODEL * a[i] for i in range(3))

print('frame          %s -> tool_tcp' % tf.header.frame_id)
print('joints (deg)   ' + '  '.join('%s %.2f' % (n, math.degrees(joints[n]))
                                    for n in ('j1', 'j2', 'j3', 'j4', 'j5', 'j6') if n in joints))
print('flange face    x %.4f  y %.4f  z %.4f m' % p)
print('tool axis      (%.4f, %.4f, %.4f), %.2f deg off straight down' % (a + (tilt,)))
print('model tip      z %.4f m  (closed jaws, %.1f mm past the face, no changer)' % (tip[2], 1000 * TIP_MODEL))
if a[2] > -0.5:
    sys.exit('the tool is not pointing down; no bench touch-off from this pose')
L = (BENCH - p[2]) / a[2]
print('bench          z %.4f m' % BENCH)
print('real face->tip %.1f mm along the tool axis' % (1000 * L))
print('OFFSET         %.1f mm  (= real - model %.1f mm); vs upstream grasp_link 190 mm: %.1f mm'
      % (1000 * (L - TIP_MODEL), 1000 * TIP_MODEL, 1000 * (L - GRASP_UPSTREAM)))
print('tool_changer.length %.4f without the camera mount, %.4f with it (its 4 mm ring is in the description)'
      % (L - TIP_MODEL, L - TIP_MODEL - 0.004))
node.destroy_node()
rclpy.shutdown()
