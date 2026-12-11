#!/usr/bin/env python3
"""Point the AG-95's jaw tips at a bench spot, so a support can be set down under them.

A support (hardware/riser, 80 x 80 x 37) is not perceived: the planner takes it at the xy the
run declares (plan_remote.sh --place X,Y, or the riser --risers puts under a beaker). So it
has to stand where the base frame says, and the robot is the one thing in the cell that knows
the base frame. This prints the tool_change.py `line` moves that bring the closed jaw tips
straight above (X, Y), HEIGHT over the support's top. Then the author slides the support under
them until the top cross sits below the tips. It also prints the same moves in reverse, to go
back. It MOVES NOTHING: run each printed line only after the author's go.

    point_at.py X,Y [X,Y ...] [--height 0.020] [--from-home]

- The arm must hold the tool VERTICAL, as it does at the rack's home. The script refuses
  anything more than 2 deg off.
- The moves go lateral first at the current height, then straight down. Every leg is at most
  0.24 m, under tool_change.py line's 0.25 m limit.
- Back is up first, then lateral.
- TIP_M is the author's ruler from 2026-12-06: flange to the AG-95 face 103 mm, jaw tips about
  300 mm. Treat the tip height as good to a few mm, not better. The xy is what matters here.
- --from-home computes from tool_rack.yaml's home instead of /joint_states, so it works with
  no robot running. The printed lines are then only valid once the arm IS at that home.
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flange_path  # noqa: E402

TIP_M = 0.300                    # wrist3 (flange) to the closed jaw tips, author's ruler 2026-12-06
TABLE_Z_M = -0.013               # bench top in base_link (SDL_TABLE_Z_M)
SUPPORT_H_M = 0.037              # support top above the bench (SDL_BEAKER_RISER_M)
MAX_LEG_M = 0.24


def current_joints():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    rclpy.init()
    node = rclpy.create_node('point_at')
    got = {}
    node.create_subscription(JointState, '/joint_states',
                             lambda m: got.update(zip(m.name, m.position)), qos_profile_sensor_data)
    for _ in range(100):
        rclpy.spin_once(node, timeout_sec=0.05)
        if all(j in got for j in flange_path.JOINTS):
            break
    node.destroy_node()
    rclpy.shutdown()
    if not all(j in got for j in flange_path.JOINTS):
        sys.exit('no /joint_states with %s (is the bringup up?)' % flange_path.JOINTS)
    return [got[j] for j in flange_path.JOINTS]


def legs(delta):
    """Split a move into legs of at most MAX_LEG_M along the same line."""
    n = max(1, math.ceil(np.linalg.norm(delta) / MAX_LEG_M - 1e-9))
    return [np.asarray(delta) / n] * n


def fmt(v):
    return ','.join('%.4f' % c for c in v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('spots', nargs='+', metavar='X,Y')
    ap.add_argument('--height', type=float, default=0.020, help='jaw tips above the support top [m]')
    ap.add_argument('--from-home', action='store_true', help="from tool_rack.yaml's home, not /joint_states")
    a = ap.parse_args()
    if not 0.010 <= a.height <= 0.10:
        sys.exit('--height %.3f: keep the tips 10-100 mm above the support top' % a.height)

    if a.from_home:
        q = [float(v) for v in yaml.safe_load(open(os.path.join(HERE, 'tool_rack.yaml')))['home']]
        where = "tool_rack.yaml's home"
    else:
        q = current_joints()
        where = 'the arm now'
    model, data, fid = flange_path.model_from_urdf(flange_path.urdf_from_xacro('hardware:=mock'))
    _, M = flange_path.fk(model, data, fid, q)
    axis = M.rotation[:, 2]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -axis[2]))))
    if tilt > 2.0:
        sys.exit('the tool is %.1f deg off vertical at %s: go to the rack home first (tool_change.py home)' % (tilt, where))
    w0 = M.translation
    print('# from %s: wrist3 at (%.4f, %.4f, %.4f), tool %.1f deg off vertical' % (where, *w0, tilt))
    z_tip = TABLE_Z_M + SUPPORT_H_M + a.height
    for s in a.spots:
        x, y = (float(v) for v in s.split(','))
        target = np.array([x, y, z_tip + TIP_M])
        lateral = np.array([x - w0[0], y - w0[1], 0.0])
        down = np.array([0.0, 0.0, target[2] - w0[2]])
        if down[2] > 0:
            sys.exit('the target is above the current wrist3 height; nothing to point down at')
        print('\n# (%.3f, %.3f): jaw tips %.0f mm above the support top (z %.3f), wrist3 to (%.4f, %.4f, %.4f)'
              % (x, y, a.height * 1e3, z_tip, *target))
        print('# there: lateral %.0f mm at the current height, then down %.0f mm' % (
            np.linalg.norm(lateral) * 1e3, -down[2] * 1e3))
        for leg in legs(lateral) + legs(down):
            print('scripts/real_cell/tool_change.py line --by %s' % fmt(leg))
        print('# back: up, then lateral')
        for leg in legs(-down) + legs(-lateral):
            print('scripts/real_cell/tool_change.py line --by %s' % fmt(leg))


if __name__ == '__main__':
    main()
