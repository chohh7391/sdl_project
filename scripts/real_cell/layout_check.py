#!/usr/bin/env python3
"""Live check of a round-two layout before planning: is every beaker where its case needs it?

Once a second it reads /perception/object_pose/beaker{1,2,3} (the pose node's fused output:
the side cameras while the arm is away, the wrist camera while it looks). For each beaker it
prints which support it stands on (D's box, a support, the pan), how far it is from that
support's edges, and the blocking rule's case (blocking_rule.py) for the roles given.

    layout_check.py --expect beaker1=box --expect beaker3=box --expect beaker2=pan        # case B
    layout_check.py --support c=0.51,-0.22 --expect beaker2=c --expect beaker3=b \\
                    --support b=0.58,0.00 --expect beaker1=box                              # case C
    layout_check.py --no-third --support b=0.515,-0.23 --expect beaker1=box --expect beaker2=b
                    # two beakers (2026-12-08): A on its box, B on its support at the drawn spot
    options: --box CX,CY  --pan X,Y  --margin MM  --D beaker1 --E beaker2 --O beaker3

A support is a declared 80 x 80 box (hardware/riser). Supports are NOT perceived, so `on`
means "the beaker's footprint (r 27 mm) lies inside where the support is declared". This
is the same test plan_remote.sh --risers applies, and it refuses a beaker that straddles
D's box edge. MARGIN (default 5 mm) is how much room beyond that test is asked for.
Perception differs by up to ~14 mm between the side cameras and the wrist camera
(2026-12-07, beakers on the box), so a beaker inside by less than the margin is flagged.

Nothing moves; the laptop shows no images. Ctrl-C to stop.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blocking_rule  # noqa: E402

R = 0.027                         # beaker radius (54 mm glass, the stand-in the same)
BOX = (0.334, -0.300, 0.160, 0.080)   # SDL_RISER_XY and SDL_BEAKER_RISER_XY_M / _Y_M
SUPPORT = 0.080                   # hardware/riser side, plan_remote.sh RISER_SIDE_M
PAN_HALF = 0.065                  # 130 mm pan, as plan_remote.sh


def xy(s):
    return tuple(float(v) for v in s.split(','))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--box', type=xy, default=BOX[:2], help="D's box centre X,Y (SDL_RISER_XY)")
    ap.add_argument('--pan', type=xy, default=(0.37, 0.31))
    ap.add_argument('--support', action='append', default=[], metavar='NAME=X,Y',
                    help='a declared 80 x 80 support; repeat')
    ap.add_argument('--expect', action='append', default=[], metavar='BEAKER=WHERE',
                    help='box, pan or a support NAME; repeat')
    ap.add_argument('--margin', type=float, default=5.0, help='room asked beyond the on-test [mm]')
    ap.add_argument('--D', default='beaker1')
    ap.add_argument('--E', default='beaker2')
    ap.add_argument('--O', default='beaker3')
    ap.add_argument('--no-third', action='store_true',
                    help='two beakers only (A = --D, B = --E): no O; the rule says C or C0')
    a = ap.parse_args()
    if a.no_third:
        a.O = None

    supports = {'box': (a.box[0], a.box[1], BOX[2] / 2, BOX[3] / 2),
                'pan': (a.pan[0], a.pan[1], PAN_HALF, PAN_HALF)}
    for s in a.support:
        name, p = s.split('=', 1)
        x, y = xy(p)
        supports[name] = (x, y, SUPPORT / 2, SUPPORT / 2)
    expect = dict(e.split('=', 1) for e in a.expect)
    for b, w in expect.items():
        if w not in supports:
            ap.error('--expect %s=%s: no such support (have %s)' % (b, w, sorted(supports)))

    import numpy as np
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init()
    node = rclpy.create_node('layout_check')
    names = sorted({a.D, a.E} | ({a.O} if a.O else set()))
    got = {k: [] for k in names}
    for k in names:
        node.create_subscription(PoseStamped, '/perception/object_pose/' + k,
                                 lambda m, k=k: got[k].append((time.time(), m.pose.position.x, m.pose.position.y)),
                                 qos_profile_sensor_data)
    try:
        while rclpy.ok():
            end = time.time() + 1.0
            while time.time() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
            now, lines, at = time.time(), [], {}
            for k in names:
                recent = [(x, y) for t, x, y in got[k] if now - t <= 1.0]
                got[k] = [s for s in got[k] if now - s[0] <= 2.0]
                role = {a.D: 'D', a.E: 'E', a.O: 'O'}[k]
                if not recent:
                    lines.append('%s %s: no pose' % (role, k))
                    continue
                x, y = np.median(np.array(recent), axis=0)
                at[role] = (x, y)
                # the support it is on, and its room to the nearest edge [mm] (< 0: off)
                best = None
                for sname, (cx, cy, hx, hy) in supports.items():
                    room = min(hx - R - abs(x - cx), hy - R - abs(y - cy)) * 1e3
                    if best is None or room > best[1]:
                        best = (sname, room, (x - cx) * 1e3, (y - cy) * 1e3)
                sname, room, dx, dy = best
                want = expect.get(k)
                if room < 0:
                    state = 'OFF every support (nearest %s, %.0f mm over its edge)' % (sname, -room)
                else:
                    state = 'on %s, dx %+.0f dy %+.0f mm, %.0f mm to spare%s' % (
                        sname, dx, dy, room, '  <-- under the %.0f mm margin' % a.margin if room < a.margin else '')
                if want and (room < 0 or sname != want):
                    state += '  <-- EXPECTED on %s' % want
                lines.append('%s %s: (%.3f, %.3f) %s' % (role, k, x, y, state))
            if all(r in at for r in ('DE' if a.O is None else 'DOE')):
                e_on = expect.get(a.E) == 'pan' or (
                    abs(at['E'][0] - a.pan[0]) <= PAN_HALF - R and abs(at['E'][1] - a.pan[1]) <= PAN_HALF - R)
                case, moves, near = blocking_rule.decide(at['D'], at.get('O'), at['E'], e_on)
                lines.append('blocking rule: case %s (%s)%s' % (case, ', '.join(moves) or 'no move',
                                                                 ('; ' + '; '.join(near)) if near else ''))
            print('\n'.join(lines) + '\n' + '-' * 72, flush=True)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
