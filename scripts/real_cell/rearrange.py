#!/usr/bin/env python3
"""Move a beaker to a spot by a scripted top grasp: no TAMP, every pose checked against the cell.

    rearrange.py --vessels W.txt --vessel beaker3 --to 0.45,0.05 --surface-z 0.034 \
                 --support 0.515,-0.23,0.037 --support 0.45,0.05,0.047 [--plate DEG] --offline
    (the same without --offline, and --dry-run to stop before anything moves)

The author (2026-12-09): "rearrange는 간단한 pick and place니깐 뾰족한 부분으로 파지하지 않도록 해서
pick and place하는 건 그냥 제어로 하자. 굳이 TAMP를 쓸 필요가 있나 싶어. 그렇게 해야 planning이 잘
되는 위치로 옮길 수 있을 것 같아."

The vessels come from a survey file (wrist_survey.sh / plan_remote --wrist-lines): lines
`NAME X Y Z BEARING`, the bottom centre in base_link and the tag plate's bearing [deg]. The
beaker's spout is plate + 90 (SDL_SPOUT_FROM_PLATE_DEG). The AG-95's jaws close along wrist3 y
(ag95-jaw-line memory, 12-07), so the hand is turned to put the jaw line on the plate's bearing:
one jaw on the plate's side, one opposite, the spout 90 deg from both.

  1. home -> over the beaker at --lift-z (a joint move, checked)
  2. straight down to the grasp, close, straight up            (the beaker held upright)
  3. straight across at --lift-z to over --to                   (attitude held)
  4. turn about the tool axis by --plate - the plate's bearing  (only with --plate)
  5. straight down to --release-gap over --surface-z, open, straight up
  6. home (a joint move, checked)

Heights come from the 12-09 morning's rearrange that the robot ran (run 20261209-121143
seed 3, C from spot B5 to (0.6, 0.0)): wrist3 was 0.423 over the beaker's bottom at the close.

Every sample of every leg is checked (preview_plan's signed distances) for the AG-95 (its
measured stack and body boxes, the jaws open or on the beaker), the wrist camera mount, and the
held beaker with its tag plate, against: the bench, the other beakers and their plates, D's
box, the balance, the supports given, the tool racks (SDL_RACK_BOXES), the side cameras and
their stands. Under --clearance is refused before anything moves. --csv writes the joint path
in the plan CSV's columns (t_s, j1..j6, operation).
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

import flange_path
import preview_plan as pv

HOME = [-0.0836, -1.1262, -1.8654, -1.7209, 1.5708, 0.0849]   # registry home 1 (the plans' start)
# wrist3 over the beaker's bottom at the close: 0.423 (run 20261209-121143, tips 23 mm up the 70 mm beaker);
# 0.433 since 2026-12-10 07:5x, the author: "rearrange 할 때, 잡는 부분을 좀 더 위에서 잡게 올려" (tips 33 mm up)
# back to 0.423 at 08:1x the same day, the author: "rearrange 할 때, 너무 높게 잡아버렸잖아. 그냥 이전으로 돌려"
# (run_19 closed at wrist3 0.493); --release-gap stays 9 mm, so C is still set down 5 mm higher than before.
GRASP_ABOVE_BOTTOM_M = 0.423
SPOUT_FROM_PLATE_DEG = float(os.environ.get('SDL_SPOUT_FROM_PLATE_DEG', '') or 90.0)
BEAKER_R, BEAKER_H = pv.BEAKER_R, pv.BEAKER_H
PLATE_DIMS, PLATE_OUT_M = (0.088, 0.088, 0.002), 0.110
FACE = pv.FLANGE_FACE_Z
#: The AG-95 in wrist3_link (z from wrist3's origin): the stack and body boxes the author
#: measured (cutamp flange.py defaults, 12-08), the jaws as two 16 mm slabs out to the tips.
STACK = ((-0.08, 0.03), (-0.06, 0.09), (FACE, FACE + 0.15))
BODY = ((-0.03, 0.03), (-0.05, 0.05), (FACE + 0.15, FACE + 0.236))
TIP_Z = FACE + 0.300
FINGER_T, FINGER_W = 0.016, 0.024
JAW_OPEN, JAW_ON_BEAKER = pv.FINGER_OPEN, pv.FINGER_ON_BEAKER
GRID = 0.008
DEFAULT_RACKS = ('rack_ag95:0.6985,0.3141,0.1285,0.181,0.106,0.283;'
                 'rack_stir:0.6725,-0.3391,0.0985,0.127,0.090,0.223')
BENCH_Z = -0.013
SCALE = ((0.385, 0.31), (0.25, 0.20, 0.092))
D_BOX = ((0.334, -0.300), (0.160, 0.080, 0.037))


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def box_grid(xr, yr, zr, step=GRID):
    axes = [np.linspace(lo, hi, max(2, int(math.ceil((hi - lo) / step)) + 1)) for lo, hi in (xr, yr, zr)]
    g = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    # the surface only: nothing inside meets an obstacle first
    on = np.zeros(len(g), bool)
    for i, (lo, hi) in enumerate((xr, yr, zr)):
        on |= np.isclose(g[:, i], lo) | np.isclose(g[:, i], hi)
    return g[on]


def hand_points(jaw):
    """Points of the AG-95 and the camera mount in wrist3_link, jaws `jaw` from the axis."""
    pts = [box_grid(*STACK), box_grid(*BODY)]
    for s in (-1.0, 1.0):
        y0, y1 = sorted((s * jaw, s * (jaw + FINGER_T)))
        pts.append(box_grid((-FINGER_W / 2, FINGER_W / 2), (y0, y1), (FACE + 0.236, TIP_Z)))
    mount, _ = pv.mount_points(pv.camera_azimuth_deg())
    pts.append(mount)
    return np.concatenate(pts)


def held_points(plate_rel_deg, grasp_depth):
    """The held beaker and its tag plate in wrist3_link: its axis on the tool axis, bottom at
    grasp_depth along +z, the plate plate_rel_deg from wrist3 +x about the axis."""
    ang = np.radians(np.arange(0, 360, 15))
    zs = np.linspace(0.0, BEAKER_H, 8)
    ring = np.array([[BEAKER_R * math.cos(a), BEAKER_R * math.sin(a), 0.0] for a in ang])
    wall = np.concatenate([ring + [0, 0, z] for z in zs])
    bottom = np.array([[r * math.cos(a), r * math.sin(a), 0.0] for r in (0.0, BEAKER_R / 2) for a in ang])
    p = box_grid((PLATE_OUT_M - PLATE_DIMS[0] / 2, PLATE_OUT_M + PLATE_DIMS[0] / 2),
                 (-PLATE_DIMS[1] / 2, PLATE_DIMS[1] / 2), (-PLATE_DIMS[2], 0.0))
    c, s = math.cos(math.radians(plate_rel_deg)), math.sin(math.radians(plate_rel_deg))
    p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    # beaker frame (z up, bottom at 0) -> wrist3 (z down the tool): flip z and y
    local = np.concatenate([wall, bottom, p])
    return np.stack([local[:, 0], -local[:, 1], grasp_depth - local[:, 2]], 1)


def read_vessels(path):
    out = {}
    for line in open(path):
        f = line.split('#', 1)[0].split()
        if len(f) == 5:
            out[f[0]] = tuple(float(v) for v in f[1:])
    return out


def obstacles(vessels, moving, supports, racks):
    """(label, sdf, kind) for the cell; kind 'support:<i>' for the supports, else ''."""
    obs = [('bench top', lambda p: pv.sdf_box(p, np.array([0.267, 0.0, BENCH_Z - 0.025]), (0.78, 0.84, 0.05)), '')]
    for name, (x, y, z, plate) in vessels.items():
        if name == moving:
            continue
        xy = np.array([x, y])
        obs.append((name, lambda p, xy=xy, z=z: pv.sdf_cyl(p, xy, BEAKER_R, z, z + BEAKER_H), ''))
        c = np.array([x + PLATE_OUT_M * math.cos(math.radians(plate)),
                      y + PLATE_OUT_M * math.sin(math.radians(plate)), z - PLATE_DIMS[2] / 2])
        obs.append(('%s tag plate' % name, lambda p, c=c, yaw=plate: pv.sdf_box(p, c, PLATE_DIMS, yaw), ''))
    for label, ((x, y), d) in (('balance', SCALE), ("D's box", D_BOX)):
        c = np.array([x, y, BENCH_Z + d[2] / 2])
        obs.append((label, lambda p, c=c, d=d: pv.sdf_box(p, c, d), ''))
    for i, (x, y, h) in enumerate(supports):
        c = np.array([x, y, BENCH_Z + h / 2])
        obs.append(('support (%.3f,%.3f) %.0f mm' % (x, y, 1000 * h),
                    lambda p, c=c, h=h: pv.sdf_box(p, c, (0.08, 0.08, h)), 'support:%d' % i))
    for item in racks.split(';'):
        if ':' in item:
            name, vals = item.split(':')
            x, y, z, dx, dy, dz = (float(v) for v in vals.split(','))
            obs.append((name, lambda p, c=np.array([x, y, z]), d=np.array([dx, dy, dz]): pv.sdf_box(p, c, d), ''))
    for name, c in pv.side_cameras().items():
        obs.append(('%s camera' % name, lambda p, c=c: np.linalg.norm(p - c, axis=-1) - 0.06, ''))
        obs.append(('%s stand' % name, lambda p, c=c: pv.sdf_cyl(p, c[:2], 0.025, BENCH_Z, c[2] - 0.06), ''))
    return obs


def top_pose(x, y, z, jaw_bearing):
    """wrist3 at (x, y, z), tool straight down, jaws (wrist3 y) along jaw_bearing."""
    import pinocchio as pin
    b = math.radians(jaw_bearing)
    yax = np.array([math.cos(b), math.sin(b), 0.0])
    zax = np.array([0.0, 0.0, -1.0])
    R = np.stack([np.cross(yax, zax), yax, zax], 1)
    return pin.SE3(R, np.array([x, y, z]))


def joint_line(q0, q1, step=0.01):
    n = max(2, int(math.ceil(max(abs(a - b) for a, b in zip(q0, q1)) / step)) + 1)
    return [list(np.array(q0) + (np.array(q1) - np.array(q0)) * k / (n - 1)) for k in range(n)]


def plan(a, model, data, fid, vessels):
    x0, y0, z0, plate0 = vessels[a.vessel]
    tx, ty = a.to
    turn = wrap(a.plate - plate0) if a.plate is not None else 0.0
    grasp_z = z0 + GRASP_ABOVE_BOTTOM_M
    place_z = a.surface_z + a.release_gap + GRASP_ABOVE_BOTTOM_M
    best, why = None, []
    for flip in (0.0, 180.0):
        jaw = plate0 + flip
        sols = [flange_path.solve_ik(model, data, fid, list(HOME[:5]) + [float(j6)], top_pose(x0, y0, a.lift_z, jaw))
                for j6 in np.radians(np.arange(-180, 181, 30))]
        sols = [q for q in sols if q is not None]
        q_up = min(sols, key=lambda q: sum(abs(p - h) for p, h in zip(q, HOME))) if sols else None
        if q_up is None:
            why.append('jaws %+.0f: no IK over the beaker' % wrap(jaw))
            continue
        try:
            down = flange_path.straight_line(model, data, fid, q_up, (0, 0, grasp_z - a.lift_z))
            up = down[::-1]
            across = flange_path.straight_line(model, data, fid, q_up, (tx - x0, ty - y0, 0.0))
            q_over = list(across[-1])
            lo, hi = model.lowerPositionLimit, model.upperPositionLimit
            j6i = model.joints[model.getJointId('j6')].idx_q
            q_turned = None
            for sign in (-1.0, 1.0):
                q = q_over[:5] + [q_over[5] + sign * math.radians(turn)]
                _, T = flange_path.fk(model, data, fid, q)
                got = math.degrees(math.atan2(T.rotation[1, 1], T.rotation[0, 1]))
                if abs(wrap(got - (jaw + turn))) < 1.0:
                    q_turned = q
                    break
            if q_turned is None:
                raise RuntimeError('no j6 turn gives the jaws %+.0f' % wrap(jaw + turn))
            if not lo[j6i] <= q_turned[5] <= hi[j6i]:
                raise RuntimeError('the turn takes j6 to %.2f rad, past its limits' % q_turned[5])
            spin = joint_line(q_over, q_turned)
            lower = flange_path.straight_line(model, data, fid, q_turned, (0, 0, place_z - a.lift_z))
        except RuntimeError as e:
            why.append('jaws %+.0f: %s' % (wrap(jaw), e))
            continue
        legs = [
            ('to_over', joint_line(HOME, q_up), 'open', None),
            ('down', down, 'open', None),
            ('close', [down[-1]], 'close', None),
            ('lift', up, 'held', None),
            ('across', across, 'held', None),
            ('turn', spin, 'held', None),
            ('lower', lower, 'held', None),
            ('open', [lower[-1]], 'open_release', None),
            ('rise', lower[::-1], 'open', None),
            ('home', joint_line(lower[0], HOME), 'open', None),
        ]
        cost = sum(abs(p - q) for p, q in zip(q_up, HOME)) + abs(math.radians(turn))
        if best is None or cost < best[0]:
            best = (cost, jaw, legs)
    if best is None:
        raise RuntimeError('no way to grasp %s: %s' % (a.vessel, '; '.join(why)))
    return best[1], turn, grasp_z, place_z, best[2]


def check(a, model, data, fid, vessels, jaw, turn, legs):
    """Least clearance per leg; raises when any is under a.clearance."""
    x0, y0, z0, plate0 = vessels[a.vessel]
    obs = obstacles(vessels, a.vessel, a.support, a.racks)
    open_pts, held_hand = hand_points(JAW_OPEN), hand_points(JAW_ON_BEAKER)
    # the plate from wrist3 +x, about the tool axis, at the grasp (wrist3 x is at jaw + 90 in the world;
    # wrist3 y is flipped by the beaker->wrist3 map, so the angle is measured toward -y)
    plate_rel = wrap(plate0 - (jaw + 90.0))
    beaker = held_points(plate_rel, GRASP_ABOVE_BOTTOM_M)
    def stands(x, y, z, plate, where):
        c = np.array([x + PLATE_OUT_M * math.cos(math.radians(plate)), y + PLATE_OUT_M * math.sin(math.radians(plate)),
                      z - PLATE_DIMS[2] / 2])
        return [('%s %s' % (a.vessel, where), lambda p: pv.sdf_cyl(p, np.array([x, y]), BEAKER_R, z, z + BEAKER_H)),
                ('its tag plate %s' % where, lambda p: pv.sdf_box(p, c, PLATE_DIMS, plate))]
    before = stands(x0, y0, z0, plate0, 'where it was')
    after = stands(a.to[0], a.to[1], a.surface_z, wrap(plate0 + turn), 'set down')
    report, worst, released = [], [], False
    for name, path, state, _ in legs:
        released = released or name == 'open'
        standing = after if released else before
        least = (float('inf'), '', '')
        for q in path:
            _, T = flange_path.fk(model, data, fid, q)
            R, t = np.asarray(T.rotation), np.asarray(T.translation)
            hand = (held_hand if state in ('held', 'close', 'open_release') else open_pts) @ R.T + t
            parts = [('AG-95/mount', hand, list(obs) + ([] if state in ('held', 'close', 'open_release')
                                                        else [(n, f, '') for n, f in standing]))]
            if state in ('held', 'close'):
                parts.append(('held beaker', beaker @ R.T + t, obs))
            for what, pts, against in parts:
                for label, f, kind in against:
                    d = float(np.min(f(pts)))
                    # straight up off its support and straight down onto the other: the held beaker
                    # leaves / meets the surface under it by construction
                    if what == 'held beaker' and name in ('close', 'lift', 'lower') and \
                            (kind.startswith('support') or label == 'bench top'):
                        continue
                    if d < least[0]:
                        least = (d, what, label)
        report.append('  %-8s %4d poses: least %+5.0f mm (%s to %s)' % (name, len(path), 1000 * least[0], least[1], least[2]))
        if least[0] < a.clearance:
            worst.append('%s: %s %.0f mm from %s' % (name, least[1], 1000 * least[0], least[2]))
    return report, worst


JOINT_SPEED = [0.3]   # rad/s on the joint that moves most; --speed-scale multiplies it


def times_for(model, data, fid, path, speed, joint_speed=None):
    """Cosine-profile stamps: peak `speed` [m/s] along the wrist's path, `joint_speed` [rad/s]
    on the joint that moves most, whichever is slower."""
    joint_speed = JOINT_SPEED[0] if joint_speed is None else joint_speed
    n = len(path)
    if n < 2:
        return [0.0]
    pos = [np.asarray(flange_path.fk(model, data, fid, q)[1].translation) for q in path]
    length = float(sum(np.linalg.norm(b - c) for b, c in zip(pos[1:], pos[:-1])))
    span = float(np.max(np.sum(np.abs(np.diff(np.asarray(path), axis=0)), axis=0)))
    total = max(math.pi * length / (2.0 * speed), math.pi * span / (2.0 * joint_speed), 0.5)
    return [total * math.acos(1.0 - 2.0 * k / (n - 1)) / math.pi for k in range(n)]


class Gripper:
    def __init__(self, node):
        from rclpy.action import ActionClient
        from cho_interfaces.action import Gripper as G
        self.G = G
        self.client = ActionClient(node, G, '/gripper_controller/gripper')

    def set(self, grasp, settle=1.0):
        from tool_change import Cell
        if not self.client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('no /gripper_controller/gripper')
        goal = self.G.Goal()
        goal.grasp = bool(grasp)
        h = Cell.wait(self.client.send_goal_async(goal), 10.0)
        if h is None or not h.accepted:
            raise RuntimeError('the gripper goal was refused')
        res = Cell.wait(h.get_result_async(), 20.0)
        if res is None:
            raise RuntimeError('no gripper result')
        time.sleep(settle)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vessels', required=True, help='survey file: NAME X Y Z BEARING lines')
    ap.add_argument('--vessel', default='beaker3')
    ap.add_argument('--to', required=True, type=lambda s: tuple(float(v) for v in s.split(',')), help='X,Y')
    ap.add_argument('--surface-z', type=float, required=True, help='the top of what it is set on, base_link z [m]')
    ap.add_argument('--plate', type=float, default=None, help="the plate's bearing there [deg]; default: unturned")
    ap.add_argument('--support', action='append', default=[], type=lambda s: tuple(float(v) for v in s.split(',')),
                    help='X,Y,H of an 80 mm support on the bench (H its height) [m]; repeat')
    ap.add_argument('--lift-z', type=float, default=0.60, help='wrist3 z on the way across [m]')
    # 9 mm since 2026-12-10 08:0x (was 4), at the author's call: C came down as low as before onto the stir
    # spot after the grasp went 10 mm up the beaker (the wrist release rose with it), "내리는 높이 ... 같이 적용".
    ap.add_argument('--bottom-z', type=float, default=None,
                    help='fixed base_link z of the moved vessel\'s bottom, in place of the survey\'s (its z drifts\n'
                         '                    by ~2 cm over a session; the author 2026-12-10 08:2x: "고정 높이로 잡게 바꿔")')
    ap.add_argument('--release-gap', type=float, default=0.009, help='bottom over the surface at the release [m]')
    ap.add_argument('--clearance', type=float, default=0.015, help='least clearance allowed [m]')
    ap.add_argument('--speed', type=float, default=0.04, help='peak speed of the straight legs [m/s]')
    ap.add_argument('--speed-scale', type=float, default=1.0,
                    help='multiplies --speed and the 0.3 rad/s joint ceiling (2 = twice as fast; the author, 2026-12-10)')
    ap.add_argument('--racks', default=os.environ.get('SDL_RACK_BOXES') or DEFAULT_RACKS)
    ap.add_argument('--csv', help='write the joint path here (plan CSV columns)')
    ap.add_argument('--offline', action='store_true', help='plan on the xacro description; move nothing')
    ap.add_argument('--dry-run', action='store_true', help='plan on the running robot; move nothing')
    a = ap.parse_args()
    a.speed *= a.speed_scale
    JOINT_SPEED[0] *= a.speed_scale
    vessels = read_vessels(a.vessels)
    if a.bottom_z is not None and a.vessel in vessels:
        x, y, z, plate = vessels[a.vessel]
        print('%s bottom z %.4f fixed (--bottom-z), not the survey\'s %.4f' % (a.vessel, a.bottom_z, z))
        vessels[a.vessel] = (x, y, a.bottom_z, plate)
    if a.vessel not in vessels:
        ap.error('%s is not in %s' % (a.vessel, a.vessels))

    cell = None
    if a.offline:
        model, data, fid = flange_path.model_from_urdf(flange_path.urdf_from_xacro('hardware:=mock'))
    else:
        from tool_change import Cell
        cell = Cell('direct')
        model, data, fid = flange_path.model_from_urdf(cell.description())
    try:
        x0, y0, z0, plate0 = vessels[a.vessel]
        jaw, turn, grasp_z, place_z, legs = plan(a, model, data, fid, vessels)
        print('%s at (%.4f, %.4f) z %.4f, plate %+.1f (spout %+.1f) -> (%.4f, %.4f) on z %.4f, plate %+.1f'
              % (a.vessel, x0, y0, z0, plate0, wrap(plate0 + SPOUT_FROM_PLATE_DEG), a.to[0], a.to[1], a.surface_z,
                 wrap(plate0 + turn)))
        print('jaws along %+.0f / %+.0f deg (the spout %.0f deg from each); wrist3 z: over %.3f, grasp %.3f, '
              'release %.3f; turn %+.1f deg' % (wrap(jaw), wrap(jaw + 180), 90.0, a.lift_z, grasp_z, place_z, turn))
        report, worst = check(a, model, data, fid, vessels, jaw, turn, legs)
        print('\n'.join(report))
        if a.csv:
            t, rows = 0.0, []
            for name, path, state, _ in legs:
                ts = times_for(model, data, fid, path, a.speed)
                for k, q in enumerate(path):
                    rows.append([round(t + ts[k], 4)] + [round(v, 5) for v in q] + [name])
                t += ts[-1] + (1.0 if state in ('close', 'open_release') else 0.0)
            with open(a.csv, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t_s'] + flange_path.JOINTS + ['operation'])
                w.writerows(rows)
            print('path: %s (%.1f s)' % (a.csv, t))
        if worst:
            print('REFUSED: under %.0f mm clearance: %s' % (1000 * a.clearance, '; '.join(worst)))
            return 1
        print('OK: every pose keeps %.0f mm clear' % (1000 * a.clearance))
        if a.offline or a.dry_run:
            return 0
        q = cell.current()
        if max(abs(p - h) for p, h in zip(q, HOME)) > 0.05:
            raise RuntimeError('the arm is not at home (%s): start from home' % np.round(q, 3).tolist())
        gripper = Gripper(cell.node)
        cell.trajectory_controller()
        for name, path, state, _ in legs:
            if name == 'close':
                gripper.set(True)
            elif name == 'open':
                gripper.set(False)
            else:
                cell.follow(path, times_for(model, data, fid, path, a.speed))
            print('  %s done' % name, flush=True)
        return 0
    except RuntimeError as e:
        print('rearrange: %s' % e, file=sys.stderr)
        return 1
    finally:
        if cell is not None:
            cell.close()


if __name__ == '__main__':
    sys.exit(main())
