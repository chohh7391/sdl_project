#!/usr/bin/env python3
"""Put the A4 tag board back where it was: the robot points at each corner, you tape it there.

    board_place.py show                    the targets, and whether the arm reaches each (no motion)
    board_place.py go 10|11|14|15|center   point the closed jaw tip HOVER above that target
    board_place.py up                      straight up to the safe height, from wherever the tip is
    options: --center X,Y  --yaw DEG  --paper  --hover M  --table-z M
             --via moveit|direct  --speed M/S  --dry-run  --offline [--config FILE]

The board is cho_camera_calibration's targets/tag36h11_board_70mm_a4.pdf (the
"ArUco sheet"): six tag36h11 tags, ids 10-15, 70 mm on an 87.5 mm pitch, two
columns by three rows, printed with a corner cross at each corner of the
block. Its frame (config/tag_board_70mm.yaml, solve_hand_eye.py): origin
midway between tags 12 and 13, x from 12 to 13, y from the 14/15 row to the
10/11 row, z out of the paper.

Where it goes: every hand-eye solve from 2026-09-22 to 2026-10-03 found it at
base (0.349, -0.005), z -0.011, yaw -0.1..-0.5 deg (2026-10-03 14:31: 0.34900,
-0.00458, -0.01125, -0.46 deg). config/real/handeye_poses.yaml in
cho_bringup_fr5 rings THAT spot, so the board goes back there (yaw 0): tags
10/12/14 (the printed left column) towards the robot, tags 10/11 (the printed
top row) towards +y.

A target is a point on the paper. By default the four printed corner crosses
(+-87.5 x +-131.25 mm from the board origin), which are exact against the tags;
--paper aims at the A4 sheet's own corners instead (+-105 x +-148.5 mm),
which assumes the printer centred the block on the sheet: check that the
crosses sit 17.5 mm from the short edges and 17.25 mm from the long ones
before trusting it. `center` is the board origin (between tags 12 and 13).

`go` moves the tip, the closed AG-95 jaw tip of the running description
(tool changer and camera mount included), to HOVER (default 5 mm) above the
bench top at the target, tool straight down, the jaw seam along a board edge:
first straight up to the safe height if it is lower, then to the point above
the target (MoveIt, or a joint line with --via direct), then straight down on
the trajectory controller (cosine profile, --speed peak). It stops there and
holds; move the sheet under the tip, then `go` the next corner. Two corners
fix the board; the other two check it. The jaws are never commanded: close
them first (the tip is the closed tip).

The tip comes from the description, which the 2026-12-02 touch-off made agree
with the bench to 0.1 mm. If the D435 wrist mount went on since, its 4 mm ring
must be in the description too (fr5_stage1.config.yaml,
tool_changer.camera_mount_deg), or the tip hovers 4 mm lower than it says.
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

import flange_path

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, 'fr5_stage1.config.yaml')

#: The printed board (cho_camera_calibration config/tag_board_70mm.yaml).
PITCH = 0.0875
COLUMNS, ROWS = 2, 3
#: The block's corner crosses and the A4 sheet's corners, in the board frame.
MARK_HALF = (COLUMNS * PITCH / 2.0, ROWS * PITCH / 2.0)      # 0.0875, 0.13125
PAPER_HALF = (0.105, 0.1485)
#: Each corner named for the tag next to it (ids row-major from the top-left).
CORNERS = {'10': (-1, +1), '11': (+1, +1), '14': (-1, -1), '15': (+1, -1)}
#: Where the board was, base_link (see the module docstring).
BOARD_CENTER = (0.349, -0.005)
TABLE_Z = -0.013
#: The AG-95's closed jaw tip past gripper_base_link (cho_description_fr5
#: fr5_macro.xacro: the jaw box reaches 200.8 mm).
TIP_Z = 0.2008
#: How high the tip travels between targets, above the bench top.
SAFE_Z = 0.10
#: A seed near this spot: handeye_poses.yaml's t0a0r0 (the flange above the board).
SEEDS = [
    [0.22742, -1.38787, -1.61357, -1.84447, 1.61832, 0.2289],
    [0.0, -1.2, -2.0, -1.5, 1.57, 0.0],
    [0.0, -1.0, -2.2, -1.5, 1.57, 0.0],
    [0.0, -1.5, -1.7, -1.5, 1.57, 0.0],
]


def targets(center, yaw_deg, paper):
    """{name: (x, y)} in base_link: the four corners and the centre."""
    half = PAPER_HALF if paper else MARK_HALF
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    out = {}
    for name, (sx, sy) in CORNERS.items():
        x, y = sx * half[0], sy * half[1]
        out[name] = (center[0] + c * x - s * y, center[1] + s * x + c * y)
    out['center'] = tuple(center)
    return out


class Tool:
    """The jaw tip on the arm model: wrist3_link <-> tip, and IK for a tip pose."""

    def __init__(self, urdf_xml):
        import pinocchio as pin
        self.pin = pin
        self.model, self.data, self.fid = flange_path.model_from_urdf(urdf_xml)
        if not self.model.existFrame('gripper_base_link'):
            raise RuntimeError('the description has no AG-95 (gripper_base_link): start it with the gripper')
        q = pin.neutral(self.model)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        gb = self.data.oMf[self.model.getFrameId('gripper_base_link')]
        w3 = self.data.oMf[self.fid]
        # wrist3_link -> tip, fixed.
        self.w3_tip = w3.actInv(gb) * pin.SE3(np.eye(3), np.array([0.0, 0.0, TIP_Z]))
        self.flange_to_tip = float(self.w3_tip.translation[2]) - 0.100

    def tip(self, joints):
        _, w3 = flange_path.fk(self.model, self.data, self.fid, joints)
        return w3 * self.w3_tip

    def wrist3_for(self, xyz, yaw):
        """wrist3_link pose putting the tip at xyz, pointing straight down, its x at `yaw` [rad]."""
        R = np.array([[math.cos(yaw), math.sin(yaw), 0.0],
                      [math.sin(yaw), -math.cos(yaw), 0.0],
                      [0.0, 0.0, -1.0]])                 # x at yaw, z down (a proper rotation)
        return self.pin.SE3(R, np.asarray(xyz, float)) * self.w3_tip.inverse()

    def ik(self, xyz, board_yaw, q_ref):
        """Joints for the tip at xyz, jaw seam along a board edge; the one nearest q_ref, or None."""
        best = None
        for k in range(4):
            target = self.wrist3_for(xyz, board_yaw + k * math.pi / 2.0)
            for seed in [q_ref] + SEEDS:
                q = flange_path.solve_ik(self.model, self.data, self.fid, seed, target)
                if q is None or abs(q[4]) < 0.15 or abs(q[5]) > 3.0:
                    continue
                cost = max(abs(a - b) for a, b in zip(q, q_ref))
                if best is None or cost < best[0]:
                    best = (cost, [float(v) for v in q])
        return best[1] if best else None


def plan_go(tool, q0, xy, args):
    """[(kind, joints or path, mm)] from q0 to hovering over xy; RuntimeError when unreachable."""
    steps, q = [], list(q0)
    safe = args.table_z + SAFE_Z
    here = tool.tip(q).translation
    if here[2] < safe - 0.002:
        up = flange_path.straight_line(tool.model, tool.data, tool.fid, q, [0.0, 0.0, safe - here[2]])
        steps.append(('line', up, 1000 * (safe - here[2]), 'up to the safe height'))
        q = up[-1]
    above = tool.ik((xy[0], xy[1], safe), math.radians(args.yaw), q)
    if above is None:
        raise RuntimeError('no IK for the tip above (%.3f, %.3f) pointing down' % xy)
    steps.append(('joint', above, None, 'above the target'))
    drop = safe - (args.table_z + args.hover)
    down = flange_path.straight_line(tool.model, tool.data, tool.fid, above, [0.0, 0.0, -drop])
    steps.append(('line', down, 1000 * drop, 'down to %.1f mm over the bench' % (1000 * args.hover)))
    return steps


def show(tool, args, q_ref):
    ok = True
    print('board centre (%.4f, %.4f), yaw %.2f deg, aiming at the %s; tip %.1f mm past the flange face'
          % (args.center[0], args.center[1], args.yaw, 'paper corners' if args.paper else 'corner crosses',
             1000 * tool.flange_to_tip))
    for name, xy in targets(args.center, args.yaw, args.paper).items():
        try:
            steps = plan_go(tool, q_ref, xy, args)
            q = steps[-1][1][-1]
            print('  %-6s (%.4f, %.4f): reachable, hover joints (deg) %s'
                  % (name, xy[0], xy[1], [round(math.degrees(v), 1) for v in q]))
        except RuntimeError as e:
            print('  %-6s (%.4f, %.4f): REFUSED -- %s' % (name, xy[0], xy[1], e))
            ok = False
    return ok


def offline_description(config):
    """The description the stage-1 bringup would expand, with the tool changer and mount it names."""
    fr5 = (yaml.safe_load(open(config)) or {}).get('fr5', {})
    tc = fr5.get('tool_changer') or {}
    args = ['hardware:=mock', 'gripper:=ag95']
    if tc.get('length'):
        args += ['tool_changer_length:=%r' % float(tc['length']), 'tool_changer_radius:=%r' % float(tc['radius'])]
        if tc.get('camera_mount_deg') is not None:
            args.append('tool_changer_camera_deg:=%r' % float(tc['camera_mount_deg']))
        if tc.get('gripper_yaw_deg'):
            args.append('tool_changer_gripper_yaw_deg:=%r' % float(tc['gripper_yaw_deg']))
    return flange_path.urdf_from_xacro(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['show', 'go', 'up'])
    ap.add_argument('target', nargs='?', help='go: 10, 11, 14, 15 (the corner by that tag) or center')
    ap.add_argument('--center', default='%r,%r' % BOARD_CENTER, help='board origin in base_link, X,Y [m]')
    ap.add_argument('--yaw', type=float, default=0.0, help='board x from base x [deg]')
    ap.add_argument('--paper', action='store_true', help='aim at the A4 sheet corners, not the printed crosses')
    ap.add_argument('--hover', type=float, default=0.005, help='tip above the bench top at the target [m]')
    ap.add_argument('--table-z', type=float, default=TABLE_Z, help='bench top in base_link [m]')
    ap.add_argument('--via', choices=['moveit', 'direct'], default='moveit')
    ap.add_argument('--speed', type=float, default=0.020, help='peak speed on the straight lines [m/s]')
    ap.add_argument('--dry-run', action='store_true', help='plan and print, move nothing')
    ap.add_argument('--offline', action='store_true', help='plan on the xacro description of --config, no robot')
    ap.add_argument('--config', default=DEFAULT_CONFIG, help='--offline: the bringup config to expand')
    a = ap.parse_args()
    a.center = [float(v) for v in a.center.split(',')]
    if len(a.center) != 2:
        ap.error('--center is X,Y in m')
    if not 0.002 <= a.hover <= 0.05:
        ap.error('--hover is 0.002-0.05 m')
    if not 0.001 <= a.speed <= 0.05:
        ap.error('--speed is 0.001-0.05 m/s')
    names = targets(a.center, a.yaw, a.paper)
    if a.command == 'go' and a.target not in names:
        ap.error('go takes one of %s' % ', '.join(names))

    if a.offline:
        tool = Tool(offline_description(a.config))
        q_ref = SEEDS[0]
        if a.command == 'show':
            return 0 if show(tool, a, q_ref) else 1
        try:
            for kind, q, mm, what in plan_go(tool, q_ref, names[a.target], a) if a.command == 'go' else []:
                print('  %s: %s' % (what, '%.0f mm straight' % mm if kind == 'line' else 'joint move'))
        except RuntimeError as e:
            print('REFUSED -- %s' % e)
            return 1
        return 0

    from tool_change import Cell
    cell = Cell(a.via)
    try:
        tool = Tool(cell.description())
        q0 = cell.current()
        here = tool.tip(q0).translation
        print('tip now at (%.4f, %.4f, %.4f); %.1f mm past the flange face in this description'
              % (*here, 1000 * tool.flange_to_tip))
        if a.command == 'show':
            return 0 if show(tool, a, q0) else 1
        if a.command == 'up':
            safe = a.table_z + SAFE_Z
            if here[2] >= safe - 0.002:
                print('already at or above the safe height')
                return 0
            steps = [('line', flange_path.straight_line(tool.model, tool.data, tool.fid, q0,
                                                        [0.0, 0.0, safe - here[2]]),
                      1000 * (safe - here[2]), 'up to the safe height')]
        else:
            steps = plan_go(tool, q0, names[a.target], a)
        for kind, q, mm, what in steps:
            print('  %s: %s' % (what, '%.0f mm straight' % mm if kind == 'line' else 'joint move'))
        if a.dry_run:
            return 0
        cell.trajectory_controller()
        for kind, q, mm, what in steps:
            if kind == 'joint':
                cell.go_to(q)
            else:
                cell.follow(q, flange_path.cosine_times(mm / 1000.0, len(q), a.speed))
        tip = tool.tip(cell.current()).translation
        target = names.get(a.target)
        print('tip at (%.4f, %.4f, %.4f)%s' % (
            *tip, '; target (%.4f, %.4f), %.1f mm over the bench' % (*target, 1000 * (tip[2] - a.table_z))
            if target else ''))
        return 0
    except RuntimeError as e:
        print('REFUSED -- %s' % e)
        return 1
    finally:
        cell.close()


if __name__ == '__main__':
    sys.exit(main())
