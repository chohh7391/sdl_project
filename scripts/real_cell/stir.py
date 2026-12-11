#!/usr/bin/env python3
"""Stir a vessel with the rod tool on the flange: in, circles, out, all in straight lines.

    stir.py --vessel beaker3 --rod-length L [--turns 5 --radius 0.008 --depth 0.015]
    stir.py --vessel beaker2 --rod-length L --tip-z 0.0837   # a fixed height, xy perceived
    stir.py --at X,Y,Z --rod-length L --offline      # plan only, on the xacro description

The vessel is where perception says (/perception/object_pose/<vessel>, its bottom
centre in base_link) unless --at gives that point. The rod hangs straight down
(flange z along -world z, its heading kept from --seed), its tip --rod-length
from wrist3_link along the flange's z.

--tip-z fixes the height the tip circles at (base_link z of the modelled tip,
wrist3 + --rod-length) and keeps only the perceived xy: the perceived z of a
vessel on the pan wanders by ~1 cm, and the author sets the height by eye. The
way in starts --height + --clearance - --depth above it, as if the bottom were
at tip-z - depth. A perceived bottom more than --max-z-gap from that is refused:
the fixed height belongs to the vessel where it was set (on the scale pan), not
to one moved onto a riser.

  1. MoveIt (or --via direct) to the tip --clearance above the rim, over the centre
  2. straight down to --depth above the bottom
  3. out to --radius and --turns circles, back to the centre (2 mm IK steps)
  4. straight up to where it came in

Before anything moves the circle is checked against the vessel: radius + rod
radius must stay --margin inside --inner-radius, so the rod never reaches the
wall. When /scale/reading is up, the pan is read before and after: a change of
more than --scale-tolerance is logged as a knock or a spill. The reading furthest
from the one before, while the rod is in the vessel, is logged too: past
--scale-tolerance the rod pressed on the bottom (12-07: at tip z 0.0837).

Log: ~/real_cell_runs/stir/log.csv.
"""
import argparse
import math
import sys
import time

import numpy as np

import flange_path
from tool_change import Cell, Log

LOG = '~/real_cell_runs/stir/log.csv'
# Registry home 1 (cho_robot_config fr5.yaml poses.home['1']): tool z down.
HOME1 = [-0.0836, -1.1209, -2.0723, -1.7125, 1.6049, 0.0798]


def plan(model, data, fid, a, bottom):
    """(above joints, down path, circle path, up path, lengths, tip points) for a vessel bottom centre."""
    import pinocchio as pin
    _, seed = flange_path.fk(model, data, fid, a.seed)
    # Straight down, heading kept: x is the seed's x laid flat.
    x = np.array(seed.rotation[:, 0], float)
    x[2] = 0.0
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    rotation = np.column_stack([x, np.cross(z, x), z])
    to_wrist = -rotation @ np.array([0.0, 0.0, a.rod_length])
    bottom = np.asarray(bottom, float)
    tip_above = bottom + [0.0, 0.0, a.height + a.clearance]
    tip_in = bottom + [0.0, 0.0, a.depth]
    above = flange_path.solve_ik(model, data, fid, a.seed, pin.SE3(rotation, tip_above + to_wrist))
    if above is None:
        raise RuntimeError('no IK solution with the rod tip above the vessel at %s' % np.round(tip_above, 3))
    down = flange_path.straight_line(model, data, fid, above, tip_in - tip_above)
    ring = []
    steps = max(8, int(math.ceil(2 * math.pi * a.radius / 0.002)))
    for k in range(a.turns * steps + 1):
        angle = 2 * math.pi * k / steps
        ring.append(tip_in + a.radius * np.array([math.cos(angle), math.sin(angle), 0.0]) + to_wrist)
    ring.append(tip_in + to_wrist)
    circle, circle_length = flange_path.through(model, data, fid, down[-1], ring)
    up = list(reversed(down))
    return above, down, circle, up, (a.height + a.clearance - a.depth, circle_length), (tip_above, tip_in)


def vessel_bottom(cell, name, timeout=10.0, window=2.0):
    """The per-axis median of the poses heard over *window* s once the first arrives (within *timeout*).

    One pose is not enough: on 12-07 beaker2 on the pan switched between two
    readings 5-7 mm apart as the cameras traded it, about one in ten."""
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import qos_profile_sensor_data
    got = []
    cell.node.create_subscription(PoseStamped, '/perception/object_pose/' + name,
                                  lambda m: got.append((time.time(), m)), qos_profile_sensor_data)
    end = time.time() + timeout
    while not got and time.time() < end:
        time.sleep(0.05)
    if not got:
        raise RuntimeError('no pose on /perception/object_pose/%s: is the tag seen?' % name)
    time.sleep(window)
    poses = list(got)
    frames = {m.header.frame_id for _, m in poses}
    if not frames <= {'base_link', ''}:
        raise RuntimeError('the pose is in %s, not base_link' % sorted(frames))
    xyz = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in poses])
    spread = 1000 * (xyz.max(axis=0) - xyz.min(axis=0))
    print('  %s: %d poses over %.1f s, median %s, spread x %.1f y %.1f z %.1f mm'
          % (name, len(xyz), window, np.round(np.median(xyz, axis=0), 4).tolist(), *spread), flush=True)
    return np.median(xyz, axis=0).tolist()


class Pan:
    """The scale's mean reading over the last second, if the scale relay is up."""

    def __init__(self, cell):
        self.samples = []
        try:
            from sdl_cell_interfaces.msg import ScaleReading
            from rclpy.qos import qos_profile_sensor_data
            cell.node.create_subscription(ScaleReading, '/scale/reading',
                                          lambda m: self.samples.append((time.time(), m.grams)),
                                          qos_profile_sensor_data)
        except ImportError:
            pass

    def now(self, window=1.0):
        time.sleep(window)
        recent = [g for t, g in self.samples if time.time() - t <= window and math.isfinite(g)]
        return sum(recent) / len(recent) if recent else None

    def peak(self, since, until, base):
        """The reading furthest from *base* between two times, as (change, n samples); (None, 0) without any."""
        during = [g - base for t, g in self.samples if since <= t <= until and math.isfinite(g)]
        return (max(during, key=abs), len(during)) if during else (None, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument('--vessel', help='perceived vessel name, e.g. beaker3')
    where.add_argument('--at', help='X,Y,Z: the vessel bottom centre in base_link [m]')
    ap.add_argument('--rod-length', type=float, required=True,
                    help='wrist3_link to the rod tip along the flange z [m] (hardware/stir_tool README)')
    ap.add_argument('--turns', type=int, default=5)
    ap.add_argument('--radius', type=float, default=0.008, help='circle radius of the tip [m]')
    ap.add_argument('--depth', type=float, default=0.015, help='tip height above the bottom [m]')
    ap.add_argument('--tip-z', type=float, default=None,
                    help='circle at this fixed tip height, base_link z [m], instead of perceived bottom + depth')
    ap.add_argument('--max-z-gap', type=float, default=float(__import__('os').environ.get('SDL_STIR_MAX_Z_GAP', '0.035')),
                    help='--tip-z: refuse when the perceived bottom is further than this from tip-z - depth [m]')
    ap.add_argument('--height', type=float, default=0.070, help='vessel height, bottom to rim [m]')
    ap.add_argument('--clearance', type=float, default=0.030, help='tip above the rim on the way in [m]')
    ap.add_argument('--inner-radius', type=float, default=0.022, help="the vessel's inner radius [m]")
    ap.add_argument('--rod-radius', type=float, default=0.004, help="the rod's radius at the tip [m]")
    ap.add_argument('--margin', type=float, default=0.004, help='kept clear of the wall [m]')
    ap.add_argument('--speed', type=float, default=0.020, help='peak tip speed going in and out [m/s]')
    ap.add_argument('--circle-speed', type=float, default=0.040,
                    help='peak tip speed on the circles [m/s] (author 12-09: twice the 0.020 it was)')
    ap.add_argument('--seed', default=','.join(str(q) for q in HOME1), help='IK seed joints (heading)')
    ap.add_argument('--scale-tolerance', type=float, default=0.5, help='pan change logged as a knock [g]')
    ap.add_argument('--via', choices=['moveit', 'direct'], default='moveit')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--offline', action='store_true', help='plan on the xacro description (needs --at)')
    a = ap.parse_args()
    a.seed = [float(v) for v in a.seed.split(',')]
    if not 0.001 <= a.circle_speed <= 0.05:
        ap.error('--circle-speed must be 0.001-0.05 m/s')
    if a.radius + a.rod_radius > a.inner_radius - a.margin:
        ap.error('radius %.3f + rod %.3f reaches within %.3f of the wall (inner radius %.3f)'
                 % (a.radius, a.rod_radius, a.margin, a.inner_radius))
    if not 0.0 < a.depth < a.height or a.turns < 1 or not 0.001 <= a.speed <= 0.05 or a.rod_length <= 0:
        ap.error('need 0 < depth < height, turns >= 1, speed 0.001-0.05 m/s and a positive rod length')

    if a.offline:
        if not a.at:
            ap.error('--offline needs --at')
        model, data, fid = flange_path.model_from_urdf(flange_path.urdf_from_xacro('hardware:=mock'))
        above, down, circle, up, (line, ring), tips = plan(model, data, fid, a, [float(v) for v in a.at.split(',')])
        print('above %s; down %.0f mm (%d pts), %d circles %.0f mm (%d pts), up; tip above %s, in %s'
              % (np.round(above, 3), 1000 * line, len(down), a.turns, 1000 * ring, len(circle),
                 np.round(tips[0], 3), np.round(tips[1], 3)))
        return 0

    cell = Cell(a.via)
    log = Log(LOG.replace('~', __import__('os').path.expanduser('~')))
    name = a.vessel or 'at'
    try:
        bottom = vessel_bottom(cell, a.vessel) if a.vessel else [float(v) for v in a.at.split(',')]
        fixed = ''
        if a.tip_z is not None:
            seen = bottom[2]
            bottom = [bottom[0], bottom[1], a.tip_z - a.depth]
            if abs(seen - bottom[2]) > a.max_z_gap:
                raise RuntimeError('the bottom is seen at z %.4f, %.0f mm from the %.4f that --tip-z %.4f implies'
                                   ' (more than --max-z-gap %.3f): is the vessel where its height was set?'
                                   % (seen, 1000 * (seen - bottom[2]), bottom[2], a.tip_z, a.max_z_gap))
            fixed = ', tip z fixed at %.4f (bottom seen at z %.4f)' % (a.tip_z, seen)
        model, data, fid = flange_path.model_from_urdf(cell.description())
        above, down, circle, up, (line, ring), _ = plan(model, data, fid, a, bottom)
        log.row('stir', name, 'plan', True, 'bottom %s, %d circles r %.3f at %.3f%s' % (
            np.round(bottom, 4).tolist(), a.turns, a.radius, a.depth, fixed))
        if a.dry_run:
            return 0
        pan = Pan(cell)
        before = pan.now()
        cell.trajectory_controller()
        cell.go_to(above)
        log.row('stir', name, 'above', True)
        t_in = time.time()
        cell.follow(down, flange_path.cosine_times(line, len(down), a.speed))
        log.row('stir', name, 'in', True)
        cell.follow(circle, flange_path.cosine_times(ring, len(circle), a.circle_speed))
        log.row('stir', name, 'circles', True, '%d x r %.3f m, %.0f mm' % (a.turns, a.radius, 1000 * ring))
        cell.follow(up, flange_path.cosine_times(line, len(up), a.speed))
        t_out = time.time()
        after = pan.now()
        if before is None or after is None:
            log.row('stir', name, 'out', True, 'no scale reading')
        else:
            change = after - before
            # The rod pressing on the bottom shows on the pan only while it is in.
            peak, n = pan.peak(t_in, t_out, before)
            during = (', in the vessel up to %+.2f g over %d readings%s'
                      % (peak, n, ' <-- PRESSED the pan or knocked' if abs(peak) > a.scale_tolerance else '')
                      if peak is not None else ', no readings while in the vessel')
            log.row('stir', name, 'out', abs(change) <= a.scale_tolerance,
                    'pan %.2f -> %.2f g (%+.2f)%s' % (before, after, change, during))
        return 0
    except RuntimeError as e:
        log.row('stir', name, 'error', False, str(e))
        return 1
    finally:
        cell.close()


if __name__ == '__main__':
    sys.exit(main())
