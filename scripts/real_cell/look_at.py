#!/usr/bin/env python3
"""MoveIt joint move to one waypoint of the recovery sweep table, then stop and hold there.

    look_at.py [--sweep SWEEP_YAML] WAYPOINT_NAME          e.g. look_at.py survey_r5c0

Why: the wrist-camera recovery sweep misses tags it sees, because on PN64 the arm's /tf
arrives 0.6-1.8 s behind the wrist image (2026-12-07). With the arm still, the wrist camera
reads fine. So: move here, then, with the arm still,
    measure_vessels.py beaker1 beaker2 beaker3 --camera wrist --min-margin 55
- survey_r5c0 (wrist3 at (0.375, -0.224, 0.755), tool 8 deg off vertical) read beaker1 and
  beaker3 on D's box on 2026-12-07 (37 poses each).
- survey_r2c0 (wrist3 at (0.525, -0.225, 0.755)) puts the tool axis on the bench at (0.483, -0.326),
  next to support PA (0.50, -0.26). It has not been tried on the real cell.
- The sweep tables hold joints only; the positions above are FK of fr5_bench_beakers.yaml.

Uses tool_change.py's Cell (MoveIt bridge, collision-checked), as `tool_change.py home` does.
IT MOVES THE ARM: run it only after the author's go, asked right before it.
"""
import argparse
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tool_change import Cell  # noqa: E402

SWEEP = os.path.join(HERE, '../../ros2_cell_ws/src/sdl_cell_tasks/config/sweep/fr5_bench_beakers.yaml')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('waypoint')
    ap.add_argument('--sweep', default=os.path.normpath(SWEEP))
    a = ap.parse_args()
    table = yaml.safe_load(open(a.sweep))
    wps = [w for s in table['sweeps'] for w in s['waypoints']]
    wp = next((w for w in wps if w['name'] == a.waypoint), None)
    if wp is None:
        sys.exit('no waypoint %s in %s (have %s)' % (a.waypoint, a.sweep, ', '.join(sorted({w['name'] for w in wps}))))
    joints = [float(q) for q in wp['joints']]
    cell = Cell('moveit')
    cell.trajectory_controller()
    print('moving by MoveIt to %s: %s' % (a.waypoint, ['%.4f' % q for q in joints]), flush=True)
    cell.go_to(joints)
    print('arrived at %s: %s' % (a.waypoint, ['%.4f' % q for q in cell.current()]), flush=True)


if __name__ == '__main__':
    main()
