"""Whether a real-cell plan ends where it started -- home -- with its own planned way back.

The replay's last step is a MoveIt move to the plan's start pose, and MoveIt's scene has no
vessels. A plan whose return home the planner could not make (cutamp motion_solver
GO_HOME_FALLBACK) ends beside the vessel it set down, and that MoveIt move then went
straight through it: 2026-12-09, B -> C seed 5 knocked B 27 mm and 57 deg on the pan. A plan
that ends at its start leaves that move nothing to do. plan_remote.sh now asks the planner
for it (SDL_REQUIRE_GO_HOME=1); this refuses the plans made before that, or without it.
"""
import csv
import os

import yaml

#: How far the last row may be from the first, per joint [rad].
HOME_TOL_RAD = 0.02


def plan_base(path):
    """The plan's BASE (traj_realcell_seedN, no .csv) from a BASE or a transfer's task_params.yaml."""
    if path.endswith('.yaml'):
        with open(path, encoding='utf-8') as stream:
            doc = yaml.safe_load(stream) or {}
        if doc.get('transfer_plan'):
            return str(doc['transfer_plan'])
        return path[:-len('.task_params.yaml')] if path.endswith('.task_params.yaml') else path
    return path[:-len('.csv')] if path.endswith('.csv') else path


def home_gap(path):
    """(largest |last - first| over the six joints [rad], csv path) of a plan."""
    csv_path = plan_base(path) + '.csv'
    with open(csv_path, newline='', encoding='utf-8') as stream:
        rows = list(csv.reader(stream))[1:]
    first = [float(v) for v in rows[0][1:7]]
    last = [float(v) for v in rows[-1][1:7]]
    return max(abs(a - b) for a, b in zip(first, last)), csv_path


def refusal(path):
    """None when the plan ends at its start, else why it is refused."""
    if not path or not os.path.exists(plan_base(path) + '.csv'):
        return None
    gap, csv_path = home_gap(path)
    if gap <= HOME_TOL_RAD:
        return None
    return ('%s ends %.2f rad from its start: it has no planned way home, and the executor\'s '
            'MoveIt home does not know the vessels (12-09 it knocked B). Re-plan it '
            '(plan_remote.sh asks for the way home: SDL_REQUIRE_GO_HOME=1)' % (os.path.basename(csv_path), gap))
