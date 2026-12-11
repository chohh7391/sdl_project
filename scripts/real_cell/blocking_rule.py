#!/usr/bin/env python3
"""Round two's blocking rule: which beaker stands in D's +x approach corridor.

    blocking_rule.py --D 0.334,-0.300 --O 0.48,-0.30 --E 0.37,0.31 --E-on-scale
    blocking_rule.py --D 0.347,-0.303 --E 0.515,-0.23        # two beakers (no --O)
    blocking_rule.py --layouts LAYOUTS.csv     # every row of a layout table

The command is "transfer G g from D to E, then stir E" (WORKFLOW.md). D stands on
its box, E on the scale or on a riser, O (the third beaker) on a riser. The
author chose this rule on 2026-12-06 for deciding whether something blocks D:

    X blocks D  <=>  x_X - x_D > 0  and  |y_X - y_D| < CORRIDOR_HALF_WIDTH_M

i.e. X's centre is ahead of D's (away from the robot) and inside a strip along
+x centred on D. The half-width 0.13 m is the planner's tool-changer radius
0.09 m (SDL_GRIPPER_FLANGE_RADIUS_M in record_transfer_real.sh; still the
placeholder the author has to measure) plus a riser's half side 0.04 m: a riser
that reaches into the gripper's path counts.

It is a DECLARED rule, like the sim parser's "within 20 cm" (tamp_xdl_parser.py
get_obstacle_info_and_candidate_grids), not what the planner can or cannot do.
In the 12-05/06 layout study the planner took D from the -y side in 71 of 76
plans, whatever stood in front of D (~/real_cell_runs/sweep_20261205/REPORT.md).

Cases (Algorithm 1's branches):
  A  nothing blocks D and E is on the scale: pour.
  B  O blocks D: move O out of range first.
  C  E blocks D: move E to the scale (the stirrer zone) first.
  B+C  both: O first, then E.
A layout where E is off the scale and blocks nothing is not one of the three
(the author left "E to the scale when it blocks nothing" out): reported as such.

Two beakers only (author, 2026-12-08; no --O): A = D (beaker1) and B = E (beaker2).
E never starts on the scale, and every pour is on the scale, so E is always moved
onto it first. The rule decides only WHY, which the run logs:
  C   E blocks D: move E to the scale (the rearrangement clears D's corridor).
  C0  E blocks nothing: move E to the scale all the same (the pour is weighed there).

A layout table should keep every beaker MARGIN_M clear of the corridor's edges,
so that a few millimetres of perception error cannot flip the decision; rows
closer than that are flagged.
"""
import argparse
import csv
import sys

CORRIDOR_HALF_WIDTH_M = 0.13   # tool-changer radius 0.09 + riser half side 0.04
MARGIN_M = 0.02                # a layout's beakers stay this far from the corridor's edges


def corridor_clearance(d, x):
    """Signed distance [m] of x's centre from the corridor's boundary: > 0 inside."""
    ahead = x[0] - d[0]                                  # > 0: in front of D
    across = CORRIDOR_HALF_WIDTH_M - abs(x[1] - d[1])    # > 0: within the strip's width
    if ahead > 0 and across > 0:
        return min(ahead, across)
    if ahead <= 0 and across <= 0:
        return -(ahead ** 2 + across ** 2) ** 0.5
    return min(ahead, across)


def blocks(d, x):
    return x[0] - d[0] > 0 and abs(x[1] - d[1]) < CORRIDOR_HALF_WIDTH_M


def decide(d, o, e, e_on_scale):
    """(case, moves, near_edge) for D at d, O at o, E at e (x, y in base_link, m)."""
    moves, near = [], []
    o_blocks, e_blocks = o is not None and blocks(d, o), (not e_on_scale) and blocks(d, e)
    for name, p, skip in (("O", o, o is None), ("E", e, e_on_scale)):
        if skip:
            continue
        c = corridor_clearance(d, p)
        if abs(c) < MARGIN_M:
            near.append("%s %.0f mm from the corridor edge" % (name, abs(c) * 1e3))
    if o_blocks:
        moves.append("O out of range")
    if e_blocks:
        moves.append("E to the scale")
    if e_on_scale:
        case = "B" if o_blocks else "A"
    elif e_blocks:
        case = "B+C" if o_blocks else "C"
    elif o is None:
        case = "C0"
        moves.append("E to the scale (it blocks nothing; the pour is weighed there)")
    else:
        case = "none (E off the scale, blocking nothing)"
    return case, moves, near


def xy(s):
    x, y = (float(v) for v in s.split(","))
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--D", type=xy, help="D's centre X,Y")
    ap.add_argument("--O", type=xy, help="O's centre X,Y (leave out: two beakers, A and B)")
    ap.add_argument("--E", type=xy, help="E's centre X,Y")
    ap.add_argument("--E-on-scale", action="store_true", help="E stands on the scale pan")
    ap.add_argument("--layouts", help="CSV with dx,dy,ox,oy and either ex,ey (E on a riser) "
                    "or pan_x,pan_y (E on the scale); a 'pan' column X:Y also works")
    a = ap.parse_args()
    if a.layouts:
        rows = list(csv.DictReader(open(a.layouts)))
        print("layout  D               O               E                     case  moves; flags")
        for i, r in enumerate(rows):
            d, o = (float(r["dx"]), float(r["dy"])), (float(r["ox"]), float(r["oy"]))
            if r.get("ex"):
                e, on = (float(r["ex"]), float(r["ey"])), False
            elif r.get("pan_x"):
                e, on = (float(r["pan_x"]), float(r["pan_y"])), True
            else:
                e, on = xy(r["pan"].replace(":", ",")), True
            case, moves, near = decide(d, o, e, on)
            print("%-7s (%.3f,%.3f) (%.3f,%.3f) (%.3f,%.3f)%s %-5s %s%s"
                  % (r.get("layout", i), d[0], d[1], o[0], o[1], e[0], e[1], " scale" if on else " riser",
                     case, ", ".join(moves) or "-", ("; " + "; ".join(near)) if near else ""))
        return 0
    if not (a.D and a.E):
        ap.error("give --D and --E (and --O for a third beaker), or --layouts")
    case, moves, near = decide(a.D, a.O, a.E, a.E_on_scale)
    print("case %s: %s" % (case, ", ".join(moves) or "no move"))
    for n in near:
        print("WARNING: %s (< %.0f mm): perception error could flip this" % (n, MARGIN_M * 1e3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
