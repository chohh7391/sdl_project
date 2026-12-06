#!/usr/bin/env python3
"""Score real-cell Transfer recordings and export the ones fit to replay.

    score_real_trajectories.py RUN_DIR [--beaker-h 0.070] [--export]

RUN_DIR is what record_transfer_real.sh wrote: raw_seed<N>.json, transfer_real.csv,
logs/, SCENE_ENV.txt. For every recording it measures, from the commanded joint
stream and the URDF:

  EEF angle      tool axis to horizontal at finger-close, and its maximum while
                 carrying (the pour itself excluded) -- the rig wants it level
  grasp height   where the fingers close, above the BEAKER'S BASE (bench offset
                 and riser taken from SCENE_ENV.txt), and how far that is below
                 the rim of the REAL beaker (--beaker-h; the model is shorter on
                 purpose, the rim that matters is the real one)
  return         beaker back on its box: centre within the driver's tolerance
                 of the box centre, upright
  pour           lip error at peak tilt, and the peak tilt
  posture        every joint, from finger-close to the open after it, inside the
                 range the plans the cell ran clean held beaker1 in
                 (held_posture_envelope.json, held_posture.py) by --posture-margin

A recording is ACCEPTED only if all hold: EEF <= --max-eef deg, rim clearance >=
--min-rim mm, returned upright onto the box, lip error < --max-lip mm, peak tilt
>= --min-tilt deg, and the posture inside the envelope (--no-posture skips it;
--posture-warn prints how far past it each plan goes and accepts it anyway: the
author's call for the Magbot stack, whose 157 mm longer tool holds the beaker in
postures the envelope's 15 mm adapter plans never reached, 2026-12-04; each such
plan is then checked in RViz and replayed step by step).
A place step (round two's rearrangement, SDL_PLACE_XY in SCENE_ENV.txt, task
place_real) pours nothing: the lip and tilt checks do not apply, and "return"
becomes "place": the beaker set down upright within the driver's tolerance of
SDL_PLACE_XY.
--export writes accepted ones as trajectory CSV + meta through export_trajectory.py
and checks each meta names beaker, the pour target (flask, or beaker2 when
SCENE_ENV.txt has SDL_TARGET_VESSEL=beaker2), scale and riser.

Real-cell only: these trajectories are for the robot, not for the paper.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "trials"))
from solve_scan_poses import Arm, URDF  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import held_posture  # noqa: E402

GRIP = "gripper_finger1_joint"


def grasp_offset_from_urdf(urdf=URDF, flange=0.0):
    """The grasp_frame origin in wrist3_link coordinates, composed along the URDF.

    *flange* is the real cell's adapter flange (SDL_GRIPPER_FLANGE_M, from the
    run's SCENE_ENV.txt): the gripper rides it out along the tool axis, which
    is wrist3_link's z, so it adds to the grasp frame's z and nothing else.

    Read from the URDF, not hardcoded, so a change such as the D435 mount's 4 mm
    TCP shift reaches the score as soon as the URDF carries it. The chain has
    rotations (wrist3->flange and flange->tool0 turn and cancel), so the
    transforms are composed in full rather than their offsets summed.
    """
    from solve_scan_poses import _rpy, _T
    root = ET.parse(urdf).getroot()
    parent_of = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        parent_of[j.find("child").get("link")] = (j.find("parent").get("link"),
                                                  _T(_rpy(*rpy), np.array(xyz)), j.get("type"))
    M, cur = np.eye(4), "grasp_frame"
    while cur != "wrist3_link":
        if cur not in parent_of:
            raise SystemExit("no chain from grasp_frame to wrist3_link in %s" % urdf)
        p, T, typ = parent_of[cur]
        if typ != "fixed":
            raise SystemExit("grasp chain has a %s joint at %s" % (typ, cur))
        M = T @ M
        cur = p
    return M @ np.array([0.0, 0.0, 0.0, 1.0]) + np.array([0.0, 0.0, float(flange), 0.0])


def flange_of(env):
    """Flange face -> gripper a run was recorded with (SCENE_ENV.txt), in metres.

    The stack (SDL_GRIPPER_FLANGE_M) plus, when SDL_WRIST_CAMERA_MOUNT_DEG is
    set, the 4 mm ring of the D435 wrist mount clamped under it -- the same sum
    cuTAMP's flange.py moves its gripper out by.
    """
    flange = float(env.get("SDL_GRIPPER_FLANGE_M", "0") or 0.0)
    if (env.get("SDL_WRIST_CAMERA_MOUNT_DEG") or "").strip():
        flange += 0.004
    return flange


#: How far inside the target's mouth radius the lip has to land. 2 mm is what
#: the flask's long-standing 17 mm criterion leaves inside its 19 mm radius.
LIP_MARGIN_MM = 2.0


def target_mouth_radius_mm(env, target):
    """The pour target's clear opening, from the glassware the run used."""
    sys.path.insert(0, os.path.join(ROOT, "TAMP", "tamp", "src"))
    saved = os.environ.get("SDL_GLASSWARE")
    os.environ["SDL_GLASSWARE"] = env.get("SDL_GLASSWARE", "legacy") or "legacy"
    try:
        from envs.constants import mouth_dia
        return mouth_dia(target) * 1000.0 / 2.0
    finally:
        if saved is None:
            os.environ.pop("SDL_GLASSWARE", None)
        else:
            os.environ["SDL_GLASSWARE"] = saved


def scene_env(run_dir):
    env = {}
    p = os.path.join(run_dir, "SCENE_ENV.txt")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                env[k] = v
    return env

# --- where a moved beaker's tag plate ends up (place step) ---------------------
# The tag mount's plate is fixed to the vessel (hardware/tag_mount): 88 mm square,
# its centre 110 mm from the vessel's axis, level with the vessel's base. A place
# step turns the vessel about z by however much the arm turns between closing and
# opening, and the plate turns with it; the planner models the plate only where
# it started. So the plate's final pose is computed here, and a plan is refused
# when the plate would land on something or, on the balance pan, point the wrong
# way (author's choice 2026-12-06: filter seeds by the plate, not constrain the
# planner).
PLATE_SIDE_M, PLATE_OFFSET_M = 0.088, 0.110
BEAKER_R_M, PAN_HALF_M = 0.027, 0.065


def _rect(centre, half, yaw):
    import math
    c, s_ = math.cos(yaw), math.sin(yaw)
    return [np.array(centre[:2], float), np.array(half, float), np.array([[c, -s_], [s_, c]])]


def _overlap(a, b):
    """Separating-axis test for two oriented rectangles [centre, half, R]."""
    d = b[0] - a[0]
    for R in (a[2], b[2]):
        for k in range(2):
            ax = R[:, k]
            ra = sum(a[1][i] * abs(ax @ a[2][:, i]) for i in range(2))
            rb = sum(b[1][i] * abs(ax @ b[2][:, i]) for i in range(2))
            if abs(ax @ d) > ra + rb:
                return False
    return True


def _xy(spec):
    return [float(v) for v in spec.split(",")]


def plate_after_place(env, final_xy, dyaw_deg, plate_on_pan, plate_tol):
    """(bearing_deg, centre_xy, problems) of the moved vessel's plate after a place.

    `problems` is empty when the plate lands clear: off every other beaker, plate,
    riser, rack and the balance body at its height, and -- on the pan -- within
    plate_tol of plate_on_pan. Returns None when the run names no plate bearing.
    """
    import math
    plates = {}
    for item in (env.get("SDL_TAG_PLATES") or "").split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            plates[k.strip()] = float(v)
    if "beaker" not in plates:
        return None
    bearing = (plates["beaker"] + dyaw_deg + 180.0) % 360.0 - 180.0
    b = math.radians(bearing)
    centre = (final_xy[0] + PLATE_OFFSET_M * math.cos(b), final_xy[1] + PLATE_OFFSET_M * math.sin(b))
    plate = _rect(centre, (PLATE_SIDE_M / 2, PLATE_SIDE_M / 2), b)
    bench = float(env.get("SDL_TABLE_Z_M", "0") or 0)
    h_riser = float(env.get("SDL_BEAKER_RISER_M", "0") or 0)
    top = float(env.get("SDL_SCALE_TOP_M", "0.090") or 0.090)
    pan = _xy(env["SDL_SCALE_PAN_XY"]) if env.get("SDL_SCALE_PAN_XY") else None
    on_pan = pan is not None and abs(final_xy[0] - pan[0]) <= PAN_HALF_M and abs(final_xy[1] - pan[1]) <= PAN_HALF_M

    # Supports: the balance body (up to the pan top), the riser the vessel left
    # (still there), and every SDL_RISERS box. Each as (name, rect, top z).
    boxes = []
    if pan is not None:
        braw = (env.get("SDL_SCALE_BODY_BEARING_DEG") or "").strip()
        sb = math.radians(float(braw)) if braw else math.atan2(pan[1], pan[0])
        u = (math.cos(sb), math.sin(sb))
        boxes.append(("the balance body", _rect((pan[0] + 0.015 * u[0], pan[1] + 0.015 * u[1]),
                                                 (0.125, 0.100), sb), bench + top))
    if env.get("SDL_RISER_XY"):
        rx = float(env.get("SDL_BEAKER_RISER_XY_M") or 0) or h_riser
        ry = float(env.get("SDL_BEAKER_RISER_Y_M") or 0) or rx
        boxes.append(("the riser it left", _rect(_xy(env["SDL_RISER_XY"]), (rx / 2, ry / 2), 0.0),
                      bench + h_riser))
    for item in (env.get("SDL_RISERS") or "").split(";"):
        if ":" in item:
            n, v = item.split(":", 1)
            cx, cy, dx, dy, h = _xy(v)
            boxes.append((n.strip(), _rect((cx, cy), (dx / 2, dy / 2), 0.0), bench + h))
    for item in (env.get("SDL_RACK_BOXES") or "").split(";"):
        if ":" in item:
            n, v = item.split(":", 1)
            cx, cy, cz, dx, dy, dz = _xy(v)
            boxes.append((n.strip(), _rect((cx, cy), (dx / 2, dy / 2), 0.0), cz + dz / 2))

    def support_top(xy):
        best = bench
        for _, rect, z in boxes:
            if rect is boxes[0][1] and pan is not None and not (
                    abs(xy[0] - pan[0]) <= PAN_HALF_M and abs(xy[1] - pan[1]) <= PAN_HALF_M):
                continue          # the body carries a vessel only on its pan
            local = rect[2].T @ (np.array(xy[:2]) - rect[0])
            if abs(local[0]) <= rect[1][0] and abs(local[1]) <= rect[1][1]:
                best = max(best, z)
        return best

    level = support_top(final_xy)     # the plate's height: the vessel's base
    problems = []
    for name, rect, z in boxes:
        if on_pan and name == "the balance body":
            continue                  # judged by the bearing window below
        if z > level - 0.003 and _overlap(plate, rect):
            problems.append("on %s" % name)
    layout = {}
    for item in (env.get("SDL_LAYOUT_XY") or "").split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            layout[k.strip()] = _xy(v)[:2]
    for other in ("beaker2", "beaker3"):
        if other not in layout:
            continue
        o = layout[other]
        if _overlap(plate, _rect(o, (BEAKER_R_M, BEAKER_R_M), 0.0)):
            problems.append("under %s" % other)
        if other in plates:
            ob = math.radians(plates[other])
            oc = (o[0] + PLATE_OFFSET_M * math.cos(ob), o[1] + PLATE_OFFSET_M * math.sin(ob))
            if abs(support_top(o) - level) < 0.010 and _overlap(
                    plate, _rect(oc, (PLATE_SIDE_M / 2, PLATE_SIDE_M / 2), ob)):
                problems.append("on %s's plate" % other)
    if on_pan:
        off = abs((bearing - plate_on_pan + 180.0) % 360.0 - 180.0)
        if off > plate_tol:
            problems.append("on the pan at %+.0f deg, %.0f deg from %+.0f" % (bearing, off, plate_on_pan))
    return bearing, centre, problems


def held_yaw_change_deg(arm, cmds, close, opn):
    """How far the arm turns the held vessel about z between closing and opening."""
    import math
    q = lambda t: np.asarray(min(cmds, key=lambda c: abs(c["t"] - t))["positions"], float)
    D = arm.fk(q(opn))[:3, :3] @ arm.fk(q(close))[:3, :3].T
    return math.degrees(math.atan2(D[1, 0], D[0, 0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--beaker-h", type=float, default=0.070,
                    help="REAL beaker height [m] (measured 70 mm; the model is shorter)")
    ap.add_argument("--max-eef", type=float, default=10.5)
    ap.add_argument("--min-rim", type=float, default=10.0, help="[mm]")
    ap.add_argument("--max-lip", type=float, default=None,
                    help="[mm] default: the pour target's mouth radius less LIP_MARGIN_MM "
                         "(17 for the flask's 38 mm mouth, 20 for beaker2's 44 mm)")
    ap.add_argument("--min-tilt", type=float, default=53.0,
                    help="[deg] peak pour tilt; below ~53 deg a half-full beaker does not pour")
    ap.add_argument("--posture-margin", type=float, default=held_posture.DEFAULT_MARGIN,
                    help="[rad] how far past the clean plans' held posture a joint may go")
    ap.add_argument("--no-posture", action="store_true", help="skip the held-posture check")
    ap.add_argument("--posture-warn", action="store_true",
                    help="report a held posture past the envelope, do not reject on it")
    ap.add_argument("--plate-on-pan", type=float, default=-90.0,
                    help="[deg] place step onto the balance pan: the bearing the moved beaker's tag "
                         "plate has to end at (author 2026-12-06: sideways; -90 sees both side cameras)")
    ap.add_argument("--plate-tol", type=float, default=30.0, help="[deg] how far off --plate-on-pan")
    ap.add_argument("--no-plate", action="store_true", help="place step: skip the plate check")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    envelope = None if a.no_posture else held_posture.load()

    env = scene_env(a.run_dir)
    target = env.get("SDL_TARGET_VESSEL", "flask") or "flask"
    place = (env.get("SDL_PLACE_XY") or "").strip()
    if place:
        print("place step: beaker set down at (%s); no pour, so no lip or tilt check" % place)
    else:
        if a.max_lip is None:
            a.max_lip = target_mouth_radius_mm(env, target) - LIP_MARGIN_MM
        print("pour target %s: lip error must stay under %.1f mm" % (target, a.max_lip))
    bench = float(env.get("SDL_TABLE_Z_M", "0") or 0)
    riser = float(env.get("SDL_BEAKER_RISER_M", "0") or 0)
    base_z = bench + riser                       # the beaker's base, world z
    arm, grasp = Arm(), grasp_offset_from_urdf(flange=flange_of(env))
    print("scene: bench %+.3f m, riser %.3f m -> beaker base at z=%.3f; real beaker %.0f mm; "
          "grasp_frame at (%.3f, %.3f, %.3f) in wrist3_link"
          % (bench, riser, base_z, a.beaker_h * 1000, grasp[0], grasp[1], grasp[2]))

    rows = {}
    csvp = os.path.join(a.run_dir, "transfer_real.csv")
    if os.path.exists(csvp):
        for r in csv.DictReader(open(csvp)):
            rows[r["seed"]] = r              # last row per seed = the recorded run

    def elev(q):
        ax = arm.fk(np.asarray(q, float))[:3, 2]
        return abs(np.degrees(np.arcsin(np.clip(ax[2] / np.linalg.norm(ax), -1, 1))))

    print("\n%-5s %-7s %-9s %-10s %-9s %-9s %-7s %-8s %-7s %s"
          % ("seed", "EEF", "EEF carry", "grasp", "rim gap", "return", "upright", "lip", "tilt", "verdict"))
    accepted = []
    for f in sorted(glob.glob(os.path.join(a.run_dir, "raw_seed*.json")),
                    key=lambda p: int(os.path.basename(p)[8:-5])):
        seed = os.path.basename(f)[8:-5]
        d = json.load(open(f))
        cmds = d.get("commands", [])
        r = rows.get(seed)
        if not cmds or r is None or r.get("plan_success") != "True":
            print("%-5s %s" % (seed, "no plan / not recorded"))
            continue
        ev, prev = [], None
        for s in d.get("states_subsampled", []):
            if GRIP not in s["names"]:
                continue
            c = s["positions"][s["names"].index(GRIP)] > 0.05
            if prev is None:
                prev = c
                continue
            if c != prev:
                ev.append((s["t"], "close" if c else "open"))
                prev = c
        close = next((t for t, e in ev if e == "close"), None)
        opn = next((t for t, e in ev if e == "open"), None)
        if close is None or opn is None:
            print("%-5s %s" % (seed, "gripper never closed and reopened"))
            continue
        ops = d.get("operations", [])
        pour = [o["t"] for o in ops if o["op"] == "pouring"]
        pend = min((o["t"] for o in ops if pour and o["t"] > pour[0] and o["op"] != "pouring"),
                   default=None)
        carry = [elev(c["positions"]) for c in cmds if close <= c["t"] <= opn
                 and not (pour and pend and pour[0] <= c["t"] <= pend)]
        q_close = min(cmds, key=lambda c: abs(c["t"] - close))["positions"]
        grasp_h = ((arm.fk(np.asarray(q_close, float)) @ grasp)[2] - base_z) * 1000.0
        rim = a.beaker_h * 1000.0 - grasp_h
        eef, eef_carry = elev(q_close), max(carry) if carry else float("nan")
        try:
            lip, tilt = float(r["pour_lip_err_mm"]), float(r["pour_peak_tilt_deg"])
        except (KeyError, ValueError):
            lip, tilt = float("inf"), 0.0
        held = [c["positions"] for c in cmds if close <= c["t"] <= opn]
        posture = held_posture.excursions(held, envelope, a.posture_margin) if envelope else {}
        returned = r.get("placed_in_goal") == "True"
        upright = r.get("placed_upright") == "True"
        why = []
        if not eef_carry <= a.max_eef:
            why.append("EEF")
        if rim < a.min_rim:
            why.append("rim")
        if not (returned and upright):
            why.append("place" if place else "return")
        if not place and not lip < a.max_lip:
            why.append("lip")
        if not place and tilt < a.min_tilt:
            why.append("tilt")
        plate_note = ""
        if place and not a.no_plate:
            try:
                fxy = [float(v) for v in (r.get("final_xy") or "").split(";")]
            except ValueError:
                fxy = []
            if len(fxy) != 2:
                fxy = [float(v) for v in place.split(",")]
            res = plate_after_place(env, fxy, held_yaw_change_deg(arm, cmds, close, opn),
                                    a.plate_on_pan, a.plate_tol)
            if res is not None:
                bearing, pc, problems = res
                plate_note = "plate %+.0f deg at (%.3f, %.3f)%s" % (
                    bearing, pc[0], pc[1], (": " + ", ".join(problems)) if problems else "")
                if problems:
                    why.append("plate")
        past = "posture(%s)" % " ".join("%s+%.2f" % jv for jv in posture.items()) if posture else ""
        if past and not a.posture_warn:
            why.append(past)
        print("%-5s %5.1f°  %6.1f°   %6.1f mm %6.1f mm %6s mm %-7s %6s  %6s  %s"
              % (seed, eef, eef_carry, grasp_h, rim, r.get("goal_err_mm", "?"),
                 "yes" if upright else "no",
                 "-" if place else "%.1f" % lip, "-" if place else "%.1f°" % tilt,
                 (("ACCEPT" + ("  past the envelope: " + past if past else "")) if not why
                  else "reject: " + ",".join(why)) + ("  | " + plate_note if plate_note else "")))
        if not why:
            # best first: the smallest lip error, or for a place the smallest
            # distance from where the beaker was to go
            key = lip if not place else float(r.get("goal_err_mm") or "inf")
            accepted.append((key, seed, f, past))

    accepted.sort()
    print("\naccepted %d; best first: %s" % (len(accepted), ", ".join(
        "seed %s (%s %.1f mm%s)" % (s, "place err" if place else "lip", l, ", posture past" if past else "")
        for l, s, _, past in accepted) or "none"))
    if any(past for *_, past in accepted):
        print("posture past the envelope accepted (--posture-warn): check each in RViz, replay step by step")
    if not a.export:
        return 0
    out = os.path.join(a.run_dir, "deliver")
    os.makedirs(out, exist_ok=True)
    for _, seed, f, _ in accepted:
        base = os.path.join(out, "traj_realcell_seed%s" % seed)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "trials", "export_trajectory.py"),
                        "--rec", f, "--out-csv", base + ".csv", "--out-meta", base + ".meta.json",
                        "--sim-log-dir", os.path.join(a.run_dir, "logs")], check=True,
                       stdout=subprocess.DEVNULL)
        lay = json.load(open(base + ".meta.json")).get("layout_the_trajectory_assumes") or {}
        missing = [k for k in ("beaker", target, "scale", "riser") if k not in lay]
        print("exported %s%s" % (base + ".csv", "  META MISSING %s" % missing if missing else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
