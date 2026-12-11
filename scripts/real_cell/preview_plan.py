#!/usr/bin/env python3
"""Where the wrist camera goes on a real-cell plan, and an RViz preview of the plan with it.

    preview_plan.py RUN/deliver/traj_realcell_seedN.csv [...]            # report only
    preview_plan.py RUN/deliver/traj_realcell_seed1.csv --rviz           # + animate it

The D435 ring mount (hardware/d435_ring_mount) is in no planner and in no MoveIt
model: the planner covers the Magbot stack with a 0.09 m cylinder, and the
camera's far corner reaches 0.0985 m from the tool axis. This script puts the
mount's boxes (the README's, 2 mm larger all round) on wrist3_link at the
azimuth the hand-eye calibration measured (camera_extrinsics.yaml, wrist), and
for each plan reports:

  * at the grasp (the plan's first gripper close): which way the camera arm
    points in the base frame, where the camera box is and how high it reaches;
  * along the path: the camera box's least clearance to every object the cell
    has where the plan's own layout puts it (bench, beakers, riser, balance,
    tag plates, tool racks) and to the two standing cameras, whose stands are
    not modelled anywhere (here: a sphere at the camera and a 25 mm post under
    it, APPROXIMATE).

  * along the path: the AG-95 body's least clearance to the standing cameras and
    their stands (its axis, flange face to jaw tips, less an approximate 48 mm half
    width): the camera box is not the only thing that can reach a stand.

  * at the pour: how far the pour controller can tip D about its lip from the
    plan's handover before a joint reaches its limit. The controller's own
    geometry (pouring_controller.yaml: grasp depth, vessel and receiver sizes,
    lip height, gap and inset, max_tilt, its 0.01 rad limit margin), the receiver
    rim and D's bottom from the plan's _cell.yaml. On 2026-12-07 seed 5 stopped
    at 40 deg with j1 at its upper limit and the pour failed; this predicts 41.

By default the path is the grasp-only trial's (sdl_grasp_trial): the reach up
to the close, then the same reach backwards. --full checks the whole plan.

--rviz also starts rviz2 on rviz/preview.rviz (robot, MoveIt's trajectory
display looping the path with the camera attached, the cell as markers) and
keeps publishing until rviz is closed. No camera images: the laptop does not
show images (2026-12-06). Display only; nothing is sent to the robot.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXTRINSICS = os.path.join(ROOT, "ros2_cell_ws/src/sdl_cell_bringup/config/real/camera_extrinsics.yaml")
POUR_YAML = os.path.join(ROOT, "ros2_cell_ws/src/sdl_cell_bringup/config/real/pouring_controller.yaml")
sys.path.insert(0, HERE)

#: hardware/d435_ring_mount/README.md, mount frame (origin on the flange face's axis,
#: +z down the tool axis, +x toward the camera), metres, already 2 mm larger all round.
MOUNT_BOXES = (
    ("arm", (0.038, -0.034, -0.002), (0.073, -0.002, 0.018)),
    ("stalk", (0.059, -0.034, 0.014), (0.073, -0.002, 0.103)),
    ("camera", (0.038, -0.065, 0.097), (0.074, 0.029, 0.139)),
)
#: The flange face in wrist3_link (flange.py FLANGE_FACE_Z).
FLANGE_FACE_Z = 0.100
#: The bench (FR5 bench, base_link): x -0.123..0.657, y -0.42..0.42.
BENCH_X, BENCH_Y = (-0.123, 0.657), (-0.42, 0.42)
BEAKER_R, BEAKER_H = 0.027, 0.070
GRID_M = 0.005
JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]
FINGER_OPEN, FINGER_ON_BEAKER = 0.0475, 0.027
#: The AG-95 itself, for the standing cameras the planner does not model: its axis from
#: the flange face to the jaw tips (author's ruler 2026-12-06: tips ~0.300 below wrist3),
#: with a half width of 0.048 (the 95 mm body; APPROXIMATE, not measured on this unit).
AG95_AXIS_M, AG95_HALF_M = (FLANGE_FACE_Z, 0.300), 0.048


def camera_azimuth_deg():
    """The camera arm's azimuth about the tool axis, from wrist3_link +x toward +y (hand-eye)."""
    for t in yaml.safe_load(open(EXTRINSICS))["transforms"]:
        if t["name"] == "wrist":
            x, y, _ = t["xyz"]
            return math.degrees(math.atan2(y, x))
    raise SystemExit("no wrist entry in %s" % EXTRINSICS)


#: SDL_SIDE_CAMS_COLLIDE=1: count side_1 / side_2 (cameras and stands, at camera_extrinsics.yaml)
#: as obstacles. Off by default since 2026-12-09: the author perceives with the wrist camera only
#: for now and will mount the side cameras up out of the arm's way for the real runs
#: ("camera side1, 2에 대한 collision을 빼버려"); turn it back on once they are re-calibrated there.
SIDE_CAMS_COLLIDE = os.environ.get("SDL_SIDE_CAMS_COLLIDE", "") == "1"


def side_cameras():
    """side_1 / side_2 positions, or none when they are not obstacles (SIDE_CAMS_COLLIDE)."""
    if not SIDE_CAMS_COLLIDE:
        return {}
    out = {}
    for t in yaml.safe_load(open(EXTRINSICS))["transforms"]:
        if t["name"] in ("side_1", "side_2"):
            out[t["name"]] = np.array(t["xyz"], float)
    return out


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mount_points(az):
    """Grid points filling the mount boxes, in wrist3_link, and each box's centre/size there."""
    R = rz(az)
    pts, boxes = [], []
    for name, lo, hi in MOUNT_BOXES:
        lo, hi = np.array(lo), np.array(hi)
        axes = [np.linspace(lo[i], hi[i], max(2, int(math.ceil((hi[i] - lo[i]) / GRID_M)) + 1)) for i in range(3)]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pts.append(g @ R.T + [0.0, 0.0, FLANGE_FACE_Z])
        boxes.append((name, R @ ((lo + hi) / 2.0) + [0.0, 0.0, FLANGE_FACE_Z], hi - lo))
    return np.concatenate(pts), boxes


def sdf_box(p, centre, dims, yaw_deg=0.0):
    local = (p - centre) @ rz(yaw_deg)          # = R(-yaw) (p - c), row vectors
    q = np.abs(local) - np.asarray(dims) / 2.0
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def sdf_cyl(p, xy, r, z0, z1):
    dxy = np.linalg.norm(p[..., :2] - xy, axis=-1) - r
    dz = np.maximum(z0 - p[..., 2], p[..., 2] - z1)
    q = np.stack([dxy, dz], -1)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def scene_obstacles(meta, env):
    """(label, sdf(points)) for everything in the plan's layout, at the plan's heights."""
    lay = meta["layout_the_trajectory_assumes"]
    bench = float(env.get("SDL_TABLE_Z_M", "-0.013"))
    riser_h = float(lay["riser"]["dims"][2]) if "riser" in lay else 0.0
    scale_h = float(lay["scale"]["dims"][2]) if "scale" in lay else 0.0
    riser_xy = np.array(lay["riser"]["xy"]) if "riser" in lay else None
    riser_d = np.array(lay["riser"]["dims"]) if "riser" in lay else None

    def support(name, xy):
        if name == "beaker2":
            return bench + scale_h
        if riser_d is not None and np.all(np.abs(np.asarray(xy) - riser_xy) <= riser_d[:2] / 2.0):
            return bench + riser_h
        return bench

    obs = []
    bx, by = BENCH_X, BENCH_Y
    obs.append(("bench top", lambda p: sdf_box(p, np.array([(bx[0] + bx[1]) / 2, (by[0] + by[1]) / 2, bench - 0.025]),
                                                (bx[1] - bx[0], by[1] - by[0], 0.05))))
    names = {"beaker": "D (beaker1)", "beaker2": "E (beaker2)", "beaker3": "O (beaker3)"}
    for key, label in names.items():
        if key in lay:
            xy = np.array(lay[key]["xy"])
            z0 = support(key, xy)
            obs.append((label, lambda p, xy=xy, z0=z0: sdf_cyl(p, xy, BEAKER_R, z0, z0 + BEAKER_H)))
            tag = lay.get("tag_" + key)
            if tag:
                d = np.array(tag["dims"])
                c = np.array([tag["xy"][0], tag["xy"][1], z0 - d[2] / 2.0])
                obs.append(("%s tag plate" % label.split()[0],
                            lambda p, c=c, d=d, yaw=tag["yaw_deg"]: sdf_box(p, c, d, yaw)))
    for key, label in (("riser", "D's box"), ("scale", "balance")):
        if key in lay:
            d = np.array(lay[key]["dims"])
            c = np.array([lay[key]["xy"][0], lay[key]["xy"][1], bench + d[2] / 2.0])
            obs.append((label, lambda p, c=c, d=d, yaw=lay[key].get("yaw_deg", 0.0): sdf_box(p, c, d, yaw)))
    for item in (env.get("SDL_RACK_BOXES") or "").split(";"):
        if ":" in item:
            name, vals = item.split(":")
            x, y, z, dx, dy, dz = (float(v) for v in vals.split(","))
            obs.append((name.replace("rack_", "rack ").replace("ag95", "AG-95").replace("stir", "stir"),
                        lambda p, c=np.array([x, y, z]), d=np.array([dx, dy, dz]): sdf_box(p, c, d)))
    for name, c in side_cameras().items():
        obs.append(("%s camera (approx.)" % name, lambda p, c=c: np.linalg.norm(p - c, axis=-1) - 0.06))
        obs.append(("%s stand (approx.)" % name,
                    lambda p, c=c: sdf_cyl(p, c[:2], 0.025, bench, c[2] - 0.06)))
    return obs


def load_plan(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    t = np.array([float(r["t_s"]) for r in rows])
    q = np.array([[float(r[j]) for j in JOINTS] for r in rows])
    ops = [r.get("operation", "") for r in rows]
    base = csv_path[:-len(".csv")]
    meta = json.load(open(base + ".meta.json"))
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(csv_path)))
    env = {}
    p = os.path.join(run_dir, "SCENE_ENV.txt")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                env[k] = v
    return t, q, ops, meta, env


def describe_direction(d, at_xy):
    """Words for a unit vector in base_link, seen from where the camera is."""
    if d[2] > 0.7:
        return "UP"
    if d[2] < -0.7:
        return "DOWN"
    out = []
    radial = -np.asarray(at_xy) / max(np.linalg.norm(at_xy), 1e-9)   # toward the robot base
    h = d[:2] / max(np.linalg.norm(d[:2]), 1e-9)
    c = float(h @ radial)
    side = "toward the robot" if c > 0.5 else ("away from the robot" if c < -0.5 else "sideways")
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, d[2]))))
    out.append("horizontal-ish (%+.0f deg from level), %s, base dir (%+.2f, %+.2f, %+.2f)" % (tilt, side, *d))
    return "; ".join(out)


#: How far D's spout may face from the fingertips before the report says to turn D [deg].
SPOUT_TOL_DEG = 15.0


def plate_bearing(meta, env):
    """The picked beaker's tag plate bearing the plan was made with (SDL_TAG_PLATES), or None."""
    for item in env.get("SDL_TAG_PLATES", "").split(";"):
        name, _, deg = item.partition(":")
        if name.strip() == "beaker" and deg.strip():
            return float(deg)
    return None


#: pouring_controller.cpp joints_at_limits(): a joint this close to a limit is at it [rad].
LIMIT_MARGIN = 0.01
#: --limit-margin [rad]: the margin the reach is judged with, if more than the controller's. The
#: author (2026-12-09): a pour that doesn't make it within the planner's 0.1 rad doesn't make it.
REACH_LIMIT_MARGIN = None


#: --max-tilt [rad]: how far to try the tilt, in place of the liquid pour's max_tilt (69 deg). A
#: pour-all drains toward drain.end_tilt (100 deg), so its reach is wanted past 69 (2026-12-09).
MAX_TILT_OVERRIDE = None
#: --drain: the goal is a pour-all, so the lip is held at drain.lip_height (when set) in place of
#: geometry.lip_height, as the controller does (2026-12-10).
DRAIN = False


def pour_settings():
    """The real pour controller's geometry (pouring_controller.yaml)."""
    p = yaml.safe_load(open(POUR_YAML))["pouring_controller"]["ros__parameters"]
    g = p["geometry"]
    drain_h = float((p.get("drain") or {}).get("lip_height", 0.0) or 0.0)
    lip_h = drain_h if DRAIN and drain_h > 0.0 else g["lip_height"]
    return dict(depth=g["grasp_depth"], vr=g["vessel_radius"], vh=g["vessel_height"],
                rr=g["receiver_radius"], lip_h=lip_h, gap=g["lip_gap"], inset=g["lip_inset"],
                max_tilt=MAX_TILT_OVERRIDE if MAX_TILT_OVERRIDE else p["max_tilt"])


def pour_reach(model, data, fid, q_hand, q_grasp, marker, rim, cfg, step_deg=1.0):
    """How far the pour controller can tip D about its lip from the plan's handover.

    Its sequence, as it logs it: D's axis from the grasp (grasp_depth along the
    tool axis) and its bottom from the marker; the lip on D's rim toward the
    fingertips (liquid.tilt_about: fingertips); an align that puts the lip
    lip_gap short of the receiver's near rim and lip_height above it, the
    orientation kept; then the tilt about the lip, the lip moving in to lip_inset
    at max_tilt. Each step is solved from the one before (damped least squares,
    the limits less LIMIT_MARGIN); the reach is the last tilt it followed within
    the controller's ik_tolerance (2 mm, 0.004 rad). Run 1 of 2026-12-07 (seed 5)
    matched to ~2 mrad at the tilt's start and to 1 deg at the block (j1).
    Returns (reach rad, joints at a limit there, heading deg).
    """
    import pinocchio as pin
    import flange_path
    vdx = [model.joints[model.getJointId(j)].idx_v for j in JOINTS]
    margin = REACH_LIMIT_MARGIN if REACH_LIMIT_MARGIN is not None else LIMIT_MARGIN
    lo = model.lowerPositionLimit[:6] + margin
    hi = model.upperPositionLimit[:6] - margin
    up = np.array([0.0, 0.0, 1.0])

    def fk(q):
        return flange_path.fk(model, data, fid, q)

    def ik(q0, target, iterations):
        q = np.array(q0, float)
        for _ in range(iterations):
            qq, T = fk(q)
            err = pin.log6(T.actInv(target)).vector
            if np.linalg.norm(err) < 1e-5:
                break
            J = pin.computeFrameJacobian(model, data, qq, fid, pin.LOCAL)[:, vdx]
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err), -0.05, 0.05), lo, hi)
        err = pin.log6(fk(q)[1].actInv(target)).vector
        return q, np.linalg.norm(err[:3]) <= 0.002 and np.linalg.norm(err[3:]) <= 0.004

    _, Tg = fk(q_grasp)
    jaw_h = (Tg.translation + cfg["depth"] * Tg.rotation[:, 2])[2] - marker[2]
    _, Th = fk(q_hand)
    a = Th.rotation[:, 2]
    h = np.array([a[0], a[1], 0.0]) / max(np.linalg.norm(a[:2]), 1e-9)
    lip = Th.translation + cfg["depth"] * a + (cfg["vh"] - jaw_h) * up + cfg["vr"] * h
    near = np.array([rim[0], rim[1], rim[2]]) - cfg["rr"] * h
    lip0 = near - cfg["gap"] * h + cfg["lip_h"] * up
    T0 = pin.SE3(Th.rotation, Th.translation + (lip0 - lip))
    heading = math.degrees(math.atan2(h[1], h[0]))
    q, ok = ik(q_hand, T0, 300)
    if not ok:
        return 0.0, ["the align"], heading
    k = np.cross(up, h)
    tilt, step = 0.0, math.radians(step_deg)
    while tilt < cfg["max_tilt"] - 1e-9:
        nxt = min(tilt + step, cfg["max_tilt"])
        R = pin.AngleAxis(nxt, k).matrix()
        lip_t = lip0 + (cfg["inset"] + cfg["gap"]) * nxt / cfg["max_tilt"] * h
        q_next, ok = ik(q, pin.SE3(R @ T0.rotation, lip_t + R @ (T0.translation - lip0)), 60)
        if not ok:
            pinned = ["%s at its %s limit" % (JOINTS[i], "lower" if q[i] - lo[i] < hi[i] - q[i] else "upper")
                      for i in range(6) if min(q[i] - lo[i], hi[i] - q[i]) < 0.01]
            return tilt, pinned or ["no joint at a limit: a singularity"], heading
        q, tilt = q_next, nxt
    return tilt, [], heading


def analyse(csv_path, full, model, data, fid, pts_w3, az, spout_deg=None):
    t, q, ops, meta, env = load_plan(csv_path)
    closes = [e["t_s"] for e in meta.get("gripper_events", []) if e["event"] == "close"]
    t_close = closes[0] if closes else t[-1]
    k_close = int(np.searchsorted(t, t_close))
    k_close = min(k_close, len(t) - 1)
    idx = range(len(t)) if full else range(k_close + 1)
    import flange_path
    obs = scene_obstacles(meta, env)
    best = {name: (np.inf, None) for name, _ in obs}
    # The gripper body against what no planner has: the standing cameras and their stands.
    unmodelled = [(name, f) for name, f in obs if "camera" in name or "stand" in name]
    body = {name: (np.inf, None) for name, _ in unmodelled}
    axis_s = np.linspace(AG95_AXIS_M[0], AG95_AXIS_M[1], 15)
    cam_track = []
    for k in idx:
        _, T = flange_path.fk(model, data, fid, q[k])
        P = pts_w3 @ T.rotation.T + T.translation
        cam_track.append(P.mean(axis=0))
        for name, f in obs:
            d = float(f(P).min())
            if d < best[name][0]:
                best[name] = (d, k)
        A = T.translation + np.outer(axis_s, T.rotation[:, 2])
        for name, f in unmodelled:
            d = float(f(A).min()) - AG95_HALF_M
            if d < body[name][0]:
                body[name] = (d, k)
    _, Tg = flange_path.fk(model, data, fid, q[k_close])
    Pg = pts_w3 @ Tg.rotation.T + Tg.translation
    arm_dir = Tg.rotation @ rz(az)[:, 0]
    tool_axis = Tg.rotation[:, 2]
    seed = meta.get("seed")
    lines = ["=" * 78,
             "%s  (seed %s, %s path: %d of %d rows, grasp close at t=%.2f s)"
             % (os.path.basename(csv_path), seed, "whole" if full else "grasp-only reach",
                len(list(idx)), len(t), t_close)]
    lines.append("at the grasp: wrist3 (%.3f, %.3f, %.3f), tool axis (%+.2f, %+.2f, %+.2f)"
                 % (*Tg.translation, *tool_axis))
    lines.append("  camera arm points %s" % describe_direction(arm_dir, Pg.mean(axis=0)[:2]))
    lines.append("  camera box centre (%.3f, %.3f, %.3f); its z spans %.3f .. %.3f (tool axis at the camera: z %.3f)"
                 % (*Pg.mean(axis=0), Pg[:, 2].min(), Pg[:, 2].max(),
                    (Tg.translation + tool_axis * 0.22)[2]))
    # The spout. Water is tipped toward the fingertips (pouring_controller.yaml
    # liquid.tilt_about: fingertips), and the beaker stays as it was gripped,
    # so its spout has to face the fingertips' heading at the grasp. Perception
    # sees only the tag plate, not the spout: the author reads the spout's
    # direction off the bench (--spout) and turns the beaker to the bearing
    # printed here (2026-12-06: "비커의 뾰족한 부분의 위치가 가장 중요한거야").
    fingertips = math.degrees(math.atan2(tool_axis[1], tool_axis[0]))
    line = "  D's spout must face %+.0f deg (base, the fingertips at the grasp) to pour from it" % fingertips
    if spout_deg is not None:
        off = (spout_deg - fingertips + 180.0) % 360.0 - 180.0
        line += "; it faces %+.0f now: %+.0f off%s" % (
            spout_deg, off, "" if abs(off) <= SPOUT_TOL_DEG else "  <-- turn D by %+.0f deg" % -off)
    lines.append(line)
    plate = plate_bearing(meta, env)
    if plate is not None:
        rel = (plate - fingertips + 180.0) % 360.0 - 180.0
        lines.append("  D's tag plate (planned at %+.0f deg) sits %+.0f deg from the fingertips "
                     "(0 the pour side, +-90 the jaws, 180 the wrist)" % (plate, rel))
    cell_path = csv_path[:-len(".csv")] + "_cell.yaml"
    move_rows = [k for k, o in enumerate(ops) if o == "Move_to_Surface"]
    pour = yaml.safe_load(open(cell_path)).get("pour") if os.path.exists(cell_path) else None
    if pour and move_rows:
        cfg = pour_settings()
        reach, pinned, heading = pour_reach(model, data, fid, q[move_rows[-1]], q[k_close],
                                            pour["grasp_marker"], pour["receiver_rim"], cfg)
        line = ("  the pour (handover t=%.2f s, toward heading %+.0f deg): the tilt about the lip reaches %.0f of "
                "max_tilt %.0f deg" % (t[move_rows[-1]], heading, math.degrees(reach), math.degrees(cfg["max_tilt"])))
        if pinned:
            line += " (%s)  <-- SHORT: the pour may end early there" % ", ".join(pinned)
        lines.append(line)
    else:
        lines.append("  the pour: not checked (no %s with a pour: section)" % os.path.basename(cell_path))
    lines.append("  least clearance of the camera box (m) along the path, nearest first:")
    for name, (d, k) in sorted(best.items(), key=lambda kv: kv[1][0]):
        flag = "  <-- CONTACT" if d <= 0.0 else ("  <-- under 20 mm" if d < 0.02 else "")
        lines.append("    %-28s %+.3f  at t=%5.2f s (%s)%s" % (name, d, t[k], ops[k] or "-", flag))
    lines.append("  least clearance of the AG-95 body (its axis less %.0f mm, approx.) to the standing cameras:"
                 % (AG95_HALF_M * 1e3))
    for name, (d, k) in sorted(body.items(), key=lambda kv: kv[1][0]):
        flag = "  <-- CONTACT" if d <= 0.0 else ("  <-- under 30 mm" if d < 0.03 else "")
        lines.append("    %-28s %+.3f  at t=%5.2f s (%s)%s" % (name, d, t[k], ops[k] or "-", flag))
    return "\n".join(lines), dict(seed=seed, best=best, arm_dir=arm_dir, t=t, q=q, k_close=k_close,
                                  meta=meta, env=env, cam_track=np.array(cam_track))


# ----------------------------------------------------------------------------- rviz

def rviz_preview(res, csv_path, boxes_w3, az):
    import rclpy
    from geometry_msgs.msg import Point, Pose
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, DisplayTrajectory, RobotState, RobotTrajectory
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from builtin_interfaces.msg import Duration
    from sensor_msgs.msg import JointState
    from shape_msgs.msg import SolidPrimitive
    from std_msgs.msg import ColorRGBA
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from visualization_msgs.msg import Marker, MarkerArray

    rclpy.init()
    node = rclpy.create_node("sdl_plan_preview")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    pub_traj = node.create_publisher(DisplayTrajectory, "/sdl_preview/display_path", latched)
    pub_scene = node.create_publisher(MarkerArray, "/sdl_preview/scene", latched)

    # the robot description the bringup runs on (with the AG-95), for rviz's own parameters
    from rcl_interfaces.srv import GetParameters
    def get_param(server, name):
        cli = node.create_client(GetParameters, "/%s/get_parameters" % server)
        if not cli.wait_for_service(timeout_sec=5.0):
            raise SystemExit("no %s: is the bringup running?" % server)
        fut = cli.call_async(GetParameters.Request(names=[name]))
        rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
        return fut.result().values[0].string_value
    urdf = get_param("robot_state_publisher", "robot_description")
    srdf = get_param("move_group", "robot_description_semantic")

    t, q, k_close = res["t"], res["q"], res["k_close"]
    reach_t, reach_q = t[:k_close + 1], q[:k_close + 1]
    names = JOINTS + ["gripper_finger_joint"]
    traj = JointTrajectory(joint_names=names)
    def add_point(tt, qq, finger):
        pt = JointTrajectoryPoint(positions=[float(v) for v in qq] + [float(finger)])
        pt.time_from_start = Duration(sec=int(tt), nanosec=int((tt % 1.0) * 1e9))
        traj.points.append(pt)
    for tt, qq in zip(reach_t, reach_q):                      # the reach
        add_point(tt, qq, FINGER_OPEN)
    t0 = reach_t[-1]
    for k in range(1, 11):                                    # close on the beaker, hold, open
        add_point(t0 + 0.1 * k, reach_q[-1], FINGER_OPEN + (FINGER_ON_BEAKER - FINGER_OPEN) * k / 10.0)
    add_point(t0 + 2.0, reach_q[-1], FINGER_ON_BEAKER)
    for k in range(1, 11):
        add_point(t0 + 2.0 + 0.1 * k, reach_q[-1], FINGER_ON_BEAKER + (FINGER_OPEN - FINGER_ON_BEAKER) * k / 10.0)
    t1 = t0 + 3.0
    for tt, qq in zip(reach_t[::-1], reach_q[::-1]):          # the back-off: the reach backwards
        add_point(t1 + (t0 - tt), qq, FINGER_OPEN)

    start = RobotState(joint_state=JointState(name=names, position=[float(v) for v in q[0]] + [FINGER_OPEN]))
    cam = AttachedCollisionObject(link_name="wrist3_link")
    cam.object.id = "d435_ring_mount"
    cam.object.header.frame_id = "wrist3_link"
    cam.object.operation = CollisionObject.ADD
    half = math.radians(az) / 2.0
    for name, centre, size in boxes_w3:
        cam.object.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size]))
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in centre)
        p.orientation.z, p.orientation.w = math.sin(half), math.cos(half)
        cam.object.primitive_poses.append(p)
    cam.touch_links = ["wrist3_link", "wrist2_link", "gripper_base_link"]
    start.attached_collision_objects.append(cam)
    start.is_diff = False
    disp = DisplayTrajectory(trajectory_start=start, trajectory=[RobotTrajectory(joint_trajectory=traj)])

    # the cell, where the plan's layout puts it
    meta, env = res["meta"], res["env"]
    lay = meta["layout_the_trajectory_assumes"]
    bench = float(env.get("SDL_TABLE_Z_M", "-0.013"))
    stamp = node.get_clock().now().to_msg()
    markers = [Marker(action=Marker.DELETEALL)]
    def mk(kind, ns, xyz, dims, yaw, rgba, text=None):
        m = Marker()
        m.header.frame_id, m.header.stamp = "base_link", stamp
        m.ns, m.id, m.type, m.action = ns, len(markers), kind, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in xyz)
        h = math.radians(yaw) / 2.0
        m.pose.orientation.z, m.pose.orientation.w = math.sin(h), math.cos(h)
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in dims)
        m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))
        if text:
            m.text = text
        markers.append(m)
        return m
    mk(Marker.CUBE, "bench", ((BENCH_X[0] + BENCH_X[1]) / 2, 0.0, bench - 0.005),
       (BENCH_X[1] - BENCH_X[0], BENCH_Y[1] - BENCH_Y[0], 0.01), 0.0, (0.85, 0.82, 0.75, 0.5))
    riser_h = lay["riser"]["dims"][2] if "riser" in lay else 0.0
    scale_h = lay["scale"]["dims"][2] if "scale" in lay else 0.0
    for key in ("riser", "scale"):
        if key in lay:
            d = lay[key]["dims"]
            mk(Marker.CUBE, "furniture", (lay[key]["xy"][0], lay[key]["xy"][1], bench + d[2] / 2), d,
               lay[key].get("yaw_deg", 0.0), (0.6, 0.6, 0.65, 0.6))
    for item in (env.get("SDL_RACK_BOXES") or "").split(";"):
        if ":" in item:
            name, vals = item.split(":")
            x, y, z, dx, dy, dz = (float(v) for v in vals.split(","))
            mk(Marker.CUBE, "racks", (x, y, z), (dx, dy, dz), 0.0, (0.55, 0.55, 0.85, 0.6))
    colours = {"beaker": (0.85, 0.2, 0.2, 0.8), "beaker2": (0.2, 0.7, 0.3, 0.8), "beaker3": (0.2, 0.45, 0.9, 0.8)}
    labels = {"beaker": "D", "beaker2": "E", "beaker3": "O"}
    riser_xy = np.array(lay["riser"]["xy"]) if "riser" in lay else None
    riser_d = np.array(lay["riser"]["dims"]) if "riser" in lay else None
    for key in ("beaker", "beaker2", "beaker3"):
        if key not in lay:
            continue
        x, y = lay[key]["xy"]
        if key == "beaker2":
            z0 = bench + scale_h
        elif riser_d is not None and np.all(np.abs(np.array([x, y]) - riser_xy) <= riser_d[:2] / 2):
            z0 = bench + riser_h
        else:
            z0 = bench
        mk(Marker.CYLINDER, "beakers", (x, y, z0 + BEAKER_H / 2), (2 * BEAKER_R, 2 * BEAKER_R, BEAKER_H), 0.0,
           colours[key])
        mk(Marker.TEXT_VIEW_FACING, "labels", (x, y, z0 + BEAKER_H + 0.03), (0, 0, 0.03), 0.0, (1, 1, 1, 1),
           labels[key])
        tag = lay.get("tag_" + key)
        if tag:
            mk(Marker.CUBE, "tag plates", (tag["xy"][0], tag["xy"][1], z0 - 0.001), tag["dims"], tag["yaw_deg"],
               (0.95, 0.95, 0.95, 0.9))
    for name, c in side_cameras().items():
        mk(Marker.SPHERE, "side cameras (approx.)", c, (0.12, 0.12, 0.12), 0.0, (0.3, 0.3, 0.3, 0.6))
        mk(Marker.CYLINDER, "side cameras (approx.)", (c[0], c[1], (bench + c[2] - 0.06) / 2),
           (0.05, 0.05, c[2] - 0.06 - bench), 0.0, (0.3, 0.3, 0.3, 0.4))
        mk(Marker.TEXT_VIEW_FACING, "labels", (c[0], c[1], c[2] + 0.09), (0, 0, 0.03), 0.0, (1, 1, 1, 1), name)
    line = mk(Marker.LINE_STRIP, "camera path", (0, 0, 0), (0.004, 0, 0), 0.0, (1.0, 0.6, 0.0, 1.0))
    line.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in res["cam_track"]]
    pub_scene.publish(MarkerArray(markers=markers))
    pub_traj.publish(disp)

    params = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump({"/**": {"ros__parameters": {"robot_description": urdf, "robot_description_semantic": srdf}}},
                   params)
    params.close()
    proc = subprocess.Popen(["rviz2", "-d", os.path.join(HERE, "rviz", "preview.rviz"),
                             "--ros-args", "-r", "__node:=sdl_plan_preview_rviz", "--params-file", params.name])
    print("rviz: %s, path %.1f s looping (reach, close, open, back off); close rviz to stop" %
          (os.path.basename(csv_path), traj.points[-1].time_from_start.sec))
    try:
        k = 0
        while proc.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.5)
            k += 1
            if k % 40 == 0:          # every ~20 s, for a display added late
                pub_traj.publish(disp)
    except KeyboardInterrupt:
        proc.terminate()
    os.unlink(params.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plans", nargs="+", help="deliver/traj_realcell_seedN.csv")
    ap.add_argument("--full", action="store_true", help="the whole plan, not the grasp-only reach")
    ap.add_argument("--rviz", action="store_true", help="animate the first plan in rviz with the camera")
    ap.add_argument("--spout", type=float, default=None,
                    help="the bearing D's spout faces now, base_link degrees (+x 0, +y 90), read off the bench")
    ap.add_argument("--limit-margin", type=float, default=None,
                    help="judge the pour's reach with the joint limits less this [rad] (the controller: 0.01)")
    ap.add_argument("--drain", action="store_true",
                    help="a pour-all goal: hold the lip at drain.lip_height, as the controller does")
    ap.add_argument("--max-tilt", type=float, default=None,
                    help="try the pour's tilt up to this [deg] (default the liquid max_tilt, 69); "
                         "for a pour-all (--grams all) give 100, its drain.end_tilt")
    a = ap.parse_args()
    if a.drain:
        global DRAIN
        DRAIN = True
    if a.max_tilt:
        global MAX_TILT_OVERRIDE
        MAX_TILT_OVERRIDE = math.radians(a.max_tilt)
    if a.limit_margin is not None:
        global REACH_LIMIT_MARGIN
        REACH_LIMIT_MARGIN = a.limit_margin
    import pinocchio as pin
    import flange_path
    model = pin.buildModelFromXML(flange_path.urdf_from_xacro())
    data = model.createData()
    fid = model.getFrameId("wrist3_link")
    az = camera_azimuth_deg()
    pts_w3, boxes_w3 = mount_points(az)
    print("D435 ring mount at azimuth %.1f deg about the tool axis (wrist3 +x toward +y, hand-eye);"
          " the real AG-95's jaws close along wrist3 y (SDL_GRIPPER_YAW_DEG 90, 2026-12-06), across"
          " the camera, so a level side grasp puts the camera above or below the jaws." % az)
    results = []
    for p in a.plans:
        text, res = analyse(p, a.full, model, data, fid, pts_w3, az, a.spout)
        print(text)
        results.append((p, res))
    if a.rviz:
        rviz_preview(results[0][1], results[0][0], boxes_w3, az)


if __name__ == "__main__":
    main()
