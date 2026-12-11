"""REAL-CELL only: what sits between the FR5's tool flange and the AG-95.

The real cell's gripper is not bolted to the flange the way the shared fr5_ag95
model has it, which the paper's simulation uses unchanged:

* until 2026-12: an adapter flange (author, 2026-09-29: "about 1.5 cm");
* from 2026-12-02: the Magbot tool changer (master + slave) of round two, which
  puts the gripper 171.6 mm further out (scripts/real_cell/fr5_stage1.config.yaml
  has the touch-off it comes from).

SDL_GRIPPER_FLANGE_M (metres, default 0) moves the gripper out by that much
wherever the model is loaded -- here for cuRobo (URDF and collision spheres),
in isaacsim/scripts/standalone/task.py for the simulator -- and only when it
is set, which scripts/real_cell/record_transfer_real.sh does.

SDL_GRIPPER_FLANGE_RADIUS_M (metres, default 0) says the stack is a body in its
own right, wider than a thin adapter: the gap between the flange face and the
gripper is then filled with spheres covering a cylinder of that radius. Those
spheres and the gripper body's go on gripper_base_link rather than wrist3_link,
because the shared config ignores wrist3_link against forearm_link, and a
37 cm tool reaches the forearm (in MoveIt's model of the same tool, the
forearm was the commonest contact over random states). Unset, a thin adapter
is assumed and the nearest body sphere is only kept where it was.

SDL_WRIST_CAMERA_MOUNT_DEG (degrees, unset = none) says the D435 wrist mount
(hardware/fr5_d435_mount) is clamped between the flange and the stack, with its
camera arm at that azimuth about the flange axis (from wrist3_link +x towards
+y; 90 = +y, as on 2026-09-22). Its 4 mm ring moves the gripper out by that much
more, and its arm, stalk and camera get spheres of their own, on STACK_LINK with
the stack's (so it needs a radius). The boxes are the core description's
(cho_description_fr5 fr5_macro.xacro, cho_bringup_fr5 launch_utils); keep the
three in step.

SDL_GRIPPER_YAW_DEG (degrees, default 0) turns the gripper about the tool axis
on the stack, from tool0 +x towards +y. The shared model closes the AG-95's jaws
along wrist3_link x; on the Magbot the real jaws close along wrist3_link y
(2026-12-06: a replayed grasp closed vertically where the plan's were level, and
the author's photo shows the jaws across the wrist camera, which the hand-eye
calibration puts at wrist3 -x), so the real cell sets 90. The jaws are the same
at +90 and -90. Only the gripper turns: the stack's cylinder is round, and the
wrist camera mount is bolted to the flange.

The shared files are never edited: a patched copy is written beside each,
named for the offset.
"""

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

ENV = "SDL_GRIPPER_FLANGE_M"
RADIUS_ENV = "SDL_GRIPPER_FLANGE_RADIUS_M"
CAMERA_ENV = "SDL_WRIST_CAMERA_MOUNT_DEG"
YAW_ENV = "SDL_GRIPPER_YAW_DEG"
#: The stack's MEASURED envelope, replacing the radius' cylinder: "xmin,xmax,ymin,ymax,zlen"
#: metres in wrist3_link, x and y about the flange axis and z from the flange face out to
#: zlen. The author measured (2026-12-08), within 0.15 of the flange, in axes of their own:
#: +x 0.06, -x 0.09 (cables), +y 0.03, -y 0.08 (camera mount); past that only the AG-95.
#: Those axes are turned 90 deg from the model's wrist3_link: the camera is at wrist3 -x
#: (hand-eye, azimuth 179 deg, camera_extrinsics.yaml), and the author confirmed it the
#: same day in RViz (tool pointing down, the camera on the world +y side, where wrist3 -x
#: was). So their y is wrist3 x and their x is wrist3 -y (right-handed; it also keeps the
#: D435 body's 65 mm reach on wrist3 +y inside the 0.09 cable side), and in wrist3_link
#: the stack is x -0.08..+0.03, y -0.06..+0.09. Unset = cylinder.
BOX_ENV = "SDL_GRIPPER_STACK_BOX_M"
#: The AG-95's MEASURED envelope past the stack's: "xmin,xmax,ymin,ymax,z0,z1" metres,
#: wrist3_link, z from the flange face. The author's numbers past 0.15, x +-0.05 and y +-0.03
#: in their axes, are x +-0.03, y +-0.05 in wrist3_link (the long side along the jaws, which
#: close along wrist3 y). z1 0.236 makes the spheres stop where the shared model's body
#: spheres do (0.103 + 0.144 = 0.247 from the flange); the fingers ride their own links out
#: to the ~0.30 tip. Replaces the body spheres (r 0.058). Unset = those.
BODY_BOX_ENV = "SDL_GRIPPER_BODY_BOX_M"
#: The cell (x, y, z) an envelope is cut into, one sphere each, only round its sides and
#: its two ends (the inside never meets anything first). A sphere overhangs its cell's
#: face centre by r - cell/2: the long x cell keeps that to ~5 mm on the x faces, which
#: face up and down in a level side grasp (wrist3 +x is world -z there); y and z take more.
BOX_CELL_M = (0.05, 0.022, 0.025)
#: The D435 wrist mount's ring, under the stack (ring_t in fr5_d435_mount.scad).
CAMERA_SPACER_M = 0.004
#: Its boxes in its own frame, metres (+z down the tool axis from the flange
#: face, +x along the camera arm): arm, stalk, camera in its cradle; each 2 mm
#: larger all round than mount_ir.stl and the camera body the .scad places.
CAMERA_MOUNT_BOXES = (
    ((0.048, -0.047, -0.002), (0.074, 0.047, 0.012)),
    ((0.059, -0.042, 0.008), (0.074, 0.037, 0.107)),
    ((0.034, -0.069, 0.103), (0.074, 0.034, 0.138)),
)
#: The largest cell a box is cut into, one sphere each.
CAMERA_CELL_M = 0.025
#: The joint that carries the gripper on the tool flange (tool0 -> gripper_base_link).
GRIPPER_JOINT = "gripper_base_joint"
#: The link that carries the stack and the gripper body when a radius is set.
STACK_LINK = "gripper_base_link"
#: The FR5 tool flange face in wrist3_link, where the gripper's spheres begin.
FLANGE_FACE_Z = 0.100
#: Longer than any stack this cell will see (the Magbot is 0.17); a value typed
#: in millimetres is refused.
MAX_FLANGE_M = 0.25
MAX_RADIUS_M = 0.15
#: What the stack is never checked against: the wrist it is bolted to, the
#: gripper it carries, and what the gripper holds -- wrist3_link's own list.
STACK_IGNORE = ["wrist1_link", "wrist2_link", "wrist3_link",
                "gripper_finger1_finger_tip_link", "gripper_finger2_finger_tip_link",
                "gripper_finger1_finger_link", "gripper_finger2_finger_link", "attached_object"]


def _metres(env, limit, what):
    raw = os.environ.get(env, "").strip()
    if not raw:
        return 0.0
    value = float(raw)
    if not 0.0 <= value <= limit:
        raise ValueError("%s=%r: the %s is metres, 0..%.2f" % (env, raw, what, limit))
    return value


def flange_m():
    """The stack's length from SDL_GRIPPER_FLANGE_M, or 0."""
    return _metres(ENV, MAX_FLANGE_M, "flange")


def flange_radius_m():
    """The stack's radius from SDL_GRIPPER_FLANGE_RADIUS_M, or 0 for a thin adapter."""
    radius = _metres(RADIUS_ENV, MAX_RADIUS_M, "flange radius")
    if radius > 0.0 and flange_m() == 0.0:
        raise ValueError("%s is set but %s is not: a radius needs a length" % (RADIUS_ENV, ENV))
    return radius


def _box_env(env, fields):
    """A measured envelope from *env* ("xmin,xmax,ymin,ymax,..."), or None when unset."""
    raw = os.environ.get(env, "").strip()
    if not raw:
        return None
    v = [float(x) for x in raw.split(",")]
    if len(v) != len(fields.split(",")):
        raise ValueError("%s=%r: give %s in metres" % (env, raw, fields))
    xmin, xmax, ymin, ymax = v[:4]
    if not (xmin < 0.0 < xmax and ymin < 0.0 < ymax) or max(abs(xmin), xmax, abs(ymin), ymax) > MAX_RADIUS_M:
        raise ValueError("%s=%r: the box has to enclose the flange axis, sides within %.2f m"
                         % (env, raw, MAX_RADIUS_M))
    return tuple(v)


def stack_box_m():
    """SDL_GRIPPER_STACK_BOX_M as (xmin, xmax, ymin, ymax, zlen), or None."""
    v = _box_env(BOX_ENV, "xmin,xmax,ymin,ymax,zlen")
    if v is not None and not 0.0 < v[4] <= MAX_FLANGE_M:
        raise ValueError("%s: zlen is metres, 0..%.2f" % (BOX_ENV, MAX_FLANGE_M))
    return v


def body_box_m():
    """SDL_GRIPPER_BODY_BOX_M as (xmin, xmax, ymin, ymax, z0, z1), or None."""
    v = _box_env(BODY_BOX_ENV, "xmin,xmax,ymin,ymax,z0,z1")
    if v is not None and not 0.0 <= v[4] < v[5] <= 0.5:
        raise ValueError("%s: z0 < z1, metres from the flange face, up to 0.5" % BODY_BOX_ENV)
    return v


def shell_spheres(lo, hi, cell=BOX_CELL_M):
    """Spheres over the box lo..hi's cells on its x/y sides and its two z ends."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    cell = np.broadcast_to(np.asarray(cell, float), 3)
    n = np.maximum(1, np.ceil((hi - lo) / cell - 1e-9)).astype(int)
    step = (hi - lo) / n
    r = 0.5 * float(np.linalg.norm(step))
    return [(lo + step * (np.array([i, j, k]) + 0.5), r)
            for i in range(n[0]) for j in range(n[1]) for k in range(n[2])
            if i in (0, n[0] - 1) or j in (0, n[1] - 1) or k in (0, n[2] - 1)]


def camera_mount_deg():
    """The wrist camera mount's azimuth from SDL_WRIST_CAMERA_MOUNT_DEG, or None without one."""
    raw = os.environ.get(CAMERA_ENV, "").strip()
    if not raw:
        return None
    value = float(raw)
    if not -360.0 <= value <= 360.0:
        raise ValueError("%s=%r: the azimuth is degrees" % (CAMERA_ENV, raw))
    if flange_radius_m() == 0.0:
        raise ValueError("%s is set but %s is not: the mount's spheres ride the stack's link"
                         % (CAMERA_ENV, RADIUS_ENV))
    return value


def gripper_yaw_deg():
    """The gripper's turn about the tool axis from SDL_GRIPPER_YAW_DEG, or 0."""
    raw = os.environ.get(YAW_ENV, "").strip()
    if not raw:
        return 0.0
    value = float(raw)
    if not -360.0 <= value <= 360.0:
        raise ValueError("%s=%r: the turn is degrees" % (YAW_ENV, raw))
    return value


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _tag(flange, radius=0.0, camera=None, yaw=0.0, box=None, body=None):
    tag = "flange_%gmm" % round(flange * 1e3, 3)
    tag += "_r%gmm" % round(radius * 1e3, 3) if radius > 0.0 and box is None else ""
    tag += ("_box" + "_".join("%g" % round(v * 1e3, 1) for v in box)) if box is not None else ""
    tag += ("_body" + "_".join("%g" % round(v * 1e3, 1) for v in body)) if body is not None else ""
    tag += "_yaw%gdeg" % round(yaw, 3) if yaw else ""
    return tag + ("_cam%gdeg" % round(camera, 3) if camera is not None else "")


def box_spheres(lo, hi, cell=CAMERA_CELL_M):
    """Spheres covering the box lo..hi: one per cell, radius half the cell's diagonal."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.maximum(1, np.ceil((hi - lo) / cell - 1e-9)).astype(int)
    step = (hi - lo) / n
    r = 0.5 * float(np.linalg.norm(step))
    return [(lo + step * (np.array([i, j, k]) + 0.5), r)
            for i in range(n[0]) for j in range(n[1]) for k in range(n[2])]


def camera_spheres(camera_deg, R, t):
    """The wrist camera mount's spheres, in a link at (R, t) in wrist3_link.

    The mount is bolted to the flange face (wrist3_link z = FLANGE_FACE_Z) and
    turned about its axis by *camera_deg*; (R, t) is where the link that
    carries the spheres sits in wrist3_link, gripper offset included.
    """
    a = math.radians(camera_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    out = []
    for lo, hi in CAMERA_MOUNT_BOXES:
        for c, r in box_spheres(lo, hi):
            in_wrist3 = Rz @ c + np.array([0.0, 0.0, FLANGE_FACE_Z])
            out.append({"center": [round(float(v), 6) for v in R.T @ (in_wrist3 - t)], "radius": round(r, 6)})
    return out


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def pose_in(urdf, link, ancestor):
    """(R, t) of *link* in *ancestor*, composed along the fixed joints between them."""
    parent_of = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        parent_of[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("type"),
                                                  _rpy(*rpy), np.array(xyz))
    R, t = np.eye(3), np.zeros(3)
    while link != ancestor:
        parent, kind, Rj, tj = parent_of[link]
        if kind != "fixed":
            raise ValueError("%s: %s -> %s crosses a moving joint" % (urdf, ancestor, link))
        R, t = Rj @ R, Rj @ t + tj
        link = parent
    return R, t


def patched_urdf(src, flange, radius=0.0, camera=None, yaw=0.0):
    """A copy of *src* with the gripper moved *flange* metres out along the tool axis.

    With the wrist camera mount (*camera*, its azimuth) the gripper goes out by
    its ring as well. *yaw* (degrees) turns it about the tool axis. Written
    beside *src*, so package:// and relative mesh paths resolve as before.
    """
    src = Path(src)
    tree = ET.parse(src)
    joints = [j for j in tree.getroot().findall("joint") if j.get("name") == GRIPPER_JOINT]
    if len(joints) != 1:
        raise ValueError("%s: expected one joint %r" % (src, GRIPPER_JOINT))
    origin = joints[0].find("origin")
    if origin is None:
        origin = ET.SubElement(joints[0], "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    x, y, z = (float(v) for v in origin.get("xyz", "0 0 0").split())
    # tool0's z is the tool axis (the chain wrist3 -> flange -> tool0 turns and
    # turns back), so the gripper goes out along the joint's own z.
    origin.set("xyz", "%r %r %r" % (x, y, z + _stack_length(flange, camera)))
    if yaw:
        r, p, y0 = (float(v) for v in origin.get("rpy", "0 0 0").split())
        if abs(r) > 1e-9 or abs(p) > 1e-9:
            raise ValueError("%s: %s already tilts the gripper (rpy %g %g); a turn about the tool axis "
                             "is only added to a level joint" % (src, GRIPPER_JOINT, r, p))
        # tool0's z is the tool axis, and the joint is level, so the turn is its yaw.
        origin.set("rpy", "0 0 %r" % (y0 + math.radians(yaw)))
    dst = src.with_name("%s.%s%s" % (src.stem, _tag(flange, radius, camera, yaw), src.suffix))
    tree.write(dst)
    return dst


def _stack_length(flange, camera):
    """Flange face to the gripper: the stack, and the camera mount's ring under it if there is one."""
    return flange + (CAMERA_SPACER_M if camera is not None else 0.0)


def stack_spheres(length, radius):
    """Spheres on the axis that cover a cylinder from z = -length to 0, in STACK_LINK.

    Centres one radius apart cover the full radius wherever they meet, with
    sphere radius sqrt(r^2 + (r/2)^2) = 1.118 r; the end spheres overhang both
    faces, into the wrist (ignored) and into the gripper body (same link).
    """
    step = radius
    count = max(1, math.ceil(length / step - 1e-9))
    r = math.hypot(radius, step / 2.0)
    return [{"center": [0.0, 0.0, round(-length + step / 2.0 + k * step, 6)], "radius": round(r, 6)}
            for k in range(count)]


def patched_spheres(src, flange, radius=0.0, urdf=None, camera=None, yaw=0.0, box=None, body_box=None):
    """A copy of the sphere table *src* with the gripper's body spheres moved out.

    The gripper body is covered by wrist3_link spheres past the flange face.
    Without a radius they move out by *flange* and the nearest one is also kept
    where it was, so a thin adapter stays covered. With one, the body spheres
    and stack_spheres() go to STACK_LINK, expressed there through *urdf* (the
    unpatched model, whose gripper_base_link the body spheres were placed
    against), and the patched joint carries them out. The finger links' spheres
    ride their own links, which the URDF joint moves. *camera* (an azimuth, with
    a radius only) adds the wrist camera mount's ring to the stack and its
    spheres to STACK_LINK, placed against the flange rather than the gripper.
    *yaw* turns the gripper's body spheres with it about the tool axis; the
    stack's spheres are on the axis, and the camera mount's stay with the flange.
    """
    src = Path(src)
    table = yaml.safe_load(open(src))
    spheres = table["collision_spheres"]["wrist3_link"]
    past = [s for s in spheres if s["center"][2] >= FLANGE_FACE_Z]
    if not past:
        raise ValueError("%s: no wrist3_link sphere past the flange face" % src)
    before = [s for s in spheres if s["center"][2] < FLANGE_FACE_Z]
    if camera is not None and radius <= 0.0:
        raise ValueError("the wrist camera mount needs the stack's radius (its spheres ride %s)" % STACK_LINK)
    if radius > 0.0:
        if STACK_LINK in table["collision_spheres"]:
            raise ValueError("%s already has %s spheres" % (src, STACK_LINK))
        R, t = pose_in(urdf, STACK_LINK, "wrist3_link")
        body = [dict(s, center=[round(float(v), 6) for v in R.T @ (np.array(s["center"]) - t)])
                for s in past]
        length = _stack_length(flange, camera)
        mount = []
        if camera is not None:
            # Where the patched joint puts STACK_LINK: out along the tool axis
            # (tool0's z, which is wrist3_link's) by the whole stack.
            # The patched joint also turns STACK_LINK by *yaw* about the tool
            # axis; the mount does not turn with it.
            mount = camera_spheres(camera, R @ _rz(yaw), t + np.array([0.0, 0.0, length]))
        # A measured envelope is given in wrist3_link from the flange face; it is carried
        # into STACK_LINK where the patched joint puts it (out by the stack, turned by yaw).
        Rs, ts = R @ _rz(yaw), t + np.array([0.0, 0.0, length])

        def in_stack_link(lo, hi):
            return [{"center": [round(float(v), 6) for v in Rs.T @ (c - ts)], "radius": round(r, 6)}
                    for c, r in shell_spheres(lo, hi)]

        if box is None:
            stack = stack_spheres(length, radius)
        else:
            xmin, xmax, ymin, ymax, zlen = box
            stack = in_stack_link((xmin, ymin, FLANGE_FACE_Z), (xmax, ymax, FLANGE_FACE_Z + zlen))
        if body_box is not None:
            xmin, xmax, ymin, ymax, z0, z1 = body_box
            body = in_stack_link((xmin, ymin, FLANGE_FACE_Z + z0), (xmax, ymax, FLANGE_FACE_Z + z1))
        table["collision_spheres"]["wrist3_link"] = before
        table["collision_spheres"][STACK_LINK] = stack + body + mount
    else:
        keep = min(past, key=lambda s: s["center"][2])
        Rz = _rz(yaw)
        moved = [dict(s, center=[round(float(v), 6) for v in
                                 Rz @ np.array([s["center"][0], s["center"][1], s["center"][2] + flange])])
                 for s in past]
        table["collision_spheres"]["wrist3_link"] = before + [dict(keep)] + moved
    dst = src.with_name("%s.%s%s" % (src.stem, _tag(flange, radius, camera, yaw, box, body_box), src.suffix))
    with open(dst, "w") as f:
        yaml.safe_dump(table, f, sort_keys=False)
    return dst


def apply_to_curobo_cfg(cfg):
    """Point a cuRobo robot config at flange-patched copies, when a flange is set."""
    flange, radius, yaw = flange_m(), flange_radius_m(), gripper_yaw_deg()
    if flange == 0.0:
        if os.environ.get(CAMERA_ENV, "").strip():
            raise ValueError("%s is set but %s is not: the mount is modelled under the stack" % (CAMERA_ENV, ENV))
        if yaw:
            raise ValueError("%s is set but %s is not: the turn is applied on the stack" % (YAW_ENV, ENV))
        return cfg
    camera = camera_mount_deg()
    kin = cfg["robot_cfg"]["kinematics"]
    urdf = Path(kin["external_asset_path"]) / kin["urdf_path"]
    spheres = Path(kin["external_robot_configs_path"]) / kin["collision_spheres"]
    box, body_box = stack_box_m(), body_box_m()
    for env, value in ((BOX_ENV, box), (BODY_BOX_ENV, body_box)):
        if value is not None and radius <= 0.0:
            raise ValueError("%s needs %s set as well (the spheres ride %s)" % (env, RADIUS_ENV, STACK_LINK))
    kin["collision_spheres"] = str(
        patched_spheres(spheres, flange, radius, urdf, camera, yaw, box, body_box)
        .relative_to(kin["external_robot_configs_path"]))
    kin["urdf_path"] = str(patched_urdf(urdf, flange, radius, camera, yaw).relative_to(kin["external_asset_path"]))
    if radius > 0.0:
        # Checked against the arm like any link, the wrist and the gripper aside.
        # No self-collision buffer of its own: the spheres already over-cover the
        # cylinder, and the radius is the stack's farthest point.
        kin["collision_link_names"] = list(kin["collision_link_names"]) + [STACK_LINK]
        kin["self_collision_ignore"] = dict(kin["self_collision_ignore"], **{STACK_LINK: list(STACK_IGNORE)})
        kin["self_collision_buffer"] = dict(kin["self_collision_buffer"], **{STACK_LINK: 0.0})
    print("[cutamp] %s=%g%s%s%s: gripper %g mm out on its %s%s%s (%s, %s)"
          % (ENV, flange, (", %s=%g" % (RADIUS_ENV, radius)) if radius else "",
             (", %s=%g" % (CAMERA_ENV, camera)) if camera is not None else "",
             (", %s=%g" % (YAW_ENV, yaw)) if yaw else "",
             _stack_length(flange, camera) * 1e3,
             ((("tool changer, measured box %s mm" % "/".join("%g" % round(v * 1e3, 1) for v in box)) if box
               else ("tool changer, r %g mm" % (radius * 1e3)))
              + ((", AG-95 measured box %s mm" % "/".join("%g" % round(v * 1e3, 1) for v in body_box))
                 if body_box else "")) if radius else "adapter flange",
             (" and the D435 wrist mount's 4 mm ring, its camera at %g deg" % camera) if camera is not None else "",
             (", turned %g deg about the tool axis" % yaw) if yaw else "",
             kin["urdf_path"], kin["collision_spheres"]))
    return cfg
