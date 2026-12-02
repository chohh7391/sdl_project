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


def _tag(flange, radius=0.0):
    tag = "flange_%gmm" % round(flange * 1e3, 3)
    return tag + ("_r%gmm" % round(radius * 1e3, 3) if radius > 0.0 else "")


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


def patched_urdf(src, flange, radius=0.0):
    """A copy of *src* with the gripper moved *flange* metres out along the tool axis.

    Written beside *src*, so package:// and relative mesh paths resolve as before.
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
    origin.set("xyz", "%r %r %r" % (x, y, z + flange))
    dst = src.with_name("%s.%s%s" % (src.stem, _tag(flange, radius), src.suffix))
    tree.write(dst)
    return dst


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


def patched_spheres(src, flange, radius=0.0, urdf=None):
    """A copy of the sphere table *src* with the gripper's body spheres moved out.

    The gripper body is covered by wrist3_link spheres past the flange face.
    Without a radius they move out by *flange* and the nearest one is also kept
    where it was, so a thin adapter stays covered. With one, the body spheres
    and stack_spheres() go to STACK_LINK, expressed there through *urdf* (the
    unpatched model, whose gripper_base_link the body spheres were placed
    against), and the patched joint carries them out. The finger links' spheres
    ride their own links, which the URDF joint moves.
    """
    src = Path(src)
    table = yaml.safe_load(open(src))
    spheres = table["collision_spheres"]["wrist3_link"]
    past = [s for s in spheres if s["center"][2] >= FLANGE_FACE_Z]
    if not past:
        raise ValueError("%s: no wrist3_link sphere past the flange face" % src)
    before = [s for s in spheres if s["center"][2] < FLANGE_FACE_Z]
    if radius > 0.0:
        if STACK_LINK in table["collision_spheres"]:
            raise ValueError("%s already has %s spheres" % (src, STACK_LINK))
        R, t = pose_in(urdf, STACK_LINK, "wrist3_link")
        body = [dict(s, center=[round(float(v), 6) for v in R.T @ (np.array(s["center"]) - t)])
                for s in past]
        table["collision_spheres"]["wrist3_link"] = before
        table["collision_spheres"][STACK_LINK] = stack_spheres(flange, radius) + body
    else:
        keep = min(past, key=lambda s: s["center"][2])
        moved = [dict(s, center=[s["center"][0], s["center"][1], s["center"][2] + flange])
                 for s in past]
        table["collision_spheres"]["wrist3_link"] = before + [dict(keep)] + moved
    dst = src.with_name("%s.%s%s" % (src.stem, _tag(flange, radius), src.suffix))
    with open(dst, "w") as f:
        yaml.safe_dump(table, f, sort_keys=False)
    return dst


def apply_to_curobo_cfg(cfg):
    """Point a cuRobo robot config at flange-patched copies, when a flange is set."""
    flange, radius = flange_m(), flange_radius_m()
    if flange == 0.0:
        return cfg
    kin = cfg["robot_cfg"]["kinematics"]
    urdf = Path(kin["external_asset_path"]) / kin["urdf_path"]
    spheres = Path(kin["external_robot_configs_path"]) / kin["collision_spheres"]
    kin["collision_spheres"] = str(
        patched_spheres(spheres, flange, radius, urdf).relative_to(kin["external_robot_configs_path"]))
    kin["urdf_path"] = str(patched_urdf(urdf, flange, radius).relative_to(kin["external_asset_path"]))
    if radius > 0.0:
        # Checked against the arm like any link, the wrist and the gripper aside.
        # No self-collision buffer of its own: the spheres already over-cover the
        # cylinder, and the radius is the stack's farthest point.
        kin["collision_link_names"] = list(kin["collision_link_names"]) + [STACK_LINK]
        kin["self_collision_ignore"] = dict(kin["self_collision_ignore"], **{STACK_LINK: list(STACK_IGNORE)})
        kin["self_collision_buffer"] = dict(kin["self_collision_buffer"], **{STACK_LINK: 0.0})
    print("[cutamp] %s=%g%s: gripper %g mm out on its %s (%s, %s)"
          % (ENV, flange, (", %s=%g" % (RADIUS_ENV, radius)) if radius else "", flange * 1e3,
             ("tool changer, r %g mm" % (radius * 1e3)) if radius else "adapter flange",
             kin["urdf_path"], kin["collision_spheres"]))
    return cfg
