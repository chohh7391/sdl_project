"""Constants shared by the environment definitions.

Kept in their own module so both `envs.utils` (which applies them) and the
individual environments (which have to compensate for them) can import them
without a circular import.
"""

# Every movable's pose is raised by this much in the PLANNER's world relative to
# the simulator, so that an object resting exactly on a surface does not start
# out flagged as in contact with it (see `TAMPEnvManager.update_entities`).
#
# The consequence, which every placement surface has to account for, is that the
# planner's world is NOT the simulator's world: a vessel whose planner-side
# bottom sits on a surface is PLANNER_Z_LIFT above that surface in reality.
PLANNER_Z_LIFT = 0.01  # [m]

# Wall thickness of the hollow vessel collider in the simulator
# (isaacsim Task.FLASK_WALL_M). The planner still models the vessel as a solid
# Cuboid of the OUTER dims, so this is only needed where a placement has to
# clear the vessel's opening rather than its outside.
VESSEL_WALL_M = 0.003  # [m]

# Radius of the surface collision spheres cuTAMP fits to every object
# (TAMPWorld coll_sphere_radius). A placement's in-xy constraint compares the
# object's SPHERE CENTRES against the surface AABB inset by each sphere's own
# radius, and those centres sit on the object's surface, so the object's centre
# may be offset from a region's centre by at most
#     region_dims/2 - COLL_SPHERE_RADIUS_M - object_dims/2
# (in the worst case, a region whose yaw is axis-aligned; a yawed region's AABB
# is larger and only adds slack). Sizing a region from a wanted allowance is
# therefore  region_dims = object_dims + 2 * (allowance + COLL_SPHERE_RADIUS_M).
COLL_SPHERE_RADIUS_M = 0.005  # [m]


def region_dims_for(object_dims_xy, allowance):
    """Region xy side length that lets an object's centre sit within `allowance`
    of the region centre (see COLL_SPHERE_RADIUS_M)."""
    return float(object_dims_xy) + 2.0 * (float(allowance) + COLL_SPHERE_RADIUS_M)


# --- vessel geometry -------------------------------------------------------
# The simulated glassware was authored before the real vessels were bought, and
# replaying a recorded trajectory on the robot exposed the mismatch. Both sets
# live here so a run can state which one it used: every measurement in the
# revision so far used "legacy", and "real" is the glassware actually on the
# bench.
#
#   beaker   purchased: 60 mm outer diameter, 72 mm tall, 100 mL
#   flask    purchased: 160 mm tall, 38 mm mouth outer diameter, 300 mL
#
# The flask's BODY diameter was not among the measurements taken, so 87 mm is
# used -- the base diameter of a standard 300 mL Erlenmeyer, consistent with the
# 160 mm height that was measured. Correct FLASK_BODY_DIA_M if the real flask
# differs; nothing else needs to change.
#
# cuTAMP plans every object as a cuboid, so a conical flask is modelled by its
# widest part. That is conservative for collision -- the planner keeps the arm
# clear of the whole body -- but it does NOT describe the opening, which is the
# 38 mm mouth. Anything that has to reach INTO the flask uses FLASK_MOUTH_DIA_M.
import os as _os

FLASK_BODY_DIA_M = 0.087
FLASK_MOUTH_DIA_M = 0.038

_GLASSWARE = {
    "legacy": {
        "beaker": [0.05, 0.05, 0.135],
        "flask": [0.07, 0.07, 0.12],
        "flask_mouth_dia": 0.064,   # the hollow box's clear opening
    },
    "real": {
        # The beaker MEASURES 50 x 50 x 70 mm (author, 2026-09-23); re-measured
        # 2026-12-04 at 54 mm across the body (60 at the rim band), so the
        # planner takes 54 (author). It is
        # modelled 10 mm SHORTER than that on purpose: its upper part tapers, so
        # the parallel fingers need to close below the taper, and the sampler
        # draws the pinch height from the modelled body. Shortening the model
        # moves the whole feasible band down the real vessel rather than biasing
        # within it, which is what SDL_GRASP_H_FRAC does.
        #
        # Earlier values here were 72 mm (from the purchase note) and 90 mm
        # (a mis-measurement); both are superseded.
        "beaker": [0.054, 0.054, 0.060],
        "flask": [FLASK_BODY_DIA_M, FLASK_BODY_DIA_M, 0.160],
        "flask_mouth_dia": FLASK_MOUTH_DIA_M,
    },
}

# A second beaker of the same kind, used as the pour TARGET on the real cell in
# place of the flask (SDL_TARGET_VESSEL=beaker2). It is modelled at the height it
# MEASURES, not shortened like the source beaker: the source is shortened only to
# move the grasp band below its taper, whereas the target is never grasped and its
# rim is what the pour clearance is measured from -- a model 10 mm short would put
# the lip 10 mm closer to the real rim than planned. Its clear opening is the
# outer width less the simulator's hollow-collider walls.
_GLASSWARE["legacy"]["beaker2"] = list(_GLASSWARE["legacy"]["beaker"])
_GLASSWARE["legacy"]["beaker2_mouth_dia"] = _GLASSWARE["legacy"]["beaker"][0] - 2 * VESSEL_WALL_M
_GLASSWARE["real"]["beaker2"] = [0.054, 0.054, 0.070]
_GLASSWARE["real"]["beaker2_mouth_dia"] = 0.054 - 2 * VESSEL_WALL_M

# Round two's third beaker (Access-2026-51865: beakers A, B, C = beaker1/2/3 on
# tags 0/1/2). In the transfer it is neither poured from nor into: an OBSTACLE,
# standing where perception put it, on the riser bar or on the bench. Same kind
# of beaker as beaker2, modelled at its measured height for the same reason.
_GLASSWARE["legacy"]["beaker3"] = list(_GLASSWARE["legacy"]["beaker2"])
_GLASSWARE["real"]["beaker3"] = [0.054, 0.054, 0.070]

#: Beakers the two-beaker scene can carry as obstacles besides its two vessels.
OBSTACLE_BEAKERS = ("beaker3",)


def obstacle_beakers():
    """The obstacle beakers this run places: those SDL_LAYOUT_XY names.

    Only the two-beaker cell (SDL_TARGET_VESSEL=beaker2) has them, and each
    stands only where perception measured it -- there is no default place for an
    obstacle, so a run that does not name one has none.
    """
    if target_vessel() != "beaker2":
        return ()
    named = {item.split(":", 1)[0].strip()
             for item in _os.environ.get("SDL_LAYOUT_XY", "").split(";") if ":" in item}
    return tuple(n for n in OBSTACLE_BEAKERS if n in named)


def rack_boxes():
    """{name: (centre_xyz, dims_xyz)} of the tool racks, from SDL_RACK_BOXES.

    SDL_RACK_BOXES="rack_ag95:cx,cy,cz,dx,dy,dz;rack_stir:..." (base_link, m):
    each rack as one axis-aligned box that also covers the tool hanging in it,
    a static obstacle in the simulator and the planner alike. Unset, none.
    """
    out = {}
    for item in _os.environ.get("SDL_RACK_BOXES", "").split(";"):
        item = item.strip()
        if not item:
            continue
        try:
            name, vals = item.split(":", 1)
            nums = [float(v) for v in vals.split(",")]
        except ValueError:
            raise ValueError("SDL_RACK_BOXES entry %r is not name:cx,cy,cz,dx,dy,dz" % item)
        name = name.strip()
        if not name.startswith("rack_") or len(nums) != 6 or min(nums[3:]) <= 0.0:
            raise ValueError("SDL_RACK_BOXES entry %r: a rack_* name and cx,cy,cz,dx,dy,dz with dims > 0"
                             % item)
        out[name] = (nums[:3], nums[3:])
    return out

def extra_risers():
    """{name: (centre_xy, dims_xyz)} of round two's other risers, from SDL_RISERS.

    SDL_RISERS="riser_bar:cx,cy,dx,dy,h;riser_o:..." (base_link xy, m; h above
    the bench): boxes a beaker can stand on besides "riser", the one under the
    vessel the step picks up. Round two (Access-2026-51865) has D's box and an
    80 x 80 mm riser under every other beaker that is not on the scale, because
    the AG-95's level side grasp cannot reach a beaker on the bare bench. Each is
    a static obstacle in the simulator and the planner, standing on the bench
    (SDL_TABLE_Z_M), and a support: a beaker whose footprint lies on one stands
    on its top. Unset, none.
    """
    out = {}
    for item in _os.environ.get("SDL_RISERS", "").split(";"):
        item = item.strip()
        if not item:
            continue
        try:
            name, vals = item.split(":", 1)
            nums = [float(v) for v in vals.split(",")]
        except ValueError:
            raise ValueError("SDL_RISERS entry %r is not name:cx,cy,dx,dy,h" % item)
        name = name.strip()
        if not name.startswith("riser_") or len(nums) != 5 or min(nums[2:]) <= 0.0:
            raise ValueError("SDL_RISERS entry %r: a riser_* name and cx,cy,dx,dy,h with dims > 0"
                             % item)
        out[name] = (nums[:2], nums[2:])
    return out


def place_xy():
    """SDL_PLACE_XY="x,y": where the place_real step sets its vessel down, or None.

    The support there -- the scale pan or one of SDL_RISERS -- is found from the
    scene; the vessel's centre goes to this xy.
    """
    spec = _os.environ.get("SDL_PLACE_XY", "").strip()
    if not spec:
        return None
    try:
        x, y = (float(v) for v in spec.split(","))
    except ValueError:
        raise ValueError("SDL_PLACE_XY=%r is not x,y" % spec)
    return x, y


#: The vessels that can stand on the balance as the pour target.
TARGET_VESSELS = ("flask", "beaker2")


def target_vessel():
    """The pour target the scene stands on the balance: SDL_TARGET_VESSEL=flask
    (default, the scene every earlier run used) or beaker2."""
    name = _os.environ.get("SDL_TARGET_VESSEL", "flask").strip().lower() or "flask"
    if name not in TARGET_VESSELS:
        raise ValueError("SDL_TARGET_VESSEL=%r is not one of %s" % (name, TARGET_VESSELS))
    return name


def glassware_set():
    """Which glassware the run uses: SDL_GLASSWARE=legacy (default) or real."""
    name = _os.environ.get("SDL_GLASSWARE", "legacy").strip().lower()
    if name not in _GLASSWARE:
        raise ValueError(
            "SDL_GLASSWARE=%r is not one of %s" % (name, sorted(_GLASSWARE)))
    return name


def vessel_height_override(name):
    """Extra height added to a vessel, in metres, from SDL_<NAME>_EXTRA_H_M.

    Replaying a planned grasp on the real cell showed the fingers closing at the
    beaker's rim rather than around its body: measured over the eight recorded
    0-10 deg solves, the grasp frame closes 55.9-64.6 mm above the bench on a
    beaker only 72 mm tall, i.e. 7-16 mm below the rim. PLANNER_Z_LIFT raises
    every movable another 10 mm in the planner's world relative to the
    simulator's, so the commanded height sits that much higher again against the
    real object. Any calibration error on top of that closes the gripper in air.

    Raising the modelled vessel moves the sampled grasp band down the body in
    relative terms, so the grasp lands on the wall instead of the lip. It is an
    override rather than a new glassware set because it describes the RIG -- a
    vessel on a riser, or a taller vessel than the one first measured -- not a
    different purchase, and the real cell is where the number comes from.
    """
    key = "SDL_%s_EXTRA_H_M" % name.upper()
    try:
        return float(_os.environ.get(key, "0.0"))
    except ValueError:
        raise ValueError("%s=%r is not a number" % (key, _os.environ.get(key)))


def vessel_dims(name):
    """Outer cuboid dims [x, y, z] of `name` under the selected glassware."""
    dims = list(_GLASSWARE[glassware_set()][name])
    dims[2] = dims[2] + vessel_height_override(name)
    if dims[2] <= 0.0:
        raise ValueError("vessel %r ends up with non-positive height %.4f m"
                         % (name, dims[2]))
    return dims


def flask_mouth_dia():
    return float(_GLASSWARE[glassware_set()]["flask_mouth_dia"])


def mouth_dia(name):
    """Clear opening [m] of a pour-target vessel (flask or beaker2)."""
    return float(_GLASSWARE[glassware_set()]["%s_mouth_dia" % name])

# --- the real cell's electronic scale ---------------------------------------
# The physical Transfer target stands on a balance, not on the bench, and the
# balance is a large obstacle right where the arm has to pour. Measured on the
# rig (author, 2026-09-23):
#
#   body            250 mm along its long axis x 200 mm across
#   weighing pan    130 x 130 mm, centred across the short axis and 140 mm from
#                   the FAR end of the long axis, i.e. 110 mm from the near end
#   orientation     the pan end faces the robot, so the long axis is radial
#
# The pan TOP height is 90 mm, measured on the rig (author, 2026-09-23). It was
# first inferred as 86 mm from the difference between the two tag readings
# (beaker 0.144 m on the bench, flask 0.230 m on the pan, uniform mount height);
# the measurement supersedes that, and the 4 mm agreement is a useful check that
# the two readings describe what they were taken to describe.
#
# The body is modelled as ONE cuboid spanning the whole footprint up to the pan
# top, rather than a body plus a thinner pan. That is deliberately conservative:
# the planner then keeps the arm clear of the entire balance instead of letting
# it swing through the space beside the pan, which is where the display and the
# draft shield of a real balance are.
SCALE_LONG_M = 0.25
SCALE_SHORT_M = 0.20
SCALE_PAN_XY_M = 0.13
SCALE_PAN_FROM_FAR_M = 0.14
SCALE_TOP_M = float(_os.environ.get("SDL_SCALE_TOP_M", "0.090"))


def scale_dims():
    """Outer cuboid dims of the balance: [long (radial), short, height]."""
    return [SCALE_LONG_M, SCALE_SHORT_M, SCALE_TOP_M]


def scale_body_bearing_deg():
    """SDL_SCALE_BODY_BEARING_DEG, or None for the default orientation.

    The bearing, in the base frame, from the pan centre towards the balance's
    long end -- the end SCALE_PAN_FROM_FAR_M (140 mm) from the pan. Unset, the
    balance faces the robot: that end points straight away from it. The
    two-beaker cell's balance is instead square to the robot base with its pan at
    the +x end, so its long end is towards -x: 180. Fixed by how the balance is
    set down, not perceived.
    """
    spec = _os.environ.get("SDL_SCALE_BODY_BEARING_DEG", "").strip()
    if not spec:
        return None
    try:
        return float(spec)
    except ValueError:
        raise ValueError("SDL_SCALE_BODY_BEARING_DEG=%r is not a number" % spec)


def scale_pose_from_pan(pan_xy):
    """Balance centre (x, y) and yaw [rad] that put its PAN at `pan_xy`.

    The rig is measured at the pan because that is where the vessel stands, but
    a cuboid is placed by its centre. The pan sits off-centre along the long
    axis, so the body centre is displaced from the pan by half the difference
    between the two end distances, along the radial direction the balance faces.
    """
    import math
    px, py = float(pan_xy[0]), float(pan_xy[1])
    r = math.hypot(px, py)
    if r < 1e-6:
        raise ValueError("the balance pan cannot be at the robot's own axis")
    ux, uy = px / r, py / r                      # robot -> pan, the long axis
    bearing = scale_body_bearing_deg()
    if bearing is not None:
        # A balance set down square to the cell rather than facing the robot.
        ux, uy = math.cos(math.radians(bearing)), math.sin(math.radians(bearing))
    near = SCALE_LONG_M - SCALE_PAN_FROM_FAR_M   # pan centre to the near end
    shift = (SCALE_PAN_FROM_FAR_M - near) / 2.0  # pan centre -> body centre
    return (px + shift * ux, py + shift * uy), math.atan2(uy, ux)

# --- the bench plane --------------------------------------------------------
# How far the table top sits BELOW the robot's base_link plane, beyond what the
# nominal scene assumes. The simulated cell had the table top level with the
# robot base's own reference; the real cell's bench is lower, and replaying a
# trajectory planned against the nominal height closed the gripper above the
# vessel. Measured on the rig as 13 mm (author, 2026-09-23).
#
# Everything that RESTS on the bench moves with it -- the vessels, the balance,
# the stirrer, the box and its tray -- because the offset describes where the
# supporting surface is, not where one object is. The planner's goal region
# derives its height from the table entity, so it follows without help.
TABLE_Z_OFFSET = float(_os.environ.get("SDL_TABLE_Z_M", "0.0"))

# --- riser under the source vessel ------------------------------------------
# The beaker stands on a box, not on the bench. It is there because a LEVEL
# gripper cannot reach low on a vessel that sits on the bench: the wrist's
# collision spheres are 58 mm in radius and, held horizontal, they occupy that
# much below the grasp frame, so the grasp cannot go under 58 mm above the
# bench without driving the wrist through the table. Measured over six solves
# it settled at 62 mm, 4 mm above that floor, on a 70 mm vessel -- i.e. at the
# rim, which is where the beaker tapers.
#
# Raising the vessel moves its body up past that floor instead of fighting it:
# on a 50 mm box the same 62 mm grasp lands 12 mm above the beaker's base.
#
# SDL_BEAKER_RISER_M is the height. The footprint defaults to a square of the
# same size -- "a 5 cm box" -- and SDL_BEAKER_RISER_XY_M overrides it. The
# footprint matters to the planner, not just the height: the riser is an
# obstacle the arm has to come around to reach the vessel on top of it.
BEAKER_RISER_M = float(_os.environ.get("SDL_BEAKER_RISER_M", "0.0"))
BEAKER_RISER_XY_M = float(
    _os.environ.get("SDL_BEAKER_RISER_XY_M", "0.0")) or BEAKER_RISER_M
# A riser that is not square: SDL_BEAKER_RISER_Y_M is its extent along base y,
# SDL_BEAKER_RISER_XY_M then its extent along x. The two-beaker cell's riser is a
# 200 mm (x) by 70 mm (y) bar.
BEAKER_RISER_Y_M = float(
    _os.environ.get("SDL_BEAKER_RISER_Y_M", "0.0")) or BEAKER_RISER_XY_M


def beaker_riser_dims():
    """Outer cuboid dims of the riser, or None when the run has no riser."""
    if BEAKER_RISER_M <= 0.0:
        return None
    return [BEAKER_RISER_XY_M, BEAKER_RISER_Y_M, BEAKER_RISER_M]


def riser_xy():
    """SDL_RISER_XY="x,y": the riser's centre, for a riser that stays put.

    Unset, the riser is a box just under the source vessel and follows it
    wherever the vessel is placed. Set, it is a box of its own at this xy -- the
    two-beaker cell's 200 x 70 mm bar -- and the vessel stands wherever it was
    measured on top of it.
    """
    spec = _os.environ.get("SDL_RISER_XY", "").strip()
    if not spec:
        return None
    try:
        x, y = (float(v) for v in spec.split(","))
    except ValueError:
        raise ValueError("SDL_RISER_XY=%r is not x,y" % spec)
    return x, y

# --- AprilTag mounts of the two-beaker cell -----------------------------------
# Each beaker stands on the round pad of hardware/tag_mount/
# square88_circle_connector_r20_c110.stl: a 2 mm sheet whose 88 mm square tag
# plate sits 110 mm from the pad centre, i.e. from the vessel's axis, level with
# the vessel's bottom. The pad's 2 mm is carried by the support heights the scene
# is given (riser, balance top); the PLATE is an obstacle of its own, because it
# sticks out 66-154 mm from the axis at the height of the vessel's base -- which a
# level side grasp's wrist, reaching ~58 mm below the grasp frame, comes down to.
#
# Which way each plate points is measured: the pose node reports the tag's
# heading, and the plate lies along it (scripts/real_cell/measure_vessels.py).
# SDL_TAG_PLATES="beaker:<deg>;beaker2:<deg>" gives the bearing of each plate
# from its vessel's axis in the base frame; a vessel it does not name gets the
# bearing straight away from the robot, which is how the mounts are meant to be
# set down.
TAG_PLATE_DIMS_M = [0.088, 0.088, 0.002]
TAG_PLATE_OFFSET_M = 0.110
#: Planner/simulator entity name of each vessel's plate.
TAG_PLATE_OF = {"beaker": "tag_beaker", "beaker2": "tag_beaker2", "beaker3": "tag_beaker3"}


def tag_plate_bearings():
    """{vessel: bearing_deg} from SDL_TAG_PLATES (only the vessels it names)."""
    out = {}
    for item in _os.environ.get("SDL_TAG_PLATES", "").split(";"):
        item = item.strip()
        if not item:
            continue
        try:
            name, deg = item.split(":", 1)
            out[name.strip()] = float(deg)
        except ValueError:
            raise ValueError("SDL_TAG_PLATES entry %r is not vessel:bearing_deg" % item)
        if name.strip() not in TAG_PLATE_OF:
            raise ValueError("SDL_TAG_PLATES names %r, not one of %s"
                             % (name.strip(), sorted(TAG_PLATE_OF)))
    return out
