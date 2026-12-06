"""Round two's rearrangement step on the real cell: pick one beaker, set it down.

Access-2026-51865's workflow moves a beaker before the Transfer: the obstacle O
out of D's way (case B), or the receiver E onto the scale (case C). The vessel
being moved is the planner's "beaker", standing on its own riser ("riser"); the
other two beakers and every other riser are static. SDL_PLACE_XY says where it
goes; the support there is the scale pan or one of SDL_RISERS.
"""
from typing import Any, Dict, List

from curobo.geom.types import Obstacle
from curobo.types.base import TensorDeviceType
from cutamp.envs import TAMPEnvironment
from cutamp.envs.utils import unit_quat
from cutamp.tamp_domain import HandEmpty, On
from envs.constants import (PLANNER_Z_LIFT, SCALE_PAN_XY_M, extra_risers, place_xy,
                            region_dims_for)

# How far off SDL_PLACE_XY the vessel's centre may be planned. The same allowance
# as putting the source vessel back after a pour (envs/transfer.py return_to).
PLACE_ALLOWANCE_M = 0.005


def _footprint_holds(centre, half_xy, yaw, point, inset):
    """Whether `point` lies `inset` or more inside a box's footprint (yaw about z)."""
    import math
    dx, dy = point[0] - centre[0], point[1] - centre[1]
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx, ly = c * dx - s * dy, s * dx + c * dy
    return abs(lx) <= half_xy[0] - inset and abs(ly) <= half_xy[1] - inset


def place_support(entities, xy, vessel_radius):
    """(name, top_z) of what a vessel set down at xy stands on: the pan or a riser.

    The pan is the scale's top: the planner models the balance as one cuboid up
    to the pan top (envs/constants.py), so the pan's footprint is checked here,
    the cuboid's top is the height. The bare bench is refused: the level side
    grasp cannot set a vessel down there any more than pick it up.
    """
    import math
    scale = entities.get("scale")
    if scale is not None:
        import os
        pan = os.environ.get("SDL_SCALE_PAN_XY", "").strip()
        if pan:
            px, py = (float(v) for v in pan.split(","))
            q = scale.pose[3:7]
            yaw = 2.0 * math.atan2(float(q[3]), float(q[0]))
            half = SCALE_PAN_XY_M / 2.0
            if _footprint_holds((px, py), (half, half), yaw, xy, vessel_radius):
                return "scale", scale.pose[2] + scale.dims[2] / 2.0
    for name in sorted(extra_risers()):
        box = entities[name]
        if _footprint_holds(box.pose[:2], (box.dims[0] / 2.0, box.dims[1] / 2.0), 0.0, xy,
                            vessel_radius):
            return name, box.pose[2] + box.dims[2] / 2.0
    raise ValueError(
        "SDL_PLACE_XY=(%.4f, %.4f): the vessel would not stand wholly on the scale pan or on "
        "any of SDL_RISERS (%s)" % (xy[0], xy[1], ", ".join(sorted(extra_risers())) or "none"))


def load_place_env(
    entities: Dict[str, Any],
    movables: List[Obstacle],
    statics: List[Obstacle],
    ex_collision: List[Obstacle],
    tensor_args: TensorDeviceType = TensorDeviceType(),
) -> TAMPEnvironment:
    """Pick movables[0] and set it down at SDL_PLACE_XY, hand empty at the end."""
    xy = place_xy()
    if xy is None:
        raise ValueError("place_real needs SDL_PLACE_XY=x,y (where the vessel goes)")
    vessel = movables[0]
    support, top = place_support(entities, xy, vessel.dims[0] / 2.0)
    # goal_region is a PLANNER-ONLY surface (no prim): its top one lift above the
    # support's top, because every movable's planner pose is PLANNER_Z_LIFT above
    # its simulator pose (envs/transfer.py has the long version).
    goal_region = entities["goal_region"]
    span = region_dims_for(vessel.dims[0], PLACE_ALLOWANCE_M)
    goal_region.dims = [span, span, goal_region.dims[2]]
    goal_region.pose = [float(xy[0]), float(xy[1]),
                        top + PLANNER_Z_LIFT - goal_region.dims[2] / 2.0, *unit_quat]
    print("[place_real] %s -> (%.4f, %.4f) on %s, top z=%.4f, region %.1f mm"
          % (vessel.name, xy[0], xy[1], support, top, span * 1e3))

    return TAMPEnvironment(
        name="place_real",
        movables=movables,
        statics=statics,
        ex_collision=ex_collision,
        type_to_objects={
            "Movable": movables,
            "Surface": [entities["table"], entities["goal_region"]],
            "ExCollision": [entities["goal_region"], entities["rearrange_region"]],
        },
        goal_state=frozenset({
            On.ground(vessel.name, entities["goal_region"].name),
            HandEmpty.ground(),
        }),
    )
