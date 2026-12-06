from abc import ABC
from typing import Dict, List, Optional, Tuple
import math
import os, sys
import numpy as np

from isaacsim.core.api.scenes.scene import Scene
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.prims import is_prim_path_valid
from isaacsim.core.utils.stage import add_reference_to_stage, get_stage_units
from isaacsim.core.utils.string import find_unique_string_name
from isaacsim.storage.native import get_assets_root_path
from isaacsim.sensors.camera import Camera
from isaacsim.core.api.objects import FixedCuboid, DynamicCylinder, DynamicCuboid, VisualCuboid
from isaacsim.core.api.materials.omni_pbr import OmniPBR
# Isaac Sim 6.x migration: the ROS2 bridge extension was split; read_camera_info
# moved from isaacsim.ros2.bridge to isaacsim.ros2.core (impl.camera_info_utils).
from isaacsim.ros2.core import read_camera_info
import isaacsim.core.utils.numpy.rotations as rot_utils
from isaacsim.core.prims import SingleRigidPrim

from fr5 import FR5

sys.path.append(os.path.join(os.path.dirname(__file__), "utils"))
from object import (create_box_collider_rigid, create_box_collider_static,
                    create_box_static, create_hollow_box_collider_rigid,
                    create_single_rigid_prim_from_usd)
from camera import CameraInfo, set_world_pose_from_view

ASSET_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "TAMP", "tamp", "content", "assets")


def _TABLE_Z_SRC():
    """Bench offset from the same table the planner reads (envs.constants)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import TABLE_Z_OFFSET
    return TABLE_Z_OFFSET


def _RISER_SRC():
    """Riser geometry from the same table the planner reads (envs.constants)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import beaker_riser_dims
    return beaker_riser_dims()


def _RISER_XY_SRC():
    """A riser's own fixed xy, or None when it follows the beaker (envs.constants)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import riser_xy
    return riser_xy()


def _SCALE_SRC():
    """Balance geometry from the same table the planner reads (envs.constants)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import scale_dims, scale_pose_from_pan, SCALE_TOP_M
    return scale_dims, scale_pose_from_pan, SCALE_TOP_M


def _TARGET_SRC():
    """Which vessel stands on the balance (envs.constants.target_vessel)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import target_vessel
    return target_vessel()


def _TAG_PLATE_SRC():
    """Tag-mount plate geometry and bearings (envs.constants TAG_PLATE_*)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs import constants as _c
    return _c.TAG_PLATE_DIMS_M, _c.TAG_PLATE_OFFSET_M, _c.TAG_PLATE_OF, _c.tag_plate_bearings()


def _EXTRAS_SRC():
    """Round two's extras: the obstacle beakers this run places, and the tool racks (envs.constants)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import obstacle_beakers, rack_boxes
    return obstacle_beakers(), rack_boxes()


def _RISERS_SRC():
    """Round two's other risers, {name: (xy, (dx, dy, h))} (envs.constants.extra_risers)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import extra_risers, SCALE_PAN_XY_M
    return extra_risers(), SCALE_PAN_XY_M


def _FOOTPRINT_SRC(name):
    """Vessel dims for the class-body footprint table (see Task._vessel_dims)."""
    import sys as _sys, os as _os
    _src = _os.path.abspath(_os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "..", "..", "..", "TAMP", "tamp", "src"))
    if _src not in _sys.path:
        _sys.path.insert(0, _src)
    from envs.constants import vessel_dims
    return vessel_dims(name)


def _apply_gripper_flange(robot_prim_path):
    """REAL-CELL only: move the AG-95 out along the tool axis by SDL_GRIPPER_FLANGE_M.

    The real cell's gripper sits on an adapter flange (author, 2026-09-29: about
    1.5 cm) that the shared fr5_ag95 asset does not have, and the paper's scene
    keeps the asset as it is: unset, nothing here runs. Set (by
    scripts/real_cell/record_transfer_real.sh), the simulator's gripper goes out
    by the same amount as cuTAMP's (TAMP/cuTAMP/cutamp/robots/flange.py), so the
    grasp the planner computes is the grasp the simulated jaws make.

    Done on the stage before physics starts, and in three parts, because the
    importer split the gripper: its body is an Xform under wrist3_link/flange/
    tool0, whose z is the tool axis; its fingers are separate rigid bodies at
    the asset's rest pose; and the joints that hang them on the arm are anchored
    in wrist3_link's frame, whose z is the same tool axis.
    """
    raw = os.environ.get("SDL_GRIPPER_FLANGE_M", "").strip()
    flange = float(raw) if raw else 0.0
    if flange == 0.0:
        return
    # 0.25: the round-two Magbot tool changer is 0.1716 (flange.py), and a value
    # typed in millimetres is still refused.
    if not 0.0 < flange <= 0.25:
        raise ValueError("SDL_GRIPPER_FLANGE_M=%r: the flange is metres, 0..0.25" % raw)
    raw_r = os.environ.get("SDL_GRIPPER_FLANGE_RADIUS_M", "").strip()
    radius = float(raw_r) if raw_r else 0.0
    if not 0.0 <= radius <= 0.15:
        raise ValueError("SDL_GRIPPER_FLANGE_RADIUS_M=%r: the radius is metres, 0..0.15" % raw_r)
    # The D435 wrist mount clamped under the stack (SDL_WRIST_CAMERA_MOUNT_DEG,
    # flange.py): its 4 mm ring moves the gripper out too. It is not drawn;
    # cuTAMP's spheres are what keep plans clear of it.
    camera = os.environ.get("SDL_WRIST_CAMERA_MOUNT_DEG", "").strip()
    # SDL_GRIPPER_YAW_DEG: the gripper turned about the tool axis on the stack,
    # as flange.py turns cuTAMP's (the real AG-95 closes along wrist3 y, the
    # asset's along x; 2026-12-06).
    raw_yaw = os.environ.get("SDL_GRIPPER_YAW_DEG", "").strip()
    yaw = float(raw_yaw) if raw_yaw else 0.0
    if not -360.0 <= yaw <= 360.0:
        raise ValueError("SDL_GRIPPER_YAW_DEG=%r: the turn is degrees" % raw_yaw)
    changer_m = flange
    if camera:
        flange += 0.004
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from isaacsim.core.utils.stage import get_current_stage

    stage = get_current_stage()
    root = stage.GetPrimAtPath(robot_prim_path)
    prims = {prim.GetName(): prim for prim in Usd.PrimRange(root)}
    wrist, body = prims["wrist3_link"], prims["gripper_base_link"]
    now = Usd.TimeCode.Default()

    def shift(prim, local_delta):
        xform = UsdGeom.Xformable(prim)
        ops = [op for op in xform.GetOrderedXformOps()
               if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
        op = ops[0] if ops else xform.AddTranslateOp()
        value = op.Get(now) or Gf.Vec3d(0.0, 0.0, 0.0)
        op.Set(type(value)(value[0] + local_delta[0], value[1] + local_delta[1],
                           value[2] + local_delta[2]))

    # The tool axis in the world, at the pose the asset was authored in.
    axis = UsdGeom.Xformable(wrist).ComputeLocalToWorldTransform(now).TransformDir(
        Gf.Vec3d(0.0, 0.0, 1.0)).GetNormalized() * flange
    shift(body, (0.0, 0.0, flange))
    fingers = [prim for name, prim in prims.items()
               if name.startswith("gripper_") and prim.HasAPI(UsdPhysics.RigidBodyAPI)
               and not str(prim.GetPath()).startswith(str(wrist.GetPath()) + "/")]
    for prim in fingers:
        to_parent = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(now).GetInverse()
        shift(prim, to_parent.TransformDir(axis))
    anchors = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if (body0 and body1 and body0[0] == wrist.GetPath()
                and body1[0].name.startswith("gripper_")):
            pos = joint.GetLocalPos0Attr().Get()
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(pos[0], pos[1], pos[2] + flange))
            anchors.append(prim.GetName())
    if yaw:
        # Turn the gripper about the tool axis, the same three parts: the body by
        # a rotateZ in its own frame (tool0's z, the tool axis, through its
        # origin); the finger bodies rigidly about the axis line in the world;
        # the joints that hang them on wrist3_link by turning their wrist3-side
        # frames about wrist3's z (the same axis, through its origin). The
        # fingers' own sides of those joints ride the turned bodies.
        UsdGeom.Xformable(body).AddRotateZOp(opSuffix="sdl_gripper_yaw").Set(yaw)
        w3 = UsdGeom.Xformable(wrist).ComputeLocalToWorldTransform(now)
        centre = w3.ExtractTranslation()
        direction = w3.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)).GetNormalized()
        about_axis = (Gf.Matrix4d().SetTranslate(-centre)
                      * Gf.Matrix4d().SetRotate(Gf.Rotation(direction, yaw))
                      * Gf.Matrix4d().SetTranslate(centre))
        for prim in fingers:
            xform = UsdGeom.Xformable(prim)
            world = xform.ComputeLocalToWorldTransform(now) * about_axis
            local = world * UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(now).GetInverse()
            xform.ClearXformOpOrder()
            xform.AddTransformOp(opSuffix="sdl_gripper_yaw").Set(local)
        turn = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), yaw)
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdPhysics.Joint) or prim.GetName() not in anchors:
                continue
            joint = UsdPhysics.Joint(prim)
            pos = joint.GetLocalPos0Attr().Get()
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(turn.TransformDir(Gf.Vec3d(pos[0], pos[1], pos[2]))))
            rot = joint.GetLocalRot0Attr().Get()
            # Gf composes left to right: the joint frame's rotation, then the turn.
            joint.GetLocalRot0Attr().Set(Gf.Quatf((Gf.Rotation(Gf.Quatd(rot)) * turn).GetQuat()))
        print("[Task] gripper turned %g deg about the tool axis (SDL_GRIPPER_YAW_DEG): body, %d finger "
              "bodies and %d wrist joints" % (yaw, len(fingers), len(anchors)))
    print("[Task] gripper on a %.1f mm adapter flange (SDL_GRIPPER_FLANGE_M%s): body, %d finger "
          "bodies (%s) and %d wrist joints (%s) moved out along the tool axis"
          % (flange * 1e3, " + the wrist camera mount's 4 mm ring" if camera else "", len(fingers),
             ", ".join(sorted(p.GetName() for p in fingers)), len(anchors), ", ".join(sorted(anchors))))
    if radius > 0.0:
        # The tool changer itself, drawn in the gap so the twin's films show it.
        # Visual only: cuTAMP's spheres are what keep plans clear of it, and a
        # collider here would only add contacts inside the articulation.
        # A drawing failure (an instanceable link takes no children) must not
        # stop the run, so it is only reported.
        try:
            changer = UsdGeom.Cylinder.Define(stage, body.GetPath().AppendChild("tool_changer"))
            changer.CreateAxisAttr("Z")
            changer.CreateRadiusAttr(radius)
            changer.CreateHeightAttr(changer_m)
            changer.CreateDisplayColorAttr([Gf.Vec3f(0.72, 0.72, 0.75)])
            changer.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -changer_m / 2.0))
            print("[Task] tool changer drawn: %.1f mm long, r %.1f mm (SDL_GRIPPER_FLANGE_RADIUS_M)"
                  % (changer_m * 1e3, radius * 1e3))
        except Exception as error:  # noqa: BLE001 -- cosmetic, never fatal
            print("[Task] WARNING: tool changer not drawn (%s); planning is unaffected" % error)


class Task(ABC, BaseTask):

    def __init__(self, name: str, robot_prim_path: str, robot_name: str) -> None:
        
        BaseTask.__init__(self, name=name)
        self._asset_root_path = get_assets_root_path()
        if self._asset_root_path is None:
            raise Exception("Could not find Isaac Sim assets folder")
        self._robot_prim_path = robot_prim_path
        self._robot_name = robot_name

        self.camera_info = CameraInfo()
        # Two cameras observing the workspace FROM TWO SIDES, which is what the
        # manuscript describes and what makes the two-camera fusion in
        # perception_manager mean anything. They previously both looked straight
        # down from z = 1.5, where an 8 cm AprilTag spans only ~30 px and a tag
        # can only ever be seen by one camera at a time.
        #
        # Oblique views from the +x side at +/-y: about 1.2 m from the workspace
        # centre, so the same tag spans ~60 px at 1280x720, and both cameras can
        # see a tag at once (which is what the range-weighted fusion is for).
        # Placement derived from two constraints rather than picked by eye:
        #   coverage      -- at horizontal distance d the 69.4 deg HFOV spans
        #                    +/-0.693 d, so d ~ 1.25 m covers the 1.4 m workspace;
        #   self-occlusion -- a vessel hides its OWN tag when the vessel's
        #                    shadow, h / tan(elevation), is longer than the tag's
        #                    0.15 m offset. At 1.25 m out and 1.55 m up the
        #                    elevation is 50 deg and the 0.135 m beaker casts
        #                    0.113 m, so a tag is never hidden by its own vessel.
        # The two azimuths are 90 deg apart (one from +x, one from +y) so a tag
        # turned away from one camera still faces the other; both previously sat
        # on the +x side and shared the same blind half of the yaw circle.
        self.camera_positions = [
            np.array([1.45, 0.00, 1.55]),
            np.array([0.20, 1.25, 1.55]),
        ]
        # Aimed at the workspace centre rather than given hand-written
        # quaternions; set_world_pose_from_view() builds the orientation.
        # Aim at the workspace centre. Aiming further away than the objects put
        # them at the bottom edge of the frame: the beaker's tag landed clipped
        # by the image border, so the detector could not see a complete quad and
        # reported nothing at all.
        self.camera_targets = [
            np.array([0.20, 0.0, 0.05]),
            np.array([0.20, 0.0, 0.05]),
        ]
        self.camera_orientations = [
            rot_utils.euler_angles_to_quats(np.array([0, 90, 0]), degrees=True),
            rot_utils.euler_angles_to_quats(np.array([0, 90, 180]), degrees=True),
        ]

        self.current_positions = None
        self.current_orientations = None
        self.desired_tool = None
        self.current_tool = None
        # compute_scale_data only assigns this on the branch where the beaker
        # has not moved, so the first call down the other branch used to read an
        # attribute that did not exist yet and take the ROS spin down with it.
        self.max_pour_angle = None

        # # G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11, G12
        # random_grid = np.random.choice("G1 G3 G4 G5 G6 G7 G8 G9 G10 G11 G12".split())
        # random_x, random_y = self.get_grid_xy(random_grid)
        flask_x, flask_y = self.get_grid_xy("G12")
        box_x, box_y = self.get_grid_xy("G1")
        noise = np.random.uniform(-0.1, 0.1, size=2)


        self.default_positions = {
            "table": np.array([0.0, 0.0, -0.01]),
            # z = cuTAMP box-center height (dims_z / 2) so each box collider
            # rests on the table top (z = 0). x,y layout unchanged. (REFACTOR II-2)
            "stirrer": np.array([-0.15, 0.6, 0.045]),      # 0.09 / 2
            # "beaker": np.array([random_x, random_y, 0.067]),
            # z is the cuboid's half-height, so the collider rests on the table
            # top. It followed the vessel's dims and must keep following them:
            # left at the old 0.0675 while the beaker became 72 mm tall, the
            # vessel spawned 31.5 mm in the air, fell, and the drop read as
            # "the beaker moved" in compute_scale_data.
            "beaker": np.array([0.49, 0.17475, _FOOTPRINT_SRC("beaker")[2] / 2.0]),
            # "flask": np.array([flask_x + noise[0], flask_y + noise[1], 0.07]),
            "flask": np.array([0.48383, 0.33166, _FOOTPRINT_SRC("flask")[2] / 2.0]),
            "magnet": np.array([-0.3, 0.416, self.STIR_BAR_DIMS[2] / 2.0]),
            # "box" : np.array([box_x, box_y, 0.06]),
            "box" : np.array([-0.12621, -0.57484, 0.04]),  # 0.08 / 2
            # Goal tray for the Move task, moved from G1 (-0.15, -0.6) to G3.
            # At G1 it sat under the box's own start cell: the box centre was
            # 3.5 cm from the tray centre, i.e. INSIDE the 15 cm tray footprint,
            # so (a) the Move goal was already satisfied at t = 0 and (b) the box
            # spawned with its bottom at z = 0 while the tray top is at z = 0.010,
            # i.e. 10 mm of interpenetration. G3 is the adjacent grid cell on the
            # same table edge, which makes Move a 0.30 m transport that stays clear
            # of the beaker/flask cluster (G11/G12) and of the Transfer goal region.
            # The tray is never randomized and is not in _RANDOMIZE_ORDER, so this
            # cannot change any seeded layout (verified: seeds 0-29 identical).
            "box_goal" : np.array([0.15, -0.6, 0.005]),    # 0.01 / 2
        }
        self.default_orientations = {
            "table": np.array([1.0, 0.0, 0.0, 0.0]),
            "stirrer": np.array([1.0, 0.0, 0.0, 0.0]),
            "beaker": np.array([1.0, 0.0, 0.0, 0.0]),
            "flask": np.array([1.0, 0.0, 0.0, 0.0]),
            "magnet": np.array([1.0, 0.0, 0.0, 0.0]),
            "box": np.array([0.917491, 0, 0, -0.3977565]),
            "box_goal": np.array([1.0, 0.0, 0.0, 0.0]),
        }

        # SDL_TARGET_VESSEL=beaker2: the real cell with a second beaker as the
        # pour target instead of the flask. It takes the flask's place -- same
        # nominal xy, same slot in the randomizer's draw order -- so the other
        # objects of a seed land exactly where they do in the flask scene, and
        # the scale rig then stands it on the pan like the flask. There is no
        # flask in this scene at all: a leftover one would stand on the pan too.
        self.target_vessel = _TARGET_SRC()
        if self.target_vessel != "flask":
            p = self.default_positions.pop("flask")
            self.default_orientations.pop("flask")
            self.default_positions[self.target_vessel] = np.array(
                [p[0], p[1], _FOOTPRINT_SRC(self.target_vessel)[2] / 2.0])
            self.default_orientations[self.target_vessel] = np.array([1.0, 0.0, 0.0, 0.0])
            print("[Task] target vessel: %s (no flask in this scene)" % self.target_vessel)

        # Round two's third beaker, an obstacle (envs.constants.obstacle_beakers):
        # present only when SDL_LAYOUT_XY places it, which it then always does --
        # this placeholder never survives _apply_measured_layout.
        self.obstacle_beakers, self.rack_boxes = _EXTRAS_SRC()
        self.extra_risers, self._pan_side = _RISERS_SRC()
        for name in self.obstacle_beakers:
            self.default_positions[name] = np.array([0.0, 0.0, _FOOTPRINT_SRC(name)[2] / 2.0])
            self.default_orientations[name] = np.array([1.0, 0.0, 0.0, 0.0])
            print("[Task] obstacle beaker: %s (where perception put it)" % name)

        # Nominal ("home") arm configuration, shared by every tool build in
        # set_robot(). Kept as a field so seeded randomization (SDL_SEED, below)
        # can perturb it deterministically without touching the four tool blocks.
        self._nominal_home_arm = np.array([0.0, -1.05, -2.18, -1.57, 1.57, 0.0])
        self._home_arm = self._nominal_home_arm.copy()

        # ------------------------------------------------------------------ #
        # Seed-driven object-position / robot-config randomization (STAGE B1,
        # REFACTOR.md I-7 / PLAN.md D3, R1#8 reproducibility).
        #
        # When the env var SDL_SEED is set to an integer, every MOVABLE object's
        # (x, y) is perturbed within +/-5 cm of its nominal cell, its yaw within
        # +/-180 deg, and the robot's initial arm config within +/-10 deg of
        # home -- DETERMINISTICALLY from the seed (same seed => identical layout).
        # Objects stay on the table, inside the workspace, and non-overlapping
        # (overlaps are rejected and resampled). When SDL_SEED is UNSET the
        # nominal hard-coded layout above is used unchanged (regression-safe).
        # Ranges + RNG are documented in _randomize_layout().
        # ------------------------------------------------------------------ #
        self.seed = None
        _seed_env = os.environ.get("SDL_SEED", "").strip()
        if _seed_env != "":
            try:
                self.seed = int(_seed_env)
            except ValueError:
                print(f"[Task] SDL_SEED={_seed_env!r} is not an int; ignoring (nominal layout).")
        if self.seed is not None:
            self._randomize_layout(self.seed)
        self._apply_home_arm()
        self._apply_measured_layout()

        self.scale_data = 0.0
        self.scale_gain = 50.0

        return

    def _apply_home_arm(self):
        """SDL_HOME_ARM="q1,...,q6" [rad]: the arm starts there, every seed.

        For the real cell, whose plans start where the real arm stands: the
        replay moves it to the plan's first configuration. With the Magbot stack
        (2026-12-02, 157 mm longer than the old adapter) the seeded homes put the
        AG-95 into the bench (seed 0: 45 mm below it), the arm blew up at the
        first tool change and cuRobo refused j5 = -14 rad as the start. Applied
        after the seed's draws, so the seed still places everything else alike.
        Unset (the paper's runs), the seeded or nominal home is unchanged.
        """
        raw = os.environ.get("SDL_HOME_ARM", "").strip()
        if not raw:
            return
        q = np.array([float(v) for v in raw.split(",")], dtype=float)
        if q.shape != (6,) or not np.all(np.abs(q) <= 2.0 * np.pi):
            raise ValueError("SDL_HOME_ARM wants 6 joint values in rad, got %r" % raw)
        self._nominal_home_arm = q.copy()
        self._home_arm = q.copy()
        print(f"[Task] home_arm(rad) = {np.round(q, 4).tolist()} (SDL_HOME_ARM, every seed)")

    def _apply_bench_offset(self):
        """Drop the bench, and everything standing on it, by TABLE_Z_OFFSET.

        The simulated cell put the table top level with the robot base's own
        reference plane; the real bench is lower, so a trajectory planned
        against the nominal height closes the gripper above the vessel. The
        offset describes where the SUPPORTING SURFACE is, so every prop resting
        on it moves too -- shifting the table alone would leave the vessels
        hovering the same distance in the air that the gripper was missing by.

        Applied before the scale rig and the measured layout, both of which
        derive their z from these values.
        """
        dz = float(_TABLE_Z_SRC())
        self._bench_dz = dz
        if dz == 0.0:
            return
        for name in ("table", "stirrer", "beaker", "flask", "beaker2", "beaker3", "magnet",
                     "box", "box_goal"):
            if name in self.default_positions:
                p = self.default_positions[name]
                self.default_positions[name] = np.array([p[0], p[1], p[2] + dz])
        print("[Task] bench offset %.4f m: table top now at %.4f"
              % (dz, dz))

    def _apply_beaker_riser(self):
        """Stand the source vessel on a box, at whatever xy it ended up at.

        Runs after the measured layout, so the riser follows the beaker rather
        than needing its own coordinates: the box is under the vessel by
        definition, and a second independently-set position would let the two
        disagree.

        The box exists because a LEVEL gripper cannot reach low on a vessel
        standing on the bench -- the wrist's 58 mm collision spheres occupy that
        much below the grasp frame when held horizontal, so the grasp cannot go
        under 58 mm above the bench without driving the wrist through the table.
        Raising the vessel moves its body up past that floor.
        """
        dims = _RISER_SRC()
        self._riser_pose = None
        if not dims:
            return
        dz = float(getattr(self, "_bench_dz", 0.0))
        p = self.default_positions["beaker"]
        # A riser of its own (SDL_RISER_XY): the vessel stands wherever it was
        # measured, which has to be ON the box -- a vessel planned beyond its
        # edge would be planned standing on air, so that is refused.
        fixed = _RISER_XY_SRC()
        rx, ry = fixed if fixed is not None else (p[0], p[1])
        if fixed is not None:
            r = float(_FOOTPRINT_SRC("beaker")[0]) / 2.0
            if abs(p[0] - rx) > dims[0] / 2.0 - r or abs(p[1] - ry) > dims[1] / 2.0 - r:
                raise ValueError(
                    "the beaker at (%.4f, %.4f) is not on the %.0f x %.0f mm riser at (%.4f, %.4f)"
                    % (p[0], p[1], dims[0] * 1e3, dims[1] * 1e3, rx, ry))
        self._riser_pose = dict(
            dims=dims,
            position=np.array([rx, ry, dz + dims[2] / 2.0]),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.default_positions["riser"] = self._riser_pose["position"]
        self.default_orientations["riser"] = self._riser_pose["orientation"]

        beaker_h = float(_FOOTPRINT_SRC("beaker")[2])
        self.default_positions["beaker"] = np.array(
            [p[0], p[1], dz + dims[2] + beaker_h / 2.0])
        print("[Task] beaker riser %s at (%.4f, %.4f)%s; beaker at (%.4f, %.4f), z=%.4f "
              "(on the bench it would be %.4f)"
              % (dims, rx, ry, " (fixed)" if fixed is not None else "", p[0], p[1],
                 dz + dims[2] + beaker_h / 2.0, dz + beaker_h / 2.0))

    def _supports(self):
        """Everything a vessel other than "beaker" can stand on, highest first in
        no particular need: [(name, centre_xy, half_xy, yaw, top_z)].

        The balance pan (when the scene has the balance), the riser under
        "beaker", and round two's other risers (SDL_RISERS). Each is checked by
        footprint; the bench is what is left.
        """
        dz = float(getattr(self, "_bench_dz", 0.0))
        out = []
        if getattr(self, "_scale_pose", None) is not None and getattr(self, "_pan_xy", None):
            q = self._scale_pose["orientation"]
            yaw = 2.0 * math.atan2(float(q[3]), float(q[0]))
            half = self._pan_side / 2.0
            out.append(("the scale pan", self._pan_xy, (half, half), yaw,
                        dz + float(self._scale_pose["dims"][2])))
        if getattr(self, "_riser_pose", None) is not None:
            p, d = self._riser_pose["position"], self._riser_pose["dims"]
            out.append(("riser", (p[0], p[1]), (d[0] / 2.0, d[1] / 2.0), 0.0, dz + d[2]))
        for name, (xy, (dx, dy, h)) in sorted(getattr(self, "extra_risers", {}).items()):
            out.append((name, tuple(xy), (dx / 2.0, dy / 2.0), 0.0, dz + h))
        return out

    def _stand_vessels(self):
        """Stand beaker2 and the obstacle beakers on whatever is under them.

        Runs after the measured layout and _apply_beaker_riser. A vessel whose
        footprint lies wholly on a support stands on its top; one that overlaps a
        support's edge is refused (planned standing on air otherwise); anything
        else stands on the bench. In the transfer, beaker2 is perceived on the pan
        and comes out exactly where _apply_scale_rig put it; in the place step it
        may stand on D's box or a riser while the pan is still empty.
        """
        dz = float(getattr(self, "_bench_dz", 0.0))
        names = list(getattr(self, "obstacle_beakers", ()))
        if getattr(self, "target_vessel", "flask") == "beaker2":
            names.insert(0, "beaker2")
        supports = self._supports()
        for name in names:
            q = self.default_positions[name]
            h = float(_FOOTPRINT_SRC(name)[2])
            r = float(_FOOTPRINT_SRC(name)[0]) / 2.0
            z, where = dz + h / 2.0, "on the bench"
            for sname, (cx, cy), (hx, hy), yaw, top in supports:
                c, s_ = math.cos(-yaw), math.sin(-yaw)
                lx = c * (q[0] - cx) - s_ * (q[1] - cy)
                ly = s_ * (q[0] - cx) + c * (q[1] - cy)
                if abs(lx) <= hx - r and abs(ly) <= hy - r:
                    z, where = top + h / 2.0, "on %s" % sname
                    break
                if abs(lx) < hx + r and abs(ly) < hy + r:
                    raise ValueError("%s at (%.4f, %.4f) straddles the edge of %s at (%.4f, %.4f)"
                                     % (name, q[0], q[1], sname, cx, cy))
            self.default_positions[name] = np.array([q[0], q[1], z])
            print("[Task] %s %s at (%.4f, %.4f), z=%.4f" % (name, where, q[0], q[1], z))

    def _apply_tag_plates(self):
        """Lay each beaker's tag plate beside it: the two-beaker cell only.

        Every beaker there stands on the pad of a tag mount (envs.constants
        TAG_PLATE_*), whose plate lies 110 mm from the vessel's axis, level with
        its base, along the bearing SDL_TAG_PLATES gives (measured from the tag's
        heading), or straight away from the robot when it gives none. Runs after
        the riser and the scale rig have set every vessel's final height, so the
        plate follows the vessel's own base rather than a separate number.
        """
        self._tag_plates = {}
        if getattr(self, "target_vessel", "flask") != "beaker2":
            return
        dims, offset, plate_of, bearings = _TAG_PLATE_SRC()
        for vessel in ("beaker", "beaker2") + tuple(getattr(self, "obstacle_beakers", ())):
            p = self.default_positions[vessel]
            if vessel in bearings:
                bearing = math.radians(bearings[vessel])
                how = "measured"
            else:
                bearing = math.atan2(float(p[1]), float(p[0]))
                how = "away from the robot"
            base_z = float(p[2]) - float(_FOOTPRINT_SRC(vessel)[2]) / 2.0
            name = plate_of[vessel]
            half = bearing / 2.0
            self._tag_plates[name] = dict(
                dims=list(dims),
                position=np.array([p[0] + offset * math.cos(bearing),
                                   p[1] + offset * math.sin(bearing),
                                   base_z - dims[2] / 2.0]),
                orientation=np.array([math.cos(half), 0.0, 0.0, math.sin(half)]),
            )
            self.default_positions[name] = self._tag_plates[name]["position"]
            self.default_orientations[name] = self._tag_plates[name]["orientation"]
            print("[Task] %s's tag plate at bearing %.1fdeg (%s), %.0f mm from its axis"
                  % (vessel, math.degrees(bearing), how, offset * 1e3))

    def _print_effective_layout(self):
        """Print the layout as it FINALLY stands, in the canonical format.

        The randomizer prints its draw, and the overrides above then move
        objects without reprinting -- so a reader of the log (and
        scripts/trials/layout_log.py, which recovers the layout a recorded
        trajectory assumes) saw the pre-override draw. That produced a
        deliverable whose stated beaker position was 0.43 m from where it
        actually was, in a file whose own replay note says the vessels must be
        at the layout above or the pour misses. Nothing flagged it, because a
        randomized layout looks exactly as plausible as a measured one.

        Printed last and in the same format, so the parser's "last one wins"
        picks up the truth.
        """
        print("[Task] effective layout:")
        for name in ("beaker", "flask", "beaker2", "beaker3", "magnet", "box", "stirrer"):
            if name not in self.default_positions:
                continue
            p = self.default_positions[name]
            q = self.default_orientations.get(name, np.array([1.0, 0.0, 0.0, 0.0]))
            yaw = math.degrees(2.0 * math.atan2(float(q[3]), float(q[0])))
            yaw = (yaw + 180.0) % 360.0 - 180.0
            print("[Task]   %-8s xy=(%.4f,%.4f) yaw=%.1fdeg z=%.4f"
                  % (name, p[0], p[1], yaw, p[2]))
        if getattr(self, "_riser_pose", None) is not None:
            p = self._riser_pose["position"]
            print("[Task]   %-8s xy=(%.4f,%.4f) yaw=0.0deg dims=%s"
                  % ("riser", p[0], p[1], self._riser_pose["dims"]))
        if getattr(self, "_scale_pose", None) is not None:
            p = self._scale_pose["position"]
            q = self._scale_pose["orientation"]
            yaw = math.degrees(2.0 * math.atan2(float(q[3]), float(q[0])))
            print("[Task]   %-8s xy=(%.4f,%.4f) yaw=%.1fdeg dims=%s"
                  % ("scale", p[0], p[1], yaw, self._scale_pose["dims"]))
        for name, plate in sorted(getattr(self, "_tag_plates", {}).items()):
            p, q = plate["position"], plate["orientation"]
            yaw = math.degrees(2.0 * math.atan2(float(q[3]), float(q[0])))
            print("[Task]   %-8s xy=(%.4f,%.4f) yaw=%.1fdeg dims=%s"
                  % (name, p[0], p[1], yaw, plate["dims"]))
        for name, (centre, dims) in sorted(getattr(self, "rack_boxes", {}).items()):
            print("[Task]   %-8s xy=(%.4f,%.4f) yaw=0.0deg dims=%s"
                  % (name, centre[0], centre[1], list(dims)))
        for name, (xy, dims) in sorted(getattr(self, "extra_risers", {}).items()):
            print("[Task]   %-8s xy=(%.4f,%.4f) yaw=0.0deg dims=%s"
                  % (name, xy[0], xy[1], list(dims)))

    def _apply_scale_rig(self):
        """Stand the pour target on the real cell's electronic balance.

        SDL_SCALE_PAN_XY="0.520,0.320" gives the centre of the weighing pan, in
        metres, which is where the rig is actually measured -- a vessel stands
        on the pan, so that is the point the tag reading describes. The balance
        BODY is then placed from it (the pan is off-centre along the long axis,
        which faces the robot), and the flask is stood on the pan rather than on
        the bench.

        Unset by default, so the nominal scenes are untouched. Pair it with the
        "transfer_real" environment, which is what puts the balance into the
        planner's collision world -- placing the prim here without that gives a
        simulator with an obstacle the planner cannot see.
        """
        spec = os.environ.get("SDL_SCALE_PAN_XY", "").strip()
        if not spec:
            self._scale_pose = None
            return
        try:
            pan = [float(v) for v in spec.split(",")]
        except ValueError:
            raise ValueError("SDL_SCALE_PAN_XY=%r is not x,y" % spec)
        if len(pan) != 2:
            raise ValueError("SDL_SCALE_PAN_XY=%r needs exactly x,y" % spec)

        scale_dims, scale_pose_from_pan, top = _SCALE_SRC()
        self._pan_xy = (pan[0], pan[1])
        dims = scale_dims()
        (cx, cy), yaw = scale_pose_from_pan(pan)
        half = yaw / 2.0
        dz = float(getattr(self, "_bench_dz", 0.0))
        self._scale_pose = dict(
            dims=dims,
            position=np.array([cx, cy, dz + dims[2] / 2.0]),
            orientation=np.array([math.cos(half), 0.0, 0.0, math.sin(half)]),
        )
        self.default_positions["scale"] = self._scale_pose["position"]
        self.default_orientations["scale"] = self._scale_pose["orientation"]

        # The target vessel stands ON the pan, at its centre: its bottom is the
        # pan top, not the bench.
        target = self.target_vessel
        flask_h = float(_FOOTPRINT_SRC(target)[2])
        self.default_positions[target] = np.array(
            [pan[0], pan[1], dz + top + flask_h / 2.0])
        print("[Task] balance: pan=(%.4f, %.4f) body centre=(%.4f, %.4f) "
              "yaw=%.1fdeg dims=%s top=%.3f m"
              % (pan[0], pan[1], cx, cy, math.degrees(yaw), dims, top))
        print("[Task] %s stands on the pan at z=%.4f (bench would be %.4f)"
              % (target, dz + top + flask_h / 2.0, dz + flask_h / 2.0))

    def _apply_measured_layout(self):
        """Place named movables at poses MEASURED on the real cell.

        SDL_LAYOUT_XY="beaker:0.585,-0.299;flask:0.763,0.321" (metres), with an
        optional third value for yaw in degrees. Applied after any seeded
        randomization, so it overrides it for the objects it names and leaves
        the rest alone.

        Only x and y are taken. The real cell reports a vessel's pose from an
        AprilTag on a mount, so its z describes the tag, not the vessel, and the
        two differ by the mount height; the vessel here is simply stood on the
        bench, z = dims_z / 2, which is what every other placement in this file
        does and what the planner's surface constraints assume.

        The robot prim sits at the world origin and base_link is directly above
        it, so a measurement expressed in base_link shares the world frame's x
        and y and needs no transform -- only z differs, by base_link's 0.0455 m.
        """
        self._apply_bench_offset()
        self._apply_scale_rig()
        spec = os.environ.get("SDL_LAYOUT_XY", "").strip()
        if not spec:
            self._apply_beaker_riser()
            self._stand_vessels()
            self._apply_tag_plates()
            self._print_effective_layout()
            return
        for item in spec.split(";"):
            item = item.strip()
            if not item:
                continue
            try:
                name, vals = item.split(":", 1)
                nums = [float(v) for v in vals.split(",")]
            except ValueError:
                raise ValueError(
                    "SDL_LAYOUT_XY entry %r is not name:x,y[,yaw_deg]" % item)
            name = name.strip()
            if name not in self.default_positions:
                raise ValueError(
                    "SDL_LAYOUT_XY names %r, which is not one of %s"
                    % (name, sorted(self.default_positions)))
            if len(nums) not in (2, 3):
                raise ValueError(
                    "SDL_LAYOUT_XY entry %r needs x,y or x,y,yaw_deg" % item)
            z = float(self.default_positions[name][2])
            self.default_positions[name] = np.array([nums[0], nums[1], z])
            if len(nums) == 3:
                half = math.radians(nums[2]) / 2.0
                self.default_orientations[name] = np.array(
                    [math.cos(half), 0.0, 0.0, math.sin(half)])
            print("[Task] measured layout: %-8s xy=(%.4f, %.4f) z=%.4f%s"
                  % (name, nums[0], nums[1], z,
                     " yaw=%.1fdeg" % nums[2] if len(nums) == 3 else ""))
        self._apply_beaker_riser()
        self._stand_vessels()
        self._apply_tag_plates()
        self._print_effective_layout()

    # In-plane bounding radius (circumscribed, = half-diagonal) of each movable's
    # cuTAMP box footprint [dx, dy] -- used for conservative circle-vs-circle
    # non-overlap rejection (holds for ANY yaw). Values match the box colliders
    # spawned in set_object() (which match TAMP/tamp/src/envs/utils.py ENTITIES).
    # Wall thickness of the hollow flask [m]. 3 mm leaves a 64 mm clear opening
    # in the 70 mm outer envelope and is thick enough for stable PhysX contacts.
    FLASK_WALL_M = 0.003
    # Magnetic stir bar [m]. Was a 45 mm cube, whose worst-yaw diagonal (63.6 mm)
    # does not clear the 64 mm opening -- the Stir task was geometrically
    # impossible whatever the vessel. A real PTFE stir bar is about 10 mm across
    # and 30-40 mm long; at 10 mm the worst-yaw need is 14 mm, with wide margin.
    STIR_BAR_DIMS = [0.010, 0.010, 0.035]

    # Vessel geometry comes from the planner's own constants module rather than
    # being repeated here. It was repeated here, and the copies drifted: the
    # simulated glassware kept its authored sizes while the real vessels were
    # bought to different ones, which is what broke replaying a recorded
    # trajectory on the robot. envs.constants has no heavy dependencies, so the
    # simulator can read the same table the planner does.
    @staticmethod
    def _vessel_dims(name):
        import sys as _sys, os as _os
        _src = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                             "..", "..", "..", "TAMP", "tamp", "src")
        _src = _os.path.abspath(_src)
        if _src not in _sys.path:
            _sys.path.insert(0, _src)
        from envs.constants import vessel_dims
        return vessel_dims(name)

    _MOVABLE_FOOTPRINT = {
        # Follow the selected glassware: a footprint smaller than the vessel
        # would let the randomiser place two vessels overlapping. Changing the
        # glassware therefore CHANGES the seeded layouts -- runs under different
        # glassware are not comparable seed for seed.
        "beaker":  tuple(_FOOTPRINT_SRC("beaker")[:2]),
        "flask":   tuple(_FOOTPRINT_SRC("flask")[:2]),
        "beaker2": tuple(_FOOTPRINT_SRC("beaker2")[:2]),
        # Deliberately still the pre-stir-bar 45 mm footprint, NOT STIR_BAR_DIMS.
        # This table only drives the non-overlap rejection during layout
        # sampling, so reserving more space than the object occupies is
        # conservative (it can only add clearance, never miss an overlap), and
        # keeping it fixed means every seeded layout is bit-identical to the ones
        # the earlier batches were measured on.
        "magnet":  (0.045, 0.045),
        "box":     (0.108, 0.108),
        "stirrer": (0.18, 0.18),
    }
    # Objects randomized when SDL_SEED is set (fixed order => deterministic RNG
    # draw sequence). table/box_goal (goal tray) stay fixed like the goal region.
    # beaker2 sits in the flask's slot and only one of the two is ever in a
    # scene, so either scene draws the same sequence for the objects after it.
    _RANDOMIZE_ORDER = ["beaker", "flask", "beaker2", "magnet", "box", "stirrer"]

    # Per-tool correction to the shared home arm configuration, applied on top of
    # the (optionally seeded) home in set_robot().
    #
    # The shared home folds the elbow back (j3 = -2.18 rad), which parks the tool
    # close to the shoulder. Measured with cuRobo's own start-state check on the
    # fr5_dh3 model: at the shared home the 3-finger gripper's finger1 links and
    # 'shoulder_link' are inside each other's self-collision buffers, so the home
    # sits ON the self-collision boundary -- the COMMANDED home passes for all 30
    # seeds, but the pose the arm actually settles at does not (seed 0's logged
    # joint state checks INVALID_START_STATE_SELF_COLLISION, constraint 1.3111),
    # and cuRobo then refuses to plan the very first motion segment. That made the
    # Stir task unplannable for every seed. fr5, fr5_ag95 and fr5_vgc10 all have
    # margin here (0/600 infeasible under the same noise), so this is scoped to
    # dh3 rather than changing the shared home for every tool.
    #
    # +0.10 rad on j3 (5.7 deg, unfolding the elbow) is the smallest offset tested
    # that is clean at every noise level: 0/450 infeasible over the 30 seeded homes
    # with +/-10, +/-20 and +/-40 mrad of tracking noise, versus 4-5/450 at zero
    # offset. 0.15/0.20/0.30 rad are equally clean, so the margin is not knife-edge.
    _TOOL_HOME_OFFSET = {
        "dh3": np.array([0.0, 0.0, 0.10, 0.0, 0.0, 0.0]),
    }

    def tool_home_offset(self, tool):
        """Per-tool correction to the shared home arm configuration [rad, 6]."""
        return np.asarray(
            self._TOOL_HOME_OFFSET.get(tool, np.zeros(6)), dtype=float
        )

    _POS_JITTER_M = 0.05          # +/- position jitter [m] about the nominal cell
    _YAW_RANGE_RAD = np.pi        # +/- yaw range [rad] (== +/-180 deg)
    _ROBOT_JITTER_RAD = np.deg2rad(10.0)   # +/- per-arm-joint jitter [rad]
    _OVERLAP_MARGIN_M = 0.01      # extra clearance between movable footprints [m]
    _BASE_KEEPOUT_M = 0.15        # keep-out radius around the robot base (origin)
    _WORKSPACE_HALF_M = 0.70      # |x|,|y| must stay within this (table is 0.75)
    _MAX_RESAMPLE = 300           # resample tries before falling back to nominal

    @staticmethod
    def _bounding_radius(dims_xy):
        return 0.5 * float(np.hypot(dims_xy[0], dims_xy[1]))

    # The tag plate is a 0.1 m square; at an arbitrary yaw its half-extent is
    # half the diagonal. The vessels' VISUAL glass is what covers a neighbouring
    # tag and is wider than their colliders (flask +/-0.069 m against a 0.07 m
    # box), so the clearance test uses whichever is larger.
    _TAG_PLATE_HALF_M = 0.05 * np.sqrt(2.0)
    _TAG_OFFSET_M = 0.15
    _VISUAL_RADIUS_M = {"beaker": 0.051, "flask": 0.069, "beaker2": 0.051}

    def _clear_tag_angle(self, name, step_deg=2.0):
        """World angle for `name`'s tag plate that clears every other object.

        Returns the local angle to author (world angle minus the vessel's own
        yaw), or None if the vessel is not placed. Over the 30 seeded layouts a
        clearing angle exists for both vessels on every seed, the tightest
        margin being 0.106 m.
        """
        if name not in self.default_positions:
            return None
        here = np.asarray(self.default_positions[name], dtype=float)
        others = []
        for other, pos in self.default_positions.items():
            if other == name or other not in self._MOVABLE_FOOTPRINT:
                continue
            r = self._bounding_radius(self._MOVABLE_FOOTPRINT[other])
            r = max(r, self._VISUAL_RADIUS_M.get(other, 0.0))
            others.append((float(pos[0]), float(pos[1]), r))

        best, best_margin = None, -1e9
        for deg in np.arange(0.0, 360.0, step_deg):
            th = np.deg2rad(deg)
            px = here[0] + self._TAG_OFFSET_M * np.cos(th)
            py = here[1] + self._TAG_OFFSET_M * np.sin(th)
            if abs(px) > self._WORKSPACE_HALF_M or abs(py) > self._WORKSPACE_HALF_M:
                continue
            if np.hypot(px, py) < self._BASE_KEEPOUT_M + self._TAG_PLATE_HALF_M:
                continue
            margin = min((np.hypot(px - ox, py - oy)
                          - (self._TAG_PLATE_HALF_M + r))
                         for ox, oy, r in others) if others else 9.0
            if margin > best_margin:
                best_margin, best = margin, th
        if best is None:
            return None
        quat = self.default_orientations.get(name)
        yaw = 0.0 if quat is None else float(
            2.0 * np.arctan2(quat[3], quat[0]))
        print("[Task]   tag mount for %-7s world %6.1f deg, clearance %.3f m"
              % (name, np.rad2deg(best), best_margin))
        return float(best - yaw)

    @staticmethod
    def _yaw_quat(yaw):
        """Scalar-first (w, x, y, z) quaternion for a yaw rotation about +Z."""
        return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])

    def _randomize_layout(self, seed):
        """Deterministically perturb the movable objects + robot home from `seed`.

        RNG: numpy Generator (PCG64) via np.random.default_rng(seed). All draws
        are issued in a FIXED program order (robot arm first, then each movable
        in _RANDOMIZE_ORDER), so a given seed always yields an identical layout
        regardless of how many overlap-resamples occur.

        Ranges (per the paper's randomization spec):
          * object (x, y): nominal +/- _POS_JITTER_M (5 cm), uniform, z unchanged
          * object yaw   : uniform in +/- _YAW_RANGE_RAD (+/-180 deg)
          * robot arm    : each of the 6 joints, home +/- _ROBOT_JITTER_RAD (10 deg)

        Constraints (rejection-sampled per object, up to _MAX_RESAMPLE tries):
          * inside the workspace: |x|,|y| <= _WORKSPACE_HALF_M
          * clear of the robot base: center-to-origin > _BASE_KEEPOUT_M + radius
          * non-overlapping with already-placed movables: center distance
            > r_i + r_j + _OVERLAP_MARGIN_M (circumscribed radii => any-yaw safe)
        If an object cannot be placed within the try budget it falls back to its
        nominal (x, y) (still deterministic). box_goal / table are never moved.
        """
        rng = np.random.default_rng(seed)

        # --- robot initial config: home +/- 10 deg per arm joint ---------------
        arm_jitter = rng.uniform(-self._ROBOT_JITTER_RAD, self._ROBOT_JITTER_RAD, size=6)
        self._home_arm = self._nominal_home_arm + arm_jitter

        # --- movable object (x, y) + yaw --------------------------------------
        placed = {}  # name -> (x, y, radius) accepted so far
        for name in self._RANDOMIZE_ORDER:
            if name not in self.default_positions:
                continue
            nominal = np.asarray(self.default_positions[name], dtype=float)
            radius = self._bounding_radius(self._MOVABLE_FOOTPRINT[name])

            chosen_xy = None
            for _ in range(self._MAX_RESAMPLE):
                dx, dy = rng.uniform(-self._POS_JITTER_M, self._POS_JITTER_M, size=2)
                x, y = nominal[0] + dx, nominal[1] + dy
                # workspace bound (stay on the table)
                if abs(x) > self._WORKSPACE_HALF_M or abs(y) > self._WORKSPACE_HALF_M:
                    continue
                # robot-base keep-out
                if np.hypot(x, y) < self._BASE_KEEPOUT_M + radius:
                    continue
                # pairwise non-overlap with already-placed movables
                ok = True
                for (px, py, pr) in placed.values():
                    if np.hypot(x - px, y - py) < (radius + pr + self._OVERLAP_MARGIN_M):
                        ok = False
                        break
                if ok:
                    chosen_xy = (x, y)
                    break

            if chosen_xy is None:
                # Could not satisfy constraints within the budget: keep nominal
                # xy (deterministic) so the scene is still valid; report it.
                chosen_xy = (float(nominal[0]), float(nominal[1]))
                print(f"[Task] SDL_SEED={seed}: '{name}' fell back to nominal xy "
                      f"(no non-overlapping sample in {self._MAX_RESAMPLE} tries).")

            yaw = float(rng.uniform(-self._YAW_RANGE_RAD, self._YAW_RANGE_RAD))
            self.default_positions[name] = np.array([chosen_xy[0], chosen_xy[1], nominal[2]])
            self.default_orientations[name] = self._yaw_quat(yaw)
            placed[name] = (chosen_xy[0], chosen_xy[1], radius)

        # Log the resolved layout (real, not asserted) so each run self-documents.
        print(f"[Task] SDL_SEED={seed} randomized layout:")
        print(f"[Task]   home_arm(rad) = {np.round(self._home_arm, 4).tolist()}")
        for name in self._RANDOMIZE_ORDER:
            if name in self.default_positions:
                p = self.default_positions[name]; o = self.default_orientations[name]
                yaw_deg = np.rad2deg(2.0 * np.arctan2(o[3], o[0]))
                print(f"[Task]   {name:8s} xy=({p[0]:.4f},{p[1]:.4f}) yaw={yaw_deg:.1f}deg")
    
    def set_up_scene(self, scene: Scene) -> None:
        super().set_up_scene(scene)

        # scene.add_default_ground_plane(z_position=-0.72)
        
        add_reference_to_stage(
            usd_path=os.path.join(ASSET_PATH, "lab", "world.usd"),
            prim_path="/World/background"
        )
        self.backgound = SingleXFormPrim(
            prim_path="/World/background",
            name="background"
        )
        self.backgound.set_world_pose(
            position=[0.0, 0.0, -0.71],
            orientation=[1, 0, 0, 0],
        )

        self.set_object(self.current_positions, self.current_orientations)
        self.set_robot(self.desired_tool)
        self.set_camera()
    

    def set_robot(self, desired_tool = None) -> FR5:

        if desired_tool is None:
            desired_tool = "empty"
        else:
            desired_tool = desired_tool.lower()

        if desired_tool == "empty":

            robot_asset_path = os.path.join(ASSET_PATH, "robot", "dcp_description", "usd", "fr5", "fr5.usd")
            robot_prim_path = find_unique_string_name(
                initial_name=self._robot_prim_path, is_unique_fn=lambda x: not is_prim_path_valid(x)
            )
            robot_name = find_unique_string_name(
                initial_name=self._robot_name, is_unique_fn=lambda x: not self.scene.object_exists(x)
            )

            self._robot = FR5(
                prim_path=robot_prim_path,
                name=robot_name,
                usd_path=robot_asset_path,
                end_effector_prim_name="wrist3_link",
            )
            self._robot.joints_default_state = np.array([
                0.0, -1.05, -2.18, -1.57, 1.57, 0.0, # Arm joint position
            ])

            self.gripper_ag95.set_visibility(True)
            self.gripper_vgc10.set_visibility(True)
            self.gripper_dh3.set_visibility(True)

        elif desired_tool == "ag95":
            robot_asset_path = os.path.join(ASSET_PATH, "robot", "dcp_description", "usd", "fr5_ag95", "fr5_ag95.usd")
            robot_prim_path = find_unique_string_name(
                initial_name=self._robot_prim_path, is_unique_fn=lambda x: not is_prim_path_valid(x)
            )
            robot_name = find_unique_string_name(
                initial_name=self._robot_name, is_unique_fn=lambda x: not self.scene.object_exists(x)
            )

            self._robot = FR5(
                prim_path=robot_prim_path,
                name=robot_name,
                usd_path=robot_asset_path,
                end_effector_prim_name="gripper_finger2_finger_tip_link",
                gripper_dof_names=["gripper_finger1_joint"],
                use_mimic_joints=True,
                gripper_open_position=np.array([0.0]),
                gripper_closed_position=np.array([0.6524]),
                deltas = np.array([-0.6524/5]) / get_stage_units(),
            )
            _apply_gripper_flange(robot_prim_path)
            self._robot.joints_default_state = np.array([
                0.0, -1.05, -2.18, -1.57, 1.57, 0.0, # Arm joint position
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # Gripper joint position
            ])
            self.gripper_ag95.set_visibility(False)
            
        elif desired_tool == "vgc10":
            robot_asset_path = os.path.join(ASSET_PATH, "robot", "dcp_description", "usd", "fr5_vgc10", "fr5_vgc10.usd")
            robot_prim_path = find_unique_string_name(
                initial_name=self._robot_prim_path, is_unique_fn=lambda x: not is_prim_path_valid(x)
            )
            robot_name = find_unique_string_name(
                initial_name=self._robot_name, is_unique_fn=lambda x: not self.scene.object_exists(x)
            )

            self._robot = FR5(
                prim_path=robot_prim_path,
                name=robot_name,
                usd_path=robot_asset_path,
                end_effector_prim_name="suction",
                is_surface_gripper=True,
                surface_gripper_path=robot_prim_path + "/SurfaceGripper",
            )

            self._robot.joints_default_state = np.array([
                0.0, -1.05, -2.18, -1.57, 1.57, 0.0, # Arm joint position
            ])
            self.gripper_vgc10.set_visibility(False)

        elif desired_tool == "dh3":
            robot_asset_path = os.path.join(ASSET_PATH, "robot", "dcp_description", "usd", "fr5_dh3", "fr5_dh3.usd")
            robot_prim_path = find_unique_string_name(
                initial_name=self._robot_prim_path, is_unique_fn=lambda x: not is_prim_path_valid(x)
            )
            robot_name = find_unique_string_name(
                initial_name=self._robot_name, is_unique_fn=lambda x: not self.scene.object_exists(x)
            )

            self._robot = FR5(
                prim_path=robot_prim_path,
                name=robot_name,
                usd_path=robot_asset_path,
                end_effector_prim_name="finger3_tip_link",
                gripper_dof_names=["finger1_joint"],
                use_mimic_joints=True,
                gripper_open_position=np.array([0.0]),
                gripper_closed_position=np.array([1.16]),
                deltas = np.array([-1.16/5]) / get_stage_units()
            )
            self._robot.joints_default_state = np.array([
                0.0, -1.05, -2.18, -1.57, 1.57, 0.0, # Arm joint position
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, # Gripper joint position
            ])
            self.gripper_dh3.set_visibility(False)

        else:
            raise ValueError("Available Grippers are only 'empty', 'ag95', 'vgc10', 'dh3'")

        # Apply the (optionally SDL_SEED-randomized) initial arm configuration to
        # the first 6 DOFs; any gripper DOFs keep their default 0.0. When
        # SDL_SEED is unset, self._home_arm == self._nominal_home_arm, so this is
        # a no-op that reproduces the original hard-coded home exactly.
        jd = np.asarray(self._robot.joints_default_state, dtype=float)
        home_arm = self._home_arm + self._TOOL_HOME_OFFSET.get(
            desired_tool, np.zeros(6)
        )
        jd[:6] = home_arm
        self._robot.joints_default_state = jd
        if desired_tool in self._TOOL_HOME_OFFSET:
            print(f"[Task]   home_arm(rad) for '{desired_tool}' (tool offset applied) "
                  f"= {np.round(home_arm, 4).tolist()}")

        self.current_tool = desired_tool

        self.scene.add(self._robot)

        return self._robot
    
    def set_object(self, current_positions = None, current_orientations = None) -> FR5:

        if current_positions is None:
            current_positions = self.default_positions
            current_orientations = self.default_orientations

        # spawn table
        self.table = self.scene.add(
            FixedCuboid(
                prim_path="/World/table",
                name="table",
                position=current_positions["table"],
                orientation=current_orientations["table"],
                scale=np.array([1.5, 1.5, 0.02]),
                size=1.0,
                color=np.array([0.922, 0.769, 0.569])
            )
        )

        # spawn stirrer -- box collider matching cuTAMP dims [0.18,0.18,0.09]
        # (resolves the triangle-mesh -> convexHull fallback on heat_device meshes)
        stirrer_usd_path = os.path.join(ASSET_PATH, "lab", "stirrer.usd")
        self.stirrer = create_box_collider_rigid(
            usd_path=stirrer_usd_path, prim_path="/World/stirrer", name="stirrer",
            position=current_positions["stirrer"],
            orientation=current_orientations["stirrer"],
            dims=[0.18, 0.18, 0.09],
        )
        self.scene.add(self.stirrer)

        # spawn beaker -- box collider matching cuTAMP dims [0.05,0.05,0.135]
        beaker_usd_path = os.path.join(ASSET_PATH, "lab", "beaker.usd")
        self.beaker = create_box_collider_rigid(
            usd_path=beaker_usd_path, prim_path="/World/beaker", name="beaker",
            position=current_positions["beaker"],
            orientation=current_orientations["beaker"],
            dims=self._vessel_dims("beaker"),
        )
        self.scene.add(self.beaker)

        # spawn flask -- OPEN-TOPPED box collider, outer envelope matching cuTAMP
        # dims [0.07,0.07,0.12]. It has to be hollow because the Stir task drops a
        # stir bar into it: with the previous solid box the bar came to rest at
        # exactly (mouth + its own half-height) on every seed, i.e. on the lid, and
        # the "stir bar inside the vessel" terminal condition could never occur.
        # The outer envelope is unchanged, so the planner's Cuboid model of the
        # flask and every external contact stay exactly as before; only the
        # interior becomes real. FLASK_WALL_M gives a 64 mm clear opening.
        #
        # With SDL_TARGET_VESSEL=beaker2 the second beaker is spawned in its
        # place, drawn with the beaker asset and hollow like the flask so the
        # pour target has a real opening. self.flask is then None.
        self.flask = None
        self.beaker2 = None
        if self.target_vessel == "flask":
            flask_usd_path = os.path.join(ASSET_PATH, "lab", "flask.usd")
            self.flask = create_hollow_box_collider_rigid(
                usd_path=flask_usd_path, prim_path="/World/flask", name="flask",
                position=current_positions["flask"],
                orientation=current_orientations["flask"],
                dims=self._vessel_dims("flask"), wall=self.FLASK_WALL_M,
            )
            self.scene.add(self.flask)
        else:
            self.beaker2 = create_hollow_box_collider_rigid(
                usd_path=beaker_usd_path, prim_path="/World/beaker2", name="beaker2",
                position=current_positions["beaker2"],
                orientation=current_orientations["beaker2"],
                dims=self._vessel_dims("beaker2"), wall=self.FLASK_WALL_M,
            )
            self.scene.add(self.beaker2)
        # The obstacle beakers: the beaker asset, hollow like beaker2, where
        # perception put them (a real object the arm can knock, not a phantom).
        for name in getattr(self, "obstacle_beakers", ()):
            setattr(self, name, create_hollow_box_collider_rigid(
                usd_path=beaker_usd_path, prim_path="/World/%s" % name, name=name,
                position=current_positions[name],
                orientation=current_orientations[name],
                dims=self._vessel_dims(name), wall=self.FLASK_WALL_M,
            ))
            self.scene.add(getattr(self, name))
            print("[Task] obstacle beaker prim at /World/%s" % name)

        # spawn magnet -- BOX collider matching cuTAMP dims [0.045,0.045,0.03]
        # (TAMP/tamp/src/envs/utils.py ENTITIES["magnet"] is a Cuboid, and the
        # magnet/stir-bar is a grasp candidate for dh3). cuTAMP plans EVERY
        # entity as a box, so the sim collider must be a box too for plan/grasp
        # self-consistency (REFACTOR.md III MINOR / II-2). This procedural stir
        # bar has no visual USD to strip, so -- unlike beaker/flask/box which use
        # object.create_box_collider_rigid on a referenced USD -- a DynamicCuboid
        # (box visual + matching box collider) is the right box primitive here.
        # size=1.0 * scale = full extents (same convention as the table above);
        # z=0.015 (=0.03/2) already rests the box on the table top; mass=0.1
        # matches the other movable box colliders.
        self.magnet = self.scene.add(
            DynamicCuboid(
                prim_path="/World/magnet",
                name="magnet",
                position=current_positions["magnet"],
                orientation=current_orientations["magnet"],
                scale=np.array(self.STIR_BAR_DIMS),
                size=1.0,
                color=np.array([0.0, 0.0, 1.0]),
                mass=0.1,
            )
        )

        # spawn box -- box collider matching cuTAMP dims [0.108,0.108,0.08]
        # (resolves the triangle-mesh -> convexHull fallback on the FluidBottle mesh)
        box_usd_path = os.path.join(ASSET_PATH, "lab", "bottle", "FluidBottle.usd")
        self.box = create_box_collider_rigid(
            usd_path=box_usd_path, prim_path="/World/box", name="box",
            position=current_positions["box"],
            orientation=current_orientations["box"],
            dims=[0.108, 0.108, 0.08],
        )
        self.scene.add(self.box)

        # --- AprilTag render fix (perception, R1#1) ---------------------------
        # The tag plates ship inside the vessel assets as thin quads lying on the
        # table 0.15 m from the vessel (see perception_manager's tag_to_object_).
        # flask.usd places its quad at a local z that lands the plate exactly on
        # the table plane (world z = -0.000) while beaker.usd's clears it by
        # 5 mm, so the flask tag is coplanar with the table top, never renders,
        # and is never detected.  Lift any tag that sits below SDL_TAG_Z_MIN to
        # that height; repaired here so the vendored assets stay untouched.
        # A lifted tag changes the tag->object vector perception_manager applies,
        # so keep its tag_to_object_ z in step with the world z printed below.
        _tag_z_min = float(os.environ.get("SDL_TAG_Z_MIN", "0.005"))
        # "raise" lifts the plate above the glassware (default; keeps yaw),
        # "clear" swings it to the clearest bearing (loses yaw), "yaw" is the
        # asset's own behaviour, kept for the occlusion sensitivity analysis.
        _tag_mount = os.environ.get("SDL_TAG_MOUNT", "raise").strip()
        # Per vessel, from perception_manager/config/tag_mount.yaml (which the
        # fusion's tag->object offset also reads); SDL_TAG_HEIGHT sets both.
        import yaml as _yaml
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                               "perception", "perception_manager", "config",
                               "tag_mount.yaml")) as _fh:
            _tag_heights = {k: float(v) for k, v in _yaml.safe_load(_fh).items()}
        if os.environ.get("SDL_TAG_HEIGHT"):
            _tag_heights = dict.fromkeys(_tag_heights, float(os.environ["SDL_TAG_HEIGHT"]))
        from pxr import Gf, UsdGeom as _UG
        from isaacsim.core.utils.stage import get_current_stage as _gcs
        for _nm in ("beaker", self.target_vessel):
            for _tid in ("00", "01"):
                _tp = "/World/%s/visual/apriltag_%s" % (_nm, _tid)
                _pr = _gcs().GetPrimAtPath(_tp)
                if not (_pr and _pr.IsValid()):
                    continue
                _xf = _UG.Xformable(_pr)
                _ops = {o.GetOpName(): o for o in _xf.GetOrderedXformOps()}
                _tr = _ops.get("xformOp:translate")
                _wz = _xf.ComputeLocalToWorldTransform(0.0).Transform(
                    Gf.Vec3d(0.0, 0.0, 0.0))[2]
                if _tr is not None and _wz < _tag_z_min:
                    _v = _tr.Get()
                    _tr.Set((_v[0], _v[1], _v[2] + (_tag_z_min - _wz)))
                    _wz2 = _xf.ComputeLocalToWorldTransform(0.0).Transform(
                        Gf.Vec3d(0.0, 0.0, 0.0))[2]
                    _wz = _wz2
                # --- mounting direction (perception, R1#1) --------------
                # The plate is authored 0.15 m along the vessel's OWN local +x,
                # so its world direction follows the vessel's randomized yaw.
                # Near +/-90 deg that swings the plate underneath the other
                # vessel, whose visual glass reaches +/-0.069 m -- twice its
                # 0.07 m collider -- and the neighbour's body or base disc then
                # covers the tag's data cells. Measured over the 30 seeded
                # layouts, 16 of the 60 vessel-seeds put a plate on top of
                # something, which is what the detection misses are.
                #
                # SDL_TAG_MOUNT="clear" instead picks the mounting direction
                # that maximises clearance from every other object, as one would
                # when siting a marker on a real bench; "yaw" keeps the authored
                # behaviour for the occlusion sensitivity analysis. The plate
                # stays rigidly attached and is rotated with the offset, so its
                # own +x still points away from the vessel and
                # perception_manager's tag_to_object_ = (-0.15, 0, z) is
                # unchanged.
                if _tag_mount == "raise":
                    # Mount the plate on a post above the bench. The vessels are
                    # 0.12-0.135 m tall and the cameras look down at about 50
                    # deg, so a plate above the tallest vessel cannot be covered
                    # by a neighbour's body whatever the layout -- the clearance
                    # is by construction rather than by search, and because the
                    # plate keeps the vessel's own yaw the tag still measures
                    # it. The only calibration this costs is the tag->object z,
                    # one constant per vessel, like the tag's edge length.
                    if _tr is not None:
                        # tag_mount.yaml names beaker and flask; beaker2 is the
                        # same beaker asset, so it takes the beaker's height (a
                        # missing key stopped every two-beaker boot here).
                        _h = _tag_heights.get(_nm, _tag_heights["beaker"])
                        _v = _tr.Get()
                        _tr.Set((_v[0], _v[1], _v[2] + (_h - _wz)))
                        _wz = _h
                elif _tag_mount == "clear":
                    _phi = self._clear_tag_angle(_nm)
                    if _phi is not None and _tr is not None:
                        _v = _tr.Get()
                        _rad = float(np.hypot(_v[0], _v[1])) or 0.15
                        _tr.Set((_rad * float(np.cos(_phi)),
                                 _rad * float(np.sin(_phi)), _v[2]))
                        _or = _ops.get("xformOp:orient")
                        if _or is not None:
                            # match the attribute's own precision (Quatf/Quatd)
                            _qc = type(_or.Get()) if _or.Get() is not None \
                                else Gf.Quatf
                            _or.Set(_qc(float(np.cos(_phi / 2.0)), 0.0, 0.0,
                                        float(np.sin(_phi / 2.0))))
                _wc = _xf.ComputeLocalToWorldTransform(0.0).Transform(
                    Gf.Vec3d(0.0, 0.0, 0.0))
                print("[Task]   tag %s world=(%.4f,%.4f,%.4f) mount=%s"
                      % (_tp, _wc[0], _wc[1], _wc[2], _tag_mount))

        # spawn box_goal -- STATIC goal tray. A static collider (no rigid body)
        # needs no mass/inertia, removing the previous PhysX
        # 'negative mass / invalid inertia' warning. Box collider matches
        # cuTAMP dims [0.15,0.15,0.01]. (REFACTOR II-2 fix #1)
        box_goal_usd_path = os.path.join(ASSET_PATH, "lab", "tray.usd")
        self.box_goal = create_box_collider_static(
            usd_path=box_goal_usd_path, prim_path="/World/box_goal", name="box_goal",
            position=current_positions["box_goal"],
            orientation=current_orientations["box_goal"],
            dims=[0.15, 0.15, 0.01],
        )
        self.scene.add(self.box_goal)

        # spawn the electronic balance, when the run describes one. Static: it
        # is furniture, and the planner sees it as an obstacle through the
        # "transfer_real" environment. The prim lives at /World/scale so the
        # TAMP server's GetEntityState finds it the way it finds every other
        # entity -- no separate channel for the pose.
        if getattr(self, "_scale_pose", None) is not None:
            self.scale_prim = create_box_static(
                prim_path="/World/scale", name="scale",
                position=self._scale_pose["position"],
                orientation=self._scale_pose["orientation"],
                dims=self._scale_pose["dims"],
            )
            self.scene.add(self.scale_prim)
            print("[Task] balance prim at /World/scale")

        if getattr(self, "_riser_pose", None) is not None:
            self.riser_prim = create_box_static(
                prim_path="/World/riser", name="riser",
                position=self._riser_pose["position"],
                orientation=self._riser_pose["orientation"],
                dims=self._riser_pose["dims"],
            )
            self.scene.add(self.riser_prim)
            print("[Task] riser prim at /World/riser")
        for name, plate in sorted(getattr(self, "_tag_plates", {}).items()):
            self.scene.add(create_box_static(
                prim_path="/World/%s" % name, name=name,
                position=plate["position"], orientation=plate["orientation"],
                dims=plate["dims"], color=(0.15, 0.15, 0.15),
            ))
            print("[Task] tag plate prim at /World/%s" % name)
        for name, (centre, dims) in sorted(getattr(self, "rack_boxes", {}).items()):
            self.scene.add(create_box_static(
                prim_path="/World/%s" % name, name=name,
                position=np.array(centre), orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                dims=list(dims), color=(0.45, 0.45, 0.6),
            ))
            print("[Task] tool rack prim at /World/%s, %s" % (name, list(dims)))
        dz_r = float(getattr(self, "_bench_dz", 0.0))
        for name, (xy, (dx, dy, h)) in sorted(getattr(self, "extra_risers", {}).items()):
            self.scene.add(create_box_static(
                prim_path="/World/%s" % name, name=name,
                position=np.array([xy[0], xy[1], dz_r + h / 2.0]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                dims=[dx, dy, h], color=(0.35, 0.35, 0.35),
            ))
            print("[Task] riser prim at /World/%s, %s" % (name, [dx, dy, h]))

        # spawn gripper visual
        gripper_visual_asset_path = os.path.join(ASSET_PATH, "robot", "dcp_description", "usd", "gripper_visual")
        # ag95
        add_reference_to_stage(
            usd_path=os.path.join(gripper_visual_asset_path, "ag95", "ag95.usd"),
            prim_path="/World/gripper_visual/gripper_ag95"
        )
        self.gripper_ag95 = SingleXFormPrim(
            prim_path="/World/gripper_visual/gripper_ag95",
            name="gripper_ag95"
        )
        self.gripper_ag95.set_world_pose(
            position=[-0.6, -0.4, 0.25],
            orientation=[0, 0, 1, 0],
        )
        # vgc10
        add_reference_to_stage(
            usd_path=os.path.join(gripper_visual_asset_path, "vgc10", "vgc10.usd"),
            prim_path="/World/gripper_visual/gripper_vgc10"
        )
        self.gripper_vgc10 = SingleXFormPrim(
            prim_path="/World/gripper_visual/gripper_vgc10",
            name="gripper_vgc10"
        )
        self.gripper_vgc10.set_world_pose(
            position=[-0.6, 0.0, 0.25],
            orientation=[0, 0, 1, 0],
        )
        # dh3
        add_reference_to_stage(
            usd_path=os.path.join(gripper_visual_asset_path, "dh3", "dh3.usd"),
            prim_path="/World/gripper_visual/gripper_dh3"
        )
        self.gripper_dh3 = SingleXFormPrim(
            prim_path="/World/gripper_visual/gripper_dh3",
            name="gripper_dh3"
        )
        self.gripper_dh3.set_world_pose(
            position=[-0.6, 0.4, 0.25],
            orientation=[0, 0, 1, 0],
        )
        # gripper_base_link xform
        self.gripper_base_ag95 = SingleXFormPrim(
            prim_path="/World/gripper_visual/gripper_ag95/gripper_base_link",
            name="gripper_base_ag95"
        )
        self.gripper_base_vgc10 = SingleXFormPrim(
            prim_path="/World/gripper_visual/gripper_vgc10/gripper_base_link",
            name="gripper_base_vgc10"
        )
        self.gripper_base_dh3 = SingleXFormPrim(
            prim_path="/World/gripper_visual/gripper_dh3/gripper_base_link",
            name="gripper_base_dh3"
        )
        self.create_gripper_stand()


    #: A camera carried on the arm, in the paper's scene since 09-30. The two
    #: FIXED cell cameras cannot see a tag another object covers, and the
    #: recovery scan (tamp_server RECOVERY_SCAN) moves this camera to a view
    #: that does. SDL_WRIST_CAMERA=0 removes it.
    WRIST_CAMERA = os.environ.get("SDL_WRIST_CAMERA", "1") == "1"
    #: Where the camera sits on wrist3_link and which way it looks, from
    #: perception/perception_manager/config/wrist_camera.yaml -- the D435's
    #: optical frame on the printed mount, which the perception launch publishes
    #: as the wrist3_link -> camera_3 transform, so the rendered view and the
    #: transform its detections go through cannot disagree. The camera prim
    #: carries no collider, so the robot's collision model is unchanged.
    #:
    #: `Camera.__init__` hands `orientation` to `set_local_pose` with its
    #: default camera_axes="world": the rotation is read in Isaac's "world"
    #: camera axes, +X along the view and +Z up, not as the raw USD prim
    #: rotation. (Taking it as raw -- Rx(188 deg) -- turned the camera to look
    #: along wrist3's +X, sideways, instead of down the tool axis: measured as a
    #: horizontal optical axis at the home pose while the tool axis points at the
    #: bench.) So the optical frame (x right, y down, z along the view) becomes
    #: X = z, Y = -x, Z = -y. SDL_WRIST_CAMERA_XYZ / SDL_WRIST_CAMERA_QUAT
    #: (in those world camera axes, w first) override it.
    @staticmethod
    def _wrist_camera_mount():
        import yaml
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                            "perception", "perception_manager", "config", "wrist_camera.yaml")
        with open(path) as fh:
            m = yaml.safe_load(fh)
        r, p, y = [float(v) for v in m["rpy"]]
        cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p), math.sin(p),
                                  math.cos(y), math.sin(y))
        R_opt = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                          [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                          [-sp, cp * sr, cp * cr]])
        R = R_opt @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        # rotation matrix -> (w, x, y, z), branching on the largest component
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            k = 2.0 * math.sqrt(1.0 + tr)
            q = [0.25 * k, (R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k]
        elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
            k = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q = [(R[2, 1] - R[1, 2]) / k, 0.25 * k, (R[0, 1] + R[1, 0]) / k, (R[0, 2] + R[2, 0]) / k]
        elif R[1, 1] >= R[2, 2]:
            k = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q = [(R[0, 2] - R[2, 0]) / k, (R[0, 1] + R[1, 0]) / k, 0.25 * k, (R[1, 2] + R[2, 1]) / k]
        else:
            k = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q = [(R[1, 0] - R[0, 1]) / k, (R[0, 2] + R[2, 0]) / k, (R[1, 2] + R[2, 1]) / k, 0.25 * k]
        return [float(v) for v in m["xyz"]], [float(v) for v in q]

    WRIST_CAMERA_XYZ = None
    WRIST_CAMERA_QUAT = None
    #: Print the wrist camera's measured world-frame optical axis after the arm
    #: reaches its home pose, instead of guessing from a rendered frame.
    WRIST_CAMERA_PROBE = os.environ.get("SDL_WRIST_CAMERA_PROBE", "0") == "1"

    def set_camera(self):
        self.cameras = []
        self.camera_prim_paths = ["/World/camera_1", "/World/camera_2"]
        self.camera_names = ["camera_1", "camera_2"]
        for i in range(2):
            camera = Camera(
                prim_path=f"/World/camera_{i+1}",
                frequency=30,
                resolution=(self.camera_info.width, self.camera_info.height),
                position=self.camera_positions[i],
                orientation=self.camera_orientations[i],
            )
            # Point it at the workspace; this overrides the placeholder
            # orientation above with a look-at built from eye and target.
            set_world_pose_from_view(
                camera, self.camera_positions[i], self.camera_targets[i]
            )
            
            self.cameras.append(camera)

        if self.WRIST_CAMERA:
            self._add_wrist_camera()

    def _add_wrist_camera(self):
        """Mount a camera on the wrist so sweeping the arm moves a viewpoint.

        The prim is a CHILD of wrist3_link, so it inherits the link's transform
        and rides the arm. The mount is given as a LOCAL offset and rotation
        rather than aimed with a world look-at: at scene-setup time the arm has
        not been driven to its home configuration yet -- the wrist sits at
        (-0.82, -0.10, 0.05), behind the base and 50 mm off the bench -- so a
        look-at there would freeze a local transform derived from a pose the
        arm is never in while it works.
        """
        xyz, quat = self._wrist_camera_mount()
        if os.environ.get("SDL_WRIST_CAMERA_XYZ"):
            xyz = [float(v) for v in os.environ["SDL_WRIST_CAMERA_XYZ"].split(",")]
        if os.environ.get("SDL_WRIST_CAMERA_QUAT"):
            quat = [float(v) for v in os.environ["SDL_WRIST_CAMERA_QUAT"].split(",")]
        self.WRIST_CAMERA_XYZ, self.WRIST_CAMERA_QUAT = xyz, quat
        wrist_path = self._robot_prim_path + "/wrist3_link"
        if not is_prim_path_valid(wrist_path):
            print("[Task] wrist camera: %s does not exist; skipping" % wrist_path)
            return
        # Named like the frame its images carry: the TF tree names a prim's
        # frame after the prim, and the AprilTag detector hangs its tag frames
        # off the image's frame_id, so the two have to be the same string.
        cam_path = wrist_path + "/camera_3"
        camera = Camera(
            prim_path=cam_path,
            frequency=30,
            resolution=(self.camera_info.width, self.camera_info.height),
            translation=np.array(self.WRIST_CAMERA_XYZ, dtype=float),
            orientation=np.array(self.WRIST_CAMERA_QUAT, dtype=float),
        )
        self.cameras.append(camera)
        self.camera_prim_paths.append(cam_path)
        self.camera_names.append("camera_3")
        print("[Task] wrist camera mounted: %s, local xyz=%s quat(wxyz)=%s"
              % (cam_path, self.WRIST_CAMERA_XYZ, self.WRIST_CAMERA_QUAT))

    def create_gripper_stand(self):
        asset_path = os.path.join(ASSET_PATH, "lab", "texture", "propile.jpg")
        aluminum_material = OmniPBR(
            prim_path="/World/aluminum_material",
            name="aluminum_material",
            color=np.array([1, 0, 0]),
            texture_path=asset_path,
            texture_scale=[1.0, 1.0],
            # texture_translate=[0.5, 0],
        )
        self.ag95_stand_base = self.scene.add(
            VisualCuboid(
                prim_path="/World/gripper_stand/ag95_stand/base",
                name="ag95_stand_base",
                position=np.array([-0.778, -0.4, 0.082]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                scale=np.array([0.05, 0.05, 0.3]),
                visual_material=aluminum_material,
            )
        )
        self.ag95_stand_arm = self.scene.add(
            VisualCuboid(
                prim_path="/World/gripper_stand/ag95_stand/arm",
                name="ag95_stand_arm",
                position=np.array([-0.70, -0.4, 0.224]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                scale=np.array([0.18, 0.05, 0.01]),
                visual_material=aluminum_material,
            )
        )

        self.vgc10_stand_base = self.scene.add(
            VisualCuboid(
                prim_path="/World/gripper_stand/vgc10_stand/base",
                name="vgc10_stand_base",
                position=np.array([-0.778, 0.0, 0.082]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                scale=np.array([0.05, 0.05, 0.3]),
                visual_material=aluminum_material,
            )
        )
        self.vgc10_stand_arm = self.scene.add(
            VisualCuboid(
                prim_path="/World/gripper_stand/vgc10_stand/arm",
                name="vgc10_stand_arm",
                position=np.array([-0.70, 0.0, 0.224]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                scale=np.array([0.18, 0.05, 0.01]),
                visual_material=aluminum_material,
            )
        )

        self.dh3_stand_base = self.scene.add(
            VisualCuboid(
                prim_path="/World/gripper_stand/dh3_stand/base",
                name="dh3_stand_base",
                position=np.array([-0.778, 0.4, 0.082]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                scale=np.array([0.05, 0.05, 0.3]),
                visual_material=aluminum_material,
            )
        )
        self.dh3_stand_arm = self.scene.add(
            VisualCuboid(
                prim_path="/World/gripper_stand/dh3_stand/arm",
                name="dh3_stand_arm",
                position=np.array([-0.70, 0.4, 0.224]),
                orientation=np.array([1.0, 0.0, 0.0, 0.0]),
                scale=np.array([0.18, 0.05, 0.01]),
                visual_material=aluminum_material,
            )
        )
        

    def get_observations(self) -> Dict:

        self._ee_joint_idx = self._robot.get_dof_index("j6")
        
        # object pose
        table_pos, table_ori = self.table.get_world_pose()
        stirrer_pos, stirrer_ori = self.stirrer.get_world_pose()
        beaker_pos, beaker_ori = self.beaker.get_world_pose()
        target_prim = self.flask if self.flask is not None else self.beaker2
        target_pos, target_ori = target_prim.get_world_pose()
        magnet_pos, magnet_ori = self.magnet.get_world_pose()
        box_pos, box_ori = self.box.get_world_pose()
        box_goal_pos, box_goal_ori = self.box_goal.get_world_pose()

        # gripper base pose
        gripper_base_ag95_pos, gripper_base_ag95_ori = self.gripper_base_ag95.get_world_pose()
        gripper_base_vgc10_pos, gripper_base_vgc10_ori = self.gripper_base_vgc10.get_world_pose()
        gripper_base_dh3_pos, gripper_base_dh3_ori = self.gripper_base_dh3.get_world_pose()

        ft_data = self._robot.get_measured_joint_forces(self._ee_joint_idx)[0]
        scale_data = self.compute_scale_data(
            wrist_angle=self._robot.get_joint_positions(self._ee_joint_idx)[0],
            default_beaker_position=self.default_positions["beaker"],
            current_beaker_position=beaker_pos,
        )
        
        # observation dict
        observations = {
            "current_positions": {
                "table": table_pos,
                "stirrer": stirrer_pos,
                "beaker": beaker_pos,
                self.target_vessel: target_pos,
                "magnet": magnet_pos,
                "box": box_pos,
                "box_goal": box_goal_pos,
            },
            "current_orientations": {
                "table": table_ori,
                "stirrer": stirrer_ori,
                "beaker": beaker_ori,
                self.target_vessel: target_ori,
                "magnet": magnet_ori,
                "box": box_ori,
                "box_goal": box_goal_ori,
            },
            "gripper_base_position": {
                "empty": [0.0, 0.0, 0.0],
                "ag95": gripper_base_ag95_pos.tolist(),
                "vgc10": gripper_base_vgc10_pos.tolist(),
                "dh3": gripper_base_dh3_pos.tolist(),
            },
            "gripper_base_orientation": {
                "empty": [1.0, 0.0, 0.0, 0.0],
                "ag95": gripper_base_ag95_ori.tolist(),
                "vgc10": gripper_base_vgc10_ori.tolist(),
                "dh3": gripper_base_dh3_ori.tolist(),
            },
            "ft_data": ft_data,
            "scale_data": scale_data if scale_data is not None else 0.0,
        }
        # The obstacle beakers too: a tool change rebuilds the scene from these
        # (set_object), and without them it died on KeyError 'beaker3'.
        for name in getattr(self, "obstacle_beakers", ()):
            pos, ori = getattr(self, name).get_world_pose()
            observations["current_positions"][name] = pos
            observations["current_orientations"][name] = ori

        return observations

    def compute_scale_data(self, wrist_angle, default_beaker_position, current_beaker_position):
        try:
            beaker_start_pos = np.array(default_beaker_position)
            beaker_pos = np.array(current_beaker_position)
            beaker_moved_distance = np.linalg.norm(beaker_pos - beaker_start_pos)
        except Exception as e:
            print(f"[Warning] compute_scale_data error: {e}")
            return self.scale_data # 에러 시에도 기존 값 반환 보장

        if beaker_moved_distance <= 0.022:
            self.scale_data = 0.0
            self.max_pour_angle = None
            return self.scale_data # None 대신 self.scale_data (0.0) 반환
            
        if self.max_pour_angle is None:
            # wrist_angle이 배열일 경우 스칼라 값으로 안전하게 추출 (로봇 설정에 따라 인덱스가 다를 수 있음)
            if isinstance(wrist_angle, (np.ndarray, list)):
                 self.max_pour_angle = float(wrist_angle[0]) 
            else:
                 self.max_pour_angle = float(wrist_angle)
            return self.scale_data # None 대신 self.scale_data 반환
        
        # 각도 비교 시에도 스칼라 변환 확인
        current_wrist_angle = float(wrist_angle[0]) if isinstance(wrist_angle, (np.ndarray, list)) else float(wrist_angle)

        if current_wrist_angle > self.max_pour_angle:
            delta_angle = current_wrist_angle - self.max_pour_angle
            flow = delta_angle * self.scale_gain
            self.scale_data += max(0.0, flow)
            self.max_pour_angle = current_wrist_angle
        
        return self.scale_data

    def get_grid_xy(self, name: str) -> Tuple[Optional[float], Optional[float]]:
        """
        그리드 이름을 입력받아 해당 영역의 중심 좌표 (x, y)를 반환합니다.
        """
        if name == "G1": return -0.15, -0.6
        elif name == "G2": return -0.15, 0.6
        elif name == "G3": return 0.15, -0.6
        elif name == "G4": return 0.15, -0.3
        elif name == "G5": return 0.15, 0.0
        elif name == "G6": return 0.15, 0.3
        elif name == "G7": return 0.15, 0.6
        elif name == "G8":  return 0.45, -0.6
        elif name == "G9":  return 0.45, -0.3
        elif name == "G10": return 0.45, 0.0
        elif name == "G11": return 0.45, 0.3
        elif name == "G12": return 0.45, 0.6

        # 정의되지 않은 이름일 경우
        return None, None
