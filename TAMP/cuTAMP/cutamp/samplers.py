# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

from typing import Optional

import roma
import os as _os
import torch
from curobo.geom.types import Obstacle, Cuboid, Mesh
from jaxtyping import Float

from cutamp.utils.common import approximate_goal_aabb, pose_list_to_mat4x4, transform_points
from cutamp.utils.shapes import MultiSphere

# Side-grasp approach inclination band (radians above horizontal). See
# `grasp_side_sampler` for the measurement that picked it.
#
# Overridable in degrees because the band is not only a feasibility knob: it is
# also the end-effector attitude the whole manipulation holds. The inclination
# is fixed when the grasp is sampled and the arm keeps it from the moment the
# fingers close to the moment they open, so a trial's EEF angle to the ground is
# a single number drawn from this band (nine recorded solves at the earlier
# 10-35 deg band gave 10.2 to 34.7 deg, exactly spanning it).
#
# 0-18 deg since 09-29: the paper's SidePick yaw candidates {+-pi/2, +-pi/2.5}
# are a level gripper and one tilted 18 deg, so the band now spans exactly the
# attitudes the paper describes, sampled continuously. It was 10-35 deg, centred
# on the better IK feasibility measured near 30 deg (see the docstring below);
# the lower end of the new band costs some of that, and the planner's cuRobo
# candidates and restarts are what absorb it.
#: Fraction of the feasible pinch-height band to discard from the BOTTOM, so the
#: grasp sits higher up the vessel. 0 = the whole band (the default, and what
#: every measurement so far used); 0.5 = the upper half.
GRASP_H_FRAC = float(_os.environ.get("SDL_GRASP_H_FRAC", "0.0"))

#: How far (m) the side grasp's centre sits OUT from the vessel axis, horizontally,
#: toward the gripper. 0 = on the axis (the default, and what every measurement up to
#: 2026-12-06 used): the jaw line crosses the axis at the grasp frame, 0.17 m out from
#: the AG-95's base, 31 mm short of the closed fingertips. A positive standoff holds the
#: vessel nearer the fingertips. Added 2026-12-06 after the first real grasp that held
#: (seed 2 of run 20261206-213310): the author found it "rather deep".
GRASP_STANDOFF_M = float(_os.environ.get("SDL_GRASP_STANDOFF_M", "0.0"))

BETA_MIN = float(_os.environ.get("SDL_GRASP_BETA_MIN_DEG", "0.0")) * torch.pi / 180.0
BETA_MAX = float(_os.environ.get("SDL_GRASP_BETA_MAX_DEG", "18.0")) * torch.pi / 180.0
#: The hand turned 180 deg about its approach axis (SDL_SIDE_GRASP_FLIP): "" never (the sampler's
#: own choice, below), "1" always, "both" half the samples. The jaws close the same either way;
#: what changes is where j6 sits, and with it how far the pouring controller can tip the vessel
#: from the handover. 2026-12-09: of 11 B -> C plans (all unflipped, j6 ~ -1.7 at the handover)
#: 9 stopped at 45-84 deg (j6 at its lower limit or a singularity) and all 11 reached 100 deg with
#: j6 + pi; on A -> B the flip helped 2 of 4 and cost the other 2. So "both", and the pour's
#: reach decides (particle_initialization SDL_POUR_MIN_REACH_DEG).
SIDE_GRASP_FLIP = _os.environ.get("SDL_SIDE_GRASP_FLIP", "").strip()

Grasp4DOF = Place4DOF = Float[torch.Tensor, "n 4"]
Grasp6DOF = Place6DOF = Float[torch.Tensor, "n 6"]

#: Vessels picked from ABOVE although the planner grasps from the side (grasp_dof 6):
#: SDL_TOP_GRASP="beaker" (comma list of planner names). Round two's rearrangement
#: (author, 2026-12-07: "rearrange를 할 때에는 옆에서 잡지 않고, 위에서 잡아서 옮기는 걸로"):
#: the moved beaker is picked from above, D's pour stays a side grasp. Unset = none.
TOP_GRASP_VESSELS = frozenset(n.strip() for n in _os.environ.get("SDL_TOP_GRASP", "").split(",") if n.strip())
#: How far below the vessel's top the top grasp's centre (the jaw line) sits [m]; the
#: 4-DOF sampler's 2 cm.
TOP_GRASP_DEPTH_M = float(_os.environ.get("SDL_TOP_GRASP_DEPTH_M", "0.02"))
#: The jaws must close along a line at least this far from the vessel's spout axis
#: [deg], so neither jaw lands on the spout (author, 2026-12-08: "gripper의 평행 방향이
#: 뾰족한 부분이 존재하는 축 기준으로 15도 이내는 빼도록"). 0 = no check (the default).
SPOUT_CLEAR_DEG = float(_os.environ.get("SDL_SPOUT_CLEAR_DEG", "0.0"))
#: Where the spout is, as a bearing from the vessel axis relative to its tag plate's
#: bearing (SDL_TAG_PLATES) [deg]. The author (2026-12-08): every beaker's spout is on
#: its tag's -x. The plate lies along the tag's +y from the vessel (scripts/real_cell/
#: measure_vessels.py), tag z is up, so tag +x = y x z is the plate bearing -90 deg and
#: tag -x is +90 deg.
SPOUT_FROM_PLATE_DEG = float(_os.environ.get("SDL_SPOUT_FROM_PLATE_DEG", "90.0"))
#: The poured vessel's spout on the pour side: a side grasp of a vessel in
#: POUR_SPOUT_VESSELS is kept only when its fingertips -- the side the real cell's
#: pouring controller tips the vessel toward (pouring_controller.yaml
#: liquid.tilt_about: fingertips) -- point within this many degrees of the spout
#: bearing, measured at the grasp in plan view [deg]. The author (2026-12-09), after
#: B -> C poured 55 deg off its spout: "beaker의 회전 고려하도록 해". The spout comes from
#: the tag plate's measured bearing (spout_bearings). 0 / unset = no check.
POUR_SPOUT_TOL_DEG = float(_os.environ.get("SDL_POUR_SPOUT_TOL_DEG", "") or 0.0)
#: Which planner vessels are poured from: the transfer's source is "beaker".
POUR_SPOUT_VESSELS = frozenset(
    n.strip() for n in _os.environ.get("SDL_POUR_SPOUT_VESSELS", "beaker").split(",") if n.strip())

#: Where a moved vessel's tag plate is to point once it is set down [deg, base frame], and
#: how far off that it may end [deg]: round two's move puts B on the scale pan, where its
#: tag has to face a side camera (cam_vis.py: -60 +- 105 is readable by one; the scorer's
#: --plate-on-pan/--plate-tol). Unset = no constraint. Placements are drawn only where the
#: plate, carried round with the vessel's yaw, ends inside the band.
PLACE_PLATE_DEG = _os.environ.get("SDL_PLACE_PLATE_DEG", "").strip()
PLACE_PLATE_TOL_DEG = float(_os.environ.get("SDL_PLACE_PLATE_TOL_DEG", "105"))

#: Where the pour STARTS when the real cell's pouring controller pours (plan_remote
#: --material) [m]: the held vessel's axis this far short of the target's axis, back
#: along the way its fingertips point. The controller tips the vessel toward the
#: FINGERTIPS (pouring_controller.yaml liquid.tilt_about) after aligning its lip just
#: outside the receiver's near rim, so from there it only has to come down. The plan
#: used to start with the lip over the middle of the mouth along the pour region's
#: yaw, which the fingertips missed by 30-70 deg, so the controller slid the lip
#: 25-38 mm in and 13-24 mm sideways first (author 2026-12-08: "xy를 맞추는 건 쉽지
#: 않아?"). Turning the fingertips onto the region's yaw instead was tried and folds
#: the arm: a 0.38 m tool pointed radially out at the stir spot puts the wrist 0.16 m
#: from the base, and every approach failed IK (run 20261208-230814). So the yaw stays
#: the planner's and the xy follows it. 0 / unset = off (envs/transfer.py reads it too).
POUR_AXIS_OFFSET_M = float(_os.environ.get("SDL_POUR_AXIS_OFFSET_M", "") or 0.0)


def plate_bearings() -> dict:
    """{vessel: tag plate bearing [deg], base frame} from SDL_TAG_PLATES."""
    out = {}
    for item in _os.environ.get("SDL_TAG_PLATES", "").split(";"):
        if ":" in item:
            name, deg = item.split(":", 1)
            out[name.strip()] = float(deg)
    return out


def plate_off_after_place_deg(place_yaw, start_yaw: float, plate_deg: float, target_deg: float):
    """|bearing the plate ends at - target| [deg, 0..180] for placements of world yaw `place_yaw`
    [rad] of a vessel now at world yaw `start_yaw` [rad] with its plate at `plate_deg`."""
    end = plate_deg + torch.rad2deg(place_yaw - start_yaw)
    return ((end - target_deg + 180.0) % 360.0 - 180.0).abs()


def spout_bearings() -> dict:
    """{vessel: spout bearing [deg], base frame} of every vessel SDL_TAG_PLATES names."""
    return {name: deg + SPOUT_FROM_PLATE_DEG for name, deg in plate_bearings().items()}

def jaw_spout_offset_deg(
    world_from_grasp: Float[torch.Tensor, "n 4 4"], spout_deg: float
) -> Float[torch.Tensor, "n"]:
    """Angle [deg, 0..90] between each grasp's jaw line and the spout axis, in plan view.

    The jaws close along the grasp frame's y (horizontal for a side grasp, see
    `grasp_side_sampler`, and for a top grasp). A line has no direction, so the
    angle is folded into 0..90: 0 = one jaw on the spout, 90 = the jaws either side of it.
    """
    jaw = world_from_grasp[..., :3, 1]
    bearing = torch.rad2deg(torch.atan2(jaw[..., 1], jaw[..., 0]))
    return ((bearing - spout_deg + 90.0) % 180.0 - 90.0).abs()

def fingertip_spout_offset_deg(
    world_from_ee: Float[torch.Tensor, "n 4 4"], spout_deg: float
) -> Float[torch.Tensor, "n"]:
    """Angle [deg, 0..180] between each grasp's fingertip heading and the spout bearing, plan view.

    The fingertips point along the end-effector's approach axis (its z, from the
    wrist toward the jaws' tips -- the axis scripts/real_cell/preview_plan.py
    reads as "the fingertips at the grasp"), and the pouring controller tips the
    vessel toward them, so the lip that goes down is the one on that heading.
    0 = the spout is that lip.
    """
    z = world_from_ee[..., :3, 2]
    bearing = torch.rad2deg(torch.atan2(z[..., 1], z[..., 0]))
    return ((bearing - spout_deg + 180.0) % 360.0 - 180.0).abs()


def grasp_top_sampler(num_samples: int, obj: Obstacle) -> Grasp6DOF:
    """Top grasps of an upright vessel as 6-DOF grasps, for a planner otherwise on side grasps.

    The grasp frame is the 4-DOF convention's (`grasp_4dof_sampler`): on the vessel axis,
    TOP_GRASP_DEPTH_M below its top, +z up (the gripper above the vessel) and turned by a
    yaw about it -- i.e. rpy (0, 0, yaw). The yaw is drawn continuously: the vessel is
    round, and the four box faces of `sample_yaw(num_faces=4)` left only 1-3 reachable
    grasps (see `grasp_side_sampler`).
    """
    if not isinstance(obj, Cuboid):
        raise ValueError(f"Top grasps expect a Cuboid vessel, got {type(obj)} for {obj.name!r}")
    device = obj.tensor_args.device
    grasps = torch.zeros(num_samples, 6, device=device)
    grasps[:, 2] = float(obj.dims[2]) / 2.0 - TOP_GRASP_DEPTH_M
    grasps[:, 5] = (torch.rand(num_samples, device=device) * 2.0 - 1.0) * torch.pi
    return grasps

def sample_yaw(num_samples: int, num_faces: Optional[int], device: torch.device):
    """Sample yaws. Continuous if num_faces is None, otherwise discrete."""
    if num_faces is None:
        yaw = torch.rand(num_samples, device=device) * 2 * torch.pi  # [0, 2pi)
    else:
        assert num_faces >= 1
        two_pi = 2 * torch.pi
        endpoint = two_pi - (two_pi / num_faces)
        yaw_choices = torch.linspace(0, endpoint, num_faces, device=device)
        yaw_idxs = torch.randint(0, num_faces, (num_samples,), device=device)
        yaw = yaw_choices[yaw_idxs]
    return yaw

def sample_stick_grasps(num_samples: int, stick: MultiSphere) -> Grasp4DOF:
    """Sample 4-DOF grasps for a stick."""
    spheres = stick.spheres
    if not (spheres[:, 1:3] == 0.0).all():
        raise ValueError(f"Expected stick spheres to have y and z positions of 0")

    # Randomly sample x-coordinate of the sphere
    sphere_x = spheres[:, 0]
    x_idxs = torch.randint(0, len(sphere_x), (num_samples,), device=spheres.device)
    sampled_x = sphere_x[x_idxs]

    # Sample yaws, use two faces since we just want original orientation and mirrored 180 degrees
    yaw = sample_yaw(num_samples, num_faces=2, device=spheres.device)

    # Create 4-DOF grasp!
    grasp_4dof = torch.zeros((num_samples, 4), device=spheres.device)
    grasp_4dof[:, 0] = sampled_x
    grasp_4dof[:, 3] = yaw
    return grasp_4dof

def grasp_4dof_sampler(
    num_samples: int, obj: Obstacle, obj_spheres: Float[torch.Tensor, "n 4"], num_faces: Optional[int] = None
) -> Grasp4DOF:
    """
    Sample 4-DOF grasps for the given object in the object's coordinate frame.
    This could be made a lot more sophisticated.
    """
    # Handle the stick as a special case
    if obj.name == "stick":
        obj: MultiSphere
        return sample_stick_grasps(num_samples, obj)

    # Determine point to grasp from the top of the object
    if isinstance(obj, Cuboid):
        obj_half_z = max(0.0, obj.dims[2] / 2 - 0.02)  # grasp 2cm from top of object
    elif isinstance(obj, MultiSphere):
        min_z = obj.spheres[:, 2].min()
        max_z = obj.spheres[:, 2].max()
        obj_half_z = min_z + (max_z - min_z) * (2.0 / 3.0)
    else:
        max_z = obj_spheres[:, 2].max()
        obj_half_z = max_z - 0.02  # 2cm from top of obejct

    # Assume zero translation for now in x and y-axes
    translation = torch.zeros(num_samples, 3, device=obj.tensor_args.device)
    translation[:, 2] = obj_half_z

    # Sample yaw
    yaw = sample_yaw(num_samples, num_faces, obj.tensor_args.device)

    # Form full 4-DOF grasp
    grasp_4dof = torch.cat([translation, yaw.unsqueeze(-1)], dim=1)
    return grasp_4dof

def grasp_side_sampler(
    num_samples: int,
    obj: Obstacle,
    gripper_spheres: Float[torch.Tensor, "n 4"],
) -> Grasp6DOF:
    """Sample natural SIDE grasps on an upright vessel (2-finger gripper).

    The gripper approaches horizontally, the fingers close across the vessel's
    width, and the mouth stays clear -- so pouring is a wrist rotation. This is
    the grasp the paper describes for Transfer ("2-finger gripper ... to enable
    side-grasp pouring").

    Why this sampler exists instead of the two upstream ones (all measured, see
    REFACTOR.md "side grasp"):

    * ``grasp_4dof_sampler`` is a TOP grasp: yaw-only about the vessel axis. For
      a Cuboid vessel ``sample_yaw(num_faces=4)`` yields exactly 4 distinct
      grasps, so 1024 particles explore 4 poses. Over the 30 randomized seeds
      only 1-3 of those 4 are IK-reachable, and for 4 of the 30 seeds none is --
      a structural planning-failure floor that no particle budget can fix.
    * The pour joint (joint 6) rotates about the end-effector approach axis.
      Under a top grasp that axis IS the vessel axis, so the pour spins the
      vessel about itself and tilts it by exactly 0 deg at any joint angle;
      under a side grasp the tilt tracks the joint 1:1.
    * ``grasp_6dof_sampler`` is the upstream bookshelf sampler (its own
      docstring says so): it draws pitch uniformly over 2*pi and samples the
      grasp point *inside* the box, which does not describe a vessel grasp.

    Three continuous parameters:
      * azimuth ``phi ~ U[-pi, pi)`` -- which side to approach from,
      * inclination ``beta`` -- how far ABOVE horizontal the gripper sits, i.e.
        reaching in and down onto the vessel's side the way a hand does,
      * height ``h`` -- where on the body to pinch, bounded so the gripper stays
        on the vessel body (clear of the rim and of the support surface).

    ``beta`` is not cosmetic. cuTAMP constrains the grasp pose but nothing
    constrains the 5 cm pre-grasp pose that cuRobo then has to reach, and a purely
    horizontal approach retreats radially straight out of the workspace. Measured
    over the 30 seeds, grasp+pre-grasp IK both succeed for 46.9% of samples at
    beta=0 but 69.2% at beta=30 deg (81.6-82.1% for the grasp alone), which is
    why the band used to be 10-35 deg; it is now 0-18 deg, the paper's range
    (see BETA_MIN above). A 180 deg wrist flip was measured too and did not
    help that, so it is not sampled unless SDL_SIDE_GRASP_FLIP asks (it does
    decide how far a pour can tip: see SIDE_GRASP_FLIP).

    Tool frame of a sample: ``+z`` is the approach axis, radially outward and
    tilted up by ``beta`` (so the gripper body ends up outside and above the
    vessel); ``+y`` is tangential and stays horizontal (the finger-opening axis,
    so the fingers close across the vessel); ``+x`` completes the frame, pointing
    mostly down. The origin lies on the vessel axis, matching the 4-DOF
    convention where the tool origin is the grasp centre, not the fingertip.
    """
    if not isinstance(obj, Cuboid):
        raise ValueError(f"Side grasps expect a Cuboid vessel, got {type(obj)} for {obj.name!r}")
    device = obj.tensor_args.device
    half_z = float(obj.dims[2]) / 2.0

    phi = (torch.rand(num_samples, device=device) * 2.0 - 1.0) * torch.pi
    beta = BETA_MIN + (BETA_MAX - BETA_MIN) * torch.rand(num_samples, device=device)
    cos_phi, sin_phi = torch.cos(phi), torch.sin(phi)
    cos_beta, sin_beta = torch.cos(beta), torch.sin(beta)

    zeros = torch.zeros_like(phi)
    radial = torch.stack([cos_phi, sin_phi, zeros], dim=1)               # outward, horizontal
    up = torch.zeros_like(radial); up[:, 2] = 1.0
    tool_y = torch.stack([-sin_phi, cos_phi, zeros], dim=1)              # tangential: fingers close along this
    tool_z = cos_beta.unsqueeze(1) * radial + sin_beta.unsqueeze(1) * up  # approach axis, tilted up by beta
    tool_z = tool_z / tool_z.norm(dim=1, keepdim=True)
    tool_x = torch.cross(tool_y, tool_z, dim=1)                          # completes a right-handed frame
    if SIDE_GRASP_FLIP in ("1", "both"):
        flip = (torch.ones(num_samples, dtype=torch.bool, device=device) if SIDE_GRASP_FLIP == "1"
                else torch.rand(num_samples, device=device) < 0.5)
        turn = torch.where(flip, -1.0, 1.0).unsqueeze(1)
        tool_x, tool_y = tool_x * turn, tool_y * turn                     # 180 deg about tool z
    rotmat = torch.stack([tool_x, tool_y, tool_z], dim=2)
    rpy = roma.rotmat_to_euler("XYZ", rotmat)

    # Vertical room the gripper needs around the pinch point, per sample: a
    # gripper sphere at tool coords (a, b, c) with radius r sits at object-frame
    # z = h - a*cos(beta) + c*sin(beta) +- r. Azimuth does not enter, but beta
    # does, so the band is computed per sample rather than once.
    g_a = gripper_spheres[:, 0].unsqueeze(0)
    g_c = gripper_spheres[:, 2].unsqueeze(0)
    g_r = gripper_spheres[:, 3].unsqueeze(0)
    # (tool_x's z is -cos(beta) unflipped, +cos(beta) flipped; tool_z's is sin(beta))
    offset = g_a * tool_x[:, 2:3] + g_c * tool_z[:, 2:3]                 # [num_samples, n_spheres]
    above = (offset + g_r).max(dim=1).values
    below = (g_r - offset).max(dim=1).values
    margin = 0.005
    h_lo = -half_z + below + margin
    h_hi = half_z - above - margin
    # Vessel too short to hold the gripper inside its body: pinch at mid-height and
    # let the collision constraints reject it if it is genuinely infeasible, rather
    # than silently sampling a grasp off the object.
    degenerate = h_hi < h_lo
    h_lo = torch.where(degenerate, torch.zeros_like(h_lo), h_lo)
    h_hi = torch.where(degenerate, torch.zeros_like(h_hi), h_hi)
    # Where in the feasible band to pinch. Uniform by default (GRASP_H_FRAC = 0),
    # which is what every measurement so far used.
    #
    # Raising the floor pushes the pinch UP the vessel body, which is what keeps
    # a LEVEL gripper off the bench: with the inclination band narrowed towards
    # horizontal the gripper no longer reaches down and in, so a low pinch puts
    # its body at bench height. Measured on the real cell's layout, that is the
    # binding constraint -- cuTAMP reported robot_to_world satisfied by 1 and 5
    # particles out of 1024 while every movable-to-movable constraint was
    # satisfied by all 1024, i.e. the arm was hitting the table, not the props.
    frac = min(max(GRASP_H_FRAC, 0.0), 0.95)
    lo = h_lo + (h_hi - h_lo) * frac
    h = lo + (h_hi - lo) * torch.rand(num_samples, device=device)

    # On the vessel axis, or GRASP_STANDOFF_M out from it along `radial`, the side the
    # gripper body is on: the jaw line (tool y, horizontal) then passes that far from
    # the axis, and the pinch height h is unchanged.
    translation = torch.stack([GRASP_STANDOFF_M * cos_phi, GRASP_STANDOFF_M * sin_phi, h], dim=1)
    return torch.cat([translation, rpy], dim=1)

def _grasp_6dof_sampler_for_multisphere(num_samples: int, obj: MultiSphere) -> Grasp6DOF:
    """
    Sample 6-DOF side grasps for a MultiSphere object, assuming it's cylindrical like a beaker.
    This sampler generates horizontal grasps around the object.
    """
    tensor_args = obj.tensor_args
    spheres = obj.spheres

    # Find the vertical bounds of the object
    min_z = spheres[:, 2].min()
    max_z = spheres[:, 2].max()

    # Sample a grasp height, avoiding the very top and bottom
    grasp_z = min_z + (max_z - min_z) * 0.75
    # grasp_z = 0.02
    z = torch.full((num_samples,), grasp_z, device=tensor_args.device)

    # Find the maximum radius of the object to determine the grasp distance from the center
    radius = torch.sqrt(spheres[:, 0] ** 2 + spheres[:, 1] ** 2).max()

    # Sample a random angle around the object's z-axis
    angle = torch.rand(num_samples, device=tensor_args.device) * 2 * torch.pi

    # Position the grasp on the surface of the object
    x = radius * torch.cos(angle)
    y = radius * torch.sin(angle)
    translation = torch.stack([x, y, z], dim=1)

    roll = torch.full((num_samples,), torch.pi / 2, device=tensor_args.device)

    pitch = torch.zeros(num_samples, device=tensor_args.device)
    # Yaw is determined by the angle, with an offset to point the z-axis inward.
    # yaw = angle + torch.pi
    yaw = torch.rand(num_samples, device=obj.tensor_args.device) * 2 * torch.pi
    rpy = torch.stack([roll, pitch, yaw], dim=1)

    grasp_6dof = torch.cat([translation, rpy], dim=1)
    return grasp_6dof

def grasp_6dof_sampler(num_samples: int, obj: Obstacle, num_faces: Optional[int] = None) -> Grasp6DOF:
    """
    Sample 6-DOF grasps for the given object in the object's coordinate frame.
    Note: this is a very simple sampler which was written for the bookshelf domain and isn't general enough.
    """

    # if isinstance(obj, MultiSphere):
    #     # This path is for beaker-like objects in environments like 'pouring'
    #     return _grasp_6dof_sampler_for_multisphere(num_samples, obj)
    
    # assert isinstance(obj, Cuboid), "only Cuboid objects supported for 6-dof grasps right now"
    # Sample roll from discrete choices
    roll_choices = torch.tensor(
        # [-torch.pi / 2, -torch.pi / 3, -torch.pi / 4, torch.pi / 4, torch.pi / 3, torch.pi / 2],
        [-torch.pi / 2, -torch.pi / 2.3, torch.pi / 2.3, torch.pi / 2],
        # [-torch.pi / 2, torch.pi / 2],
        device=obj.tensor_args.device,
    )
    roll_idxs = torch.randint(0, len(roll_choices), (num_samples,), device=obj.tensor_args.device)
    roll = roll_choices[roll_idxs]

    # Let pitch be zero for now
    # pitch = torch.zeros(num_samples, device=obj.tensor_args.device)
    pitch = torch.rand(num_samples, device=obj.tensor_args.device) * 2 * torch.pi

    # Sample yaw from discrete choices
    yaw_choices = torch.tensor([-torch.pi / 2, torch.pi / 2], device=obj.tensor_args.device)
    # yaw_choices = torch.tensor([0, torch.pi, -torch.pi/2, torch.pi/2], device=obj.tensor_args.device)
    # yaw_choices = torch.rand(num_samples, device=obj.tensor_args.device) * 2 * torch.pi
    yaw_idxs = torch.randint(0, 2, (num_samples,), device=obj.tensor_args.device)
    yaw = yaw_choices[yaw_idxs]

    # Stack rpy
    rpy = torch.stack([roll, pitch, yaw], dim=1)

    # Compute offsets for gripper translation in object frame
    half_extents = obj.tensor_args.to_device([dim / 2 for dim in obj.dims])
    gripper_offset = 0.01
    upper = (half_extents - gripper_offset).clamp(min=0.0)
    lower = (obj.tensor_args.to_device(3 * [gripper_offset])).clamp(max=upper)
    lower[0] = upper[0] = 0.0  # remove translation in x-axis

    # Sample translation between bounds
    translation = torch.rand(num_samples, 3, device=obj.tensor_args.device)
    translation = lower + (upper - lower) * translation

    # Form 6-DOF grasps
    grasp_6dof = torch.cat([translation, rpy], dim=1)
    return grasp_6dof

def place_4dof_sampler(
    num_samples: int, obj: Obstacle, obj_spheres: Float[torch.Tensor, "n 4"], surface: Obstacle
) -> Place4DOF:
    """Sample 4-DOF placement poses in the world frame. This does not yet fully support surfaces with yaw."""
    if not isinstance(surface, (Cuboid, Mesh)):
        raise NotImplementedError(f"Only Cuboid or Mesh surfaces supported for now, not {type(surface)}")

    # Determine the z-position of the min of the object spheres (in object frame)
    sph_bottom = obj_spheres[:, 2] - obj_spheres[:, 3]
    obj_bottom = sph_bottom.min()  # used as a delta
    obj_z_delta = -obj_bottom

    # Assume the surface is a cuboid, sample xy positions within AABB in local frame
    if isinstance(surface, Cuboid):
        aabb_xy = surface.tensor_args.to_device(
            [[-surface.dims[0] / 2, -surface.dims[1] / 2], [surface.dims[0] / 2, surface.dims[1] / 2]]
        )
        surface_z = surface.dims[2] / 2
    else:
        # Note: this was only used for the Rummy demos in the past, so not tested extensively.
        aabb = approximate_goal_aabb(surface).to(obj.tensor_args.device)
        aabb_xy = aabb[:, :2]
        surface_z = aabb[1, 2]

    xy = torch.rand(num_samples, 2, device=obj.tensor_args.device)
    xy = aabb_xy[0] + xy * (aabb_xy[1] - aabb_xy[0])

    # TODO: consider collision activation distance
    # Sample z-offset and combine with xy
    z_lower, z_upper = 1e-3, 1e-2
    z = torch.rand(num_samples, 1, device=obj.tensor_args.device)
    z = z_lower + (z_upper - z_lower) * z
    z += obj_z_delta + surface_z
    xyz = torch.cat([xy, z], dim=1)

    # Transform to surface coordinate frame
    if isinstance(surface, Cuboid):
        surface_mat4x4 = pose_list_to_mat4x4(surface.pose).to(obj.tensor_args.device)
        xyz_surface = transform_points(xyz, surface_mat4x4)
    else:
        xyz_surface = xyz

    # Sample yaw
    yaw = sample_yaw(num_samples, None, obj.tensor_args.device)
    place_4dof = torch.cat([xyz_surface, yaw.unsqueeze(-1)], dim=1)
    return place_4dof
