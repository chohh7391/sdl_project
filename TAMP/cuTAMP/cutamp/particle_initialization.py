# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import logging
import math
from typing import Optional

import roma
import torch
from curobo.geom.types import Cuboid
from curobo.types.math import Pose

from cutamp.config import TAMPConfiguration
from cutamp.costs import sphere_to_sphere_overlap
from cutamp.samplers import (
    POUR_SPOUT_TOL_DEG,
    POUR_SPOUT_VESSELS,
    SPOUT_CLEAR_DEG,
    fingertip_spout_offset_deg,
    TOP_GRASP_VESSELS,
    grasp_4dof_sampler,
    grasp_side_sampler,
    grasp_top_sampler,
    PLACE_PLATE_DEG,
    PLACE_PLATE_TOL_DEG,
    POUR_AXIS_OFFSET_M,
    jaw_spout_offset_deg,
    place_4dof_sampler,
    plate_bearings,
    plate_off_after_place_deg,
    sample_yaw,
    spout_bearings,
)
from cutamp.tamp_domain import MoveFree, MoveHolding, Pick, Place, Place_magnet_to_beaker, Move_to_Surface, Place_poured_beaker
from cutamp.tamp_world import TAMPWorld
from cutamp.task_planning import PlanSkeleton
from cutamp.utils.common import (
    APPROACH_RETREAT_M,
    Particles,
    action_4dof_to_mat4x4,
    action_6dof_to_mat4x4,
    pose_list_to_mat4x4,
    sample_between_bounds,
    transform_spheres,
)
from cutamp.utils.shapes import MultiSphere

_log = logging.getLogger(__name__)

import os as _os
from types import SimpleNamespace as _NS

#: How far the real cell's pouring controller must be able to tip the held vessel from a
#: pour particle's handover [deg] (0 = not checked). plan_remote.sh sets 100 for a pour-all
#: (drain.end_tilt; the author 12-09: "90도 이상으로 해서 1초정도는 유지") and the liquid
#: max_tilt (69) for a pour to weight. Particles that cannot are replaced by copies of ones
#: that can, the way the Pick step treats unreachable grasps.
POUR_MIN_REACH_DEG = float(_os.environ.get("SDL_POUR_MIN_REACH_DEG", "") or 0.0)
#: SDL_POUR_HEADING_DEG (base-frame degrees, unset = free): the way the poured vessel's fingertips
#: point at the pour, +- SDL_POUR_HEADING_TOL_DEG (default 15). The reach the controller gets from
#: a handover follows it (B -> C into C at (0.45, 0.05), preview of 7 plans, 2026-12-09: heading
#: -95 -> 92-100 deg, -73 -> 84, -67 -> 77, -50 -> 61, -36 -> 48, -29 -> 43), and a free yaw
#: rarely lands there.
_heading_raw = _os.environ.get("SDL_POUR_HEADING_DEG", "").strip()
POUR_HEADING_DEG = float(_heading_raw) if _heading_raw else None
POUR_HEADING_TOL_DEG = float(_os.environ.get("SDL_POUR_HEADING_TOL_DEG", "") or 15.0)


def _pour_constants():
    """pouring_controller.yaml's geometry, as scripts/real_cell/preview_plan.py reads it."""
    out = dict(rr=0.025, lip_h=0.085, gap=0.005, inset=0.020)
    try:
        import yaml
        root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
        p = yaml.safe_load(open(_os.path.join(root, "ros2_cell_ws/src/sdl_cell_bringup/config/real/"
                                              "pouring_controller.yaml")))["pouring_controller"]["ros__parameters"]
        g = p["geometry"]
        out.update(rr=g["receiver_radius"], lip_h=g["lip_height"], gap=g["lip_gap"], inset=g["lip_inset"])
    except Exception as e:  # noqa: BLE001 -- the defaults are the 12-09 values
        _log.warning("pour reach: pouring_controller.yaml not read (%s); 12-09 defaults", e)
    return out


_KIN = {}


def _private_kinematics(world):
    """A kinematics model of the planner's robot with buffers of its own.

    CudaRobotModel resizes its buffers whenever the batch changes (update_batch_size), and the
    IK solver replays CUDA graphs over the model it was built with: FK on the shared model at
    another batch size left the next Pick's IK at 0/1024 (2026-12-09 15:51, attempt 2)."""
    import dataclasses
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
    key = id(world.kin_model)
    if key not in _KIN:
        cfg = CudaRobotModelConfig(**{f.name: getattr(world.kin_model, f.name)
                                      for f in dataclasses.fields(CudaRobotModelConfig) if f.init})
        _KIN[key] = CudaRobotModel(cfg)
    return _KIN[key]


def pour_tilt_reach(world, q, world_from_grasp, obj_top_z, obj_radius, rim_xyz, need_deg,
                    step_deg=2.0, iters=40):
    """Degrees the pouring controller can tip each particle's vessel from its handover q [N, dof].

    The controller's sequence (preview_plan.pour_reach, matched to the real pours): the lip is
    the held vessel's rim point toward the fingertips (the tool axis laid flat, h); an align
    moves the hand, attitude kept, to put it lip_gap short of the receiver's near rim and
    lip_height over it; then it tips about the horizontal k = up x h through the lip, the lip
    moving in by lip_inset + lip_gap over the tilt. Each step is solved from the one before by
    damped least squares on the planner's kinematics (numeric Jacobian, joint limits less 0.01),
    to the controller's tolerance (2 mm, 0.004 rad); a particle stops at its first miss.

    The limits are the planner's, cut by the robot cfg's position_limit_clip (0.1 rad on the
    FR5) from the URDF's: a pour that needs that margin is out (the author, 2026-12-09). Steps and
    iterations as preview_plan's (1 deg / 60) would cost ~3x; 2 deg / 40 instead of 5 deg / 15,
    which stopped well short of preview's reach on the same layout.
    """
    c = _pour_constants()
    dev, dt = q.device, q.dtype
    n = q.shape[0]
    lim = world.robot_container.joint_limits.to(dev, dt)
    lo, hi = lim[0] + 0.01, lim[1] - 0.01
    up = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=dt).expand(n, 3)

    kin = _private_kinematics(world)

    def fk(qq):
        m = kin.get_state(qq.contiguous()).ee_pose.get_matrix()
        return m[:, :3, 3], m[:, :3, :3]

    def err(qq, tp, tR):
        p, R = fk(qq)
        e = torch.cat([tp - p, roma.rotmat_to_rotvec(tR @ R.transpose(1, 2))], dim=1)
        return p, R, e, (e[:, :3].norm(dim=1) <= 0.002) & (e[:, 3:].norm(dim=1) <= 0.004)

    def solve(qq, tp, tR, active, steps):
        for _ in range(steps):
            p, R, e, done = err(qq, tp, tR)
            if bool((done | ~active).all()):
                break
            J = torch.empty(n, 6, qq.shape[1], device=dev, dtype=dt)
            eps = 1e-4
            for i in range(qq.shape[1]):
                dq = torch.zeros_like(qq)
                dq[:, i] = eps
                pi, Ri = fk(qq + dq)
                J[:, :3, i] = (pi - p) / eps
                J[:, 3:, i] = roma.rotmat_to_rotvec(Ri @ R.transpose(1, 2)) / eps
            JJt = J @ J.transpose(1, 2) + 1e-4 * torch.eye(6, device=dev, dtype=dt)
            step = (J.transpose(1, 2) @ torch.linalg.solve(JJt, e.unsqueeze(-1))).squeeze(-1).clamp(-0.05, 0.05)
            move = (active & ~done).unsqueeze(1)
            qq = torch.where(move, torch.max(torch.min(qq + step, hi), lo), qq)
        return qq, err(qq, tp, tR)[3]

    p0, R0 = fk(q)
    # The fingertips' way is the EE's +z (samplers.fingertip_spout_offset_deg); the grasp frame's
    # +z is the approach axis, out of the vessel toward the wrist (grasp_side_sampler).
    a = (world_from_grasp @ world.tool_from_ee)[:, :3, 2]
    h = torch.stack([a[:, 0], a[:, 1], torch.zeros_like(a[:, 0])], 1)
    h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-9)
    axis_pt = world_from_grasp[:, :3, 3]
    lip = torch.stack([axis_pt[:, 0], axis_pt[:, 1], obj_top_z], 1) + obj_radius * h
    rim = torch.as_tensor(rim_xyz, device=dev, dtype=dt).expand(n, 3)
    lip0 = rim - (c["rr"] + c["gap"]) * h + c["lip_h"] * up
    pa = p0 + (lip0 - lip)
    qq, ok = solve(q.clone(), pa, R0, torch.ones(n, dtype=torch.bool, device=dev), 150)
    reach = torch.zeros(n, device=dev, dtype=dt)
    k = torch.cross(up, h, dim=1)
    need = math.radians(need_deg)
    th = 0.0
    while th < need - 1e-9 and bool(ok.any()):
        th = min(th + math.radians(step_deg), need)
        Rk = roma.rotvec_to_rotmat(k * th)
        lip_t = lip0 + (c["inset"] + c["gap"]) * th / need * h
        tp = lip_t + (Rk @ (pa - lip0).unsqueeze(-1)).squeeze(-1)
        qn, got = solve(qq, tp, Rk @ R0, ok, iters)
        ok = ok & got
        qq = torch.where(ok.unsqueeze(1), qn, qq)
        reach = torch.where(ok, torch.full_like(reach, th), reach)
    return torch.rad2deg(reach)


def _remap_particles(particles, keep, num_particles):
    """Every particle where keep is False becomes a copy of a random kept one (Pick's remap)."""
    good = torch.nonzero(keep).flatten()
    remap = torch.arange(num_particles, device=keep.device)
    bad = torch.nonzero(~keep).flatten()
    remap[bad] = good[torch.randint(len(good), (len(bad),), device=keep.device)]
    for name, v in list(particles.items()):
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == num_particles:
            particles[name] = v[remap]
    return remap


#: Rounds of fresh pour placements a particle gets to find a handover that reaches.
POUR_REACH_ROUNDS = 4


#: A pour handover is kept only in its Pick's wrist branch: j5 of the same sign and j6 within this
#: [rad] of the Pick's. The usual hand's handovers that tip past 90 deg were all in the other
#: branch (j6 > 0 against the Pick's ~-1.6), and every carry there turned B over (169-177 deg,
#: 2026-12-09): with the hand's attitude the same at both ends, changing branch is a turn of the
#: wrist about the tool axis, which no upright carry makes.
POUR_BRANCH_J6_RAD = 1.2


def _pour_particles_with_reach(world, particles, grasp, obj, surface, num_particles, config, header,
                               q_pick=None):
    """(placements, handover q, reaches, IK ok) for the pour of `obj` into `surface`.

    The plain path's steps (place_4dof_sampler, the 4x draw kept by collision, pour_from_fingertips,
    IK), repeated for up to POUR_REACH_ROUNDS rounds: each particle keeps the first placement whose
    handover solves and reaches POUR_MIN_REACH_DEG (pour_tilt_reach); one that never does keeps
    its first round's. The vessel's yaw over the receiver is drawn per placement, and with the
    grasp it sets the fingertips' heading, which decides the reach as much as the grasp does.
    """
    obj_curobo = world.get_object(obj)
    obj_spheres = world.get_collision_spheres(obj)
    surf = world.get_object(surface)
    if config.grasp_dof == 4:
        obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
    else:
        obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
    centre = [float(v) for v in surf.pose[:2]]
    rim = [centre[0], centre[1], float(surf.pose[2]) - 0.05]   # envs/transfer.py POUR_CLEARANCE
    half_h, radius = float(obj_curobo.dims[2]) / 2.0, float(obj_curobo.dims[0]) / 2.0
    best_sp = best_q = ik_first = None
    ok_all = None
    for r in range(POUR_REACH_ROUNDS):
        sp = place_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, surf)
        wfo = action_4dof_to_mat4x4(sp)
        coll = world.collision_fn(transform_spheres(obj_spheres, wfo)[:, None].contiguous())[:, 0]
        sp = sp[coll.topk(num_particles, largest=False).indices]
        if POUR_HEADING_DEG is not None:
            # The vessel's yaw that turns its fingertips to the heading (+- the tolerance).
            tip = (obj_from_grasp @ world.tool_from_ee)[:, :3, 2]
            alpha = torch.atan2(tip[:, 1], tip[:, 0])
            noise = (torch.rand(len(sp), device=sp.device) * 2.0 - 1.0) * math.radians(POUR_HEADING_TOL_DEG)
            yaw = math.radians(POUR_HEADING_DEG) + noise - alpha
            sp = sp.clone()
            sp[:, 3] = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        if POUR_AXIS_OFFSET_M > 0.0:
            sp, _ = pour_from_fingertips(sp, obj_from_grasp, centre, POUR_AXIS_OFFSET_M)
        wfo = action_4dof_to_mat4x4(sp)
        wfg = wfo @ obj_from_grasp
        ik = world.ik_solver.solve_batch(Pose.from_matrix(wfg @ world.tool_from_ee), seed_config=None)
        q = ik.solution[:, 0].clone()
        ik_ok = ik.success.view(-1).clone()
        if POUR_MIN_REACH_DEG > 0.0:
            reach = pour_tilt_reach(world, q, wfg, wfo[:, 2, 3] + half_h, radius, rim, POUR_MIN_REACH_DEG)
        else:
            reach = torch.zeros(len(q), device=q.device, dtype=q.dtype)
        ok = ik_ok & (reach >= POUR_MIN_REACH_DEG - 1e-3)
        if q_pick is not None:
            same = (torch.sign(q[:, 4]) == torch.sign(q_pick[:, 4])) & \
                ((q[:, 5] - q_pick[:, 5]).abs() <= POUR_BRANCH_J6_RAD)
            n_far = int((ok & ~same).sum())
            ok = ok & same
        else:
            n_far = 0
        if best_sp is None:
            best_sp, best_q, ik_first = sp.clone(), q.clone(), ik_ok
            ok_all = torch.zeros_like(ok)
        take = ok & ~ok_all
        best_sp[take], best_q[take] = sp[take], q[take]
        ok_all = ok_all | ok
        j6 = q[:, 5]
        _log.info("%s. pour handovers%s, round %d: %d of %d reach %.0f deg in the Pick's wrist "
                  "branch (%d more only in the other; IK ok %d, of them j6 > 0 %d; reach median of IK ok "
                  "%.0f); %d particles have one now", header,
                  "" if POUR_HEADING_DEG is None else " heading %.0f +- %.0f deg" % (POUR_HEADING_DEG,
                                                                                POUR_HEADING_TOL_DEG),
                  r + 1, int(ok.sum()), num_particles,
                  POUR_MIN_REACH_DEG, n_far, int(ik_ok.sum()), int((ik_ok & (j6 > 0)).sum()),
                  float(reach[ik_ok].median()) if bool(ik_ok.any()) else 0.0, int(ok_all.sum()))
        if int(ok_all.sum()) >= num_particles // 4:
            break
    return best_sp, best_q, ok_all, ik_first


def pour_from_fingertips(placements, obj_from_grasp, centre_xy, offset):
    """Pour placements moved so the held vessel's axis is *offset* short of *centre_xy*,
    back along the way the gripper's fingertips point.

    *placements* are 4-DOF [x, y, z, yaw] of the held vessel, one per grasp in
    *obj_from_grasp* [n, 4, 4]. A side grasp's z axis points from the vessel's axis
    out to where the gripper body sits (samplers.grasp_side_sampler; fr5_ag95's
    tool_from_ee turns the tool's z into -ee z), so the fingertips face the
    opposite way, at world bearing yaw + atan2(z_y, z_x) + pi. The pouring
    controller tips the vessel toward them, so the lip on that side then sits
    over the receiver's near rim. A grasp whose z axis is near vertical (a top
    grasp) has no such bearing and is left where it was. Yaw and z are kept.
    Returns (placements, how many were moved).
    """
    z = obj_from_grasp[:, :3, 2]
    side = z[:, :2].norm(dim=1) > 0.3
    tips = placements[:, 3] + torch.atan2(z[:, 1], z[:, 0]) + math.pi
    centre = torch.as_tensor(centre_xy, dtype=placements.dtype, device=placements.device)
    xy = centre - offset * torch.stack([torch.cos(tips), torch.sin(tips)], dim=1)
    out = placements.clone()
    out[:, :2] = torch.where(side.unsqueeze(1), xy, placements[:, :2])
    return out, int(side.sum())

#: SDL_DIAG_PICK=1: at the first Pick of each vessel, find out WHAT makes its grasps
#: unreachable (2026-12-08, B picked off the balance pan reached 0/1024). Re-solves the
#: same grasp batch with no world obstacles, with each obstacle left out, with only one
#: in, and with the vessel moved by SDL_DIAG_PICK_SHIFTS ("dx,dy,dz;..." [m]; the scene
#: stays put), and logs the counts by the bearing the gripper comes in from. Diagnosis
#: only: the particles it leaves are the ones the normal path chose. Unset = off.
import os as _os_diag
DIAG_PICK = _os_diag.environ.get("SDL_DIAG_PICK", "") == "1"
DIAG_PICK_SHIFTS = [
    tuple(float(v) for v in item.split(","))
    for item in _os_diag.environ.get("SDL_DIAG_PICK_SHIFTS", "").split(";") if item.strip()
]
_diag_pick_done = set()


def _diag_pick(world, obj, header, world_from_grasp, world_from_ee_mat, approach_offset):
    if obj in _diag_pick_done:
        return
    _diag_pick_done.add(obj)
    cc = world.ik_solver.world_coll_checker
    # get_obstacle_names() trips over an empty cache list (cuRobo), so read the
    # per-type name lists directly; empty cache slots are None.
    obb = (getattr(cc, "_env_obbs_names", None) or [[]])[0] or []
    mesh = (getattr(cc, "_env_mesh_names", None) or [[]])[0] or []
    names = [n for n in list(obb) + list(mesh) if n]
    _log.info("[diag-pick] checker %s, world_cfg objects %s", type(cc).__name__,
              [o.name for o in world.world_cfg.objects])
    # The gripper body is out along the grasp frame's +z (the approach axis points
    # radially OUT of the vessel, see samplers.grasp_side_sampler): its bearing.
    tz = world_from_grasp[:, :3, 2]
    bearing = torch.rad2deg(torch.atan2(tz[:, 1], tz[:, 0]))
    bins = list(range(-180, 180, 30))

    def by_bearing(ok):
        return " ".join("%+d:%d/%d" % (b, int((ok & (bearing >= b) & (bearing < b + 30)).sum()),
                                       int(((bearing >= b) & (bearing < b + 30)).sum())) for b in bins)

    def solve(mat):
        return world.ik_solver.solve_batch(Pose.from_matrix(mat), seed_config=None).success.view(-1)

    def both(mat):
        g = solve(mat)
        a = solve(mat @ approach_offset)
        return g, g & a

    p = world_from_grasp[:, :3, 3]
    _log.info("[diag-pick] %s %s: %d grasps, grasp z %.3f..%.3f, obstacles %s", header, obj, len(p),
              float(p[:, 2].min()), float(p[:, 2].max()), names)
    g, ga = both(world_from_ee_mat)
    _log.info("[diag-pick] as planned: grasp %d, grasp+pre-grasp %d | by gripper bearing (grasp): %s",
              int(g.sum()), int(ga.sum()), by_bearing(g))
    for n in names:
        cc.enable_obstacle(n, False)
    g0, ga0 = both(world_from_ee_mat)
    _log.info("[diag-pick] NO world obstacles: grasp %d, grasp+pre-grasp %d | by bearing: %s",
              int(g0.sum()), int(ga0.sum()), by_bearing(g0))
    for n in names:
        cc.enable_obstacle(n, True)
        g1, _ = both(world_from_ee_mat)
        cc.enable_obstacle(n, False)
        _log.info("[diag-pick] ONLY %-14s in: grasp %4d (lost %4d of the %d obstacle-free)",
                  n, int(g1.sum()), int((g0 & ~g1).sum()), int(g0.sum()))
    for n in names:
        cc.enable_obstacle(n, True)
    for n in names:
        cc.enable_obstacle(n, False)
        g2, ga2 = both(world_from_ee_mat)
        cc.enable_obstacle(n, True)
        _log.info("[diag-pick] WITHOUT %-11s: grasp %4d, grasp+pre-grasp %4d", n, int(g2.sum()), int(ga2.sum()))
    # Which robot link goes into the scale, and how deep: IK with the scale left out,
    # then the robot's collision spheres at those solutions against the scale's box.
    boxes = {o.name: o for o in world.world_cfg.objects if o.name in ("scale",)}
    kin = world.ik_solver.kinematics
    idx_map = kin.kinematics_config.link_sphere_idx_map
    link_of = {v: k for k, v in kin.kinematics_config.link_name_to_idx_map.items()}

    def box_spec(name, pose, dims):
        qw, qx, qy, qz = (float(v) for v in pose[3:7])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return dict(name=name, cx=float(pose[0]), cy=float(pose[1]), yaw=yaw, hx=float(dims[0]) / 2.0,
                    hy=float(dims[1]) / 2.0, top=float(pose[2]) + float(dims[2]) / 2.0,
                    bottom=float(pose[2]) - float(dims[2]) / 2.0)

    def sphere_pen(sph, box, rad=None):
        """Penetration of each sphere into the box [m] (>0 = in it), from the true
        sphere-to-box distance; `rad` overrides the radii."""
        x, y, z = sph[..., 0], sph[..., 1], sph[..., 2]
        rad = sph[..., 3] if rad is None else rad
        c, s = math.cos(-box["yaw"]), math.sin(-box["yaw"])
        lx = c * (x - box["cx"]) - s * (y - box["cy"])
        ly = s * (x - box["cx"]) + c * (y - box["cy"])
        lz = z - (box["top"] + box["bottom"]) / 2.0
        hz = (box["top"] - box["bottom"]) / 2.0
        d = torch.sqrt((lx.abs() - box["hx"]).clamp(min=0) ** 2 + (ly.abs() - box["hy"]).clamp(min=0) ** 2
                       + (lz.abs() - hz).clamp(min=0) ** 2)
        return torch.where(sph[..., 3] > 0, rad - d, torch.full_like(d, -1.0))

    def sphere_report(mat, box):
        r = world.ik_solver.solve_batch(Pose.from_matrix(mat), seed_config=None)
        ok = r.success.view(-1)
        if int(ok.sum()) == 0:
            return "no solutions"
        q = r.solution[:, 0][ok].clone().contiguous()
        sph = kin.get_state(q).link_spheres_tensor
        pen = sphere_pen(sph, box)
        local = kin.kinematics_config.link_spheres  # [n, 4] in each sphere's link frame
        lines = []
        for j in range(pen.shape[1]):
            hit = pen[:, j] > 0
            if int(hit.sum()) > 0:
                lines.append("%s sphere %d (local z %+.3f, r %.3f): %d/%d, max %.0f mm, med %.0f mm" % (
                    link_of.get(int(idx_map[j]), "?"), j, float(local[j, 2]), float(local[j, 3]),
                    int(hit.sum()), len(q), 1e3 * float(pen[:, j].max()), 1e3 * float(pen[hit, j].median())))
        clear = int((pen.max(dim=1).values <= 0).sum())
        lines.append("clear of the box: %d/%d" % (clear, len(q)))
        # What-if: the stack's spheres (radius > 0.09, SDL_GRIPPER_FLANGE_RADIUS_M's) at a
        # smaller radius, same centres. Sensitivity only, not a model.
        big = sph[0, :, 3] > 0.09
        for rr in (0.08, 0.06, 0.05, 0.04):
            rad = torch.where(big.unsqueeze(0), torch.full_like(sph[..., 3], rr), sph[..., 3])
            p2 = sphere_pen(sph, box, rad)
            lines.append("stack spheres at r %.2f -> clear %d/%d" % (rr, int((p2.max(dim=1).values <= 0).sum()), len(q)))
        return "\n    ".join(lines)

    if "scale" in boxes:
        sb = box_spec("scale", boxes["scale"].pose, boxes["scale"].dims)
        cc.enable_obstacle("scale", False)
        _log.info("[diag-pick] spheres in the scale at IK solved WITHOUT it (everything else in):\n    %s",
                  sphere_report(world_from_ee_mat, sb))
        cc.enable_obstacle("scale", True)
    for dx, dy, dz in DIAG_PICK_SHIFTS:
        m = world_from_ee_mat.clone()
        m[:, 0, 3] += dx
        m[:, 1, 3] += dy
        m[:, 2, 3] += dz
        g3, ga3 = both(m)
        _log.info("[diag-pick] vessel moved by (%+.3f, %+.3f, %+.3f): grasp %d, grasp+pre-grasp %d | by bearing: %s",
                  dx, dy, dz, int(g3.sum()), int(ga3.sum()), by_bearing(g3))


class ParticleInitializer:
    def __init__(self, world: TAMPWorld, config: TAMPConfiguration):
        if config.enable_traj:
            raise NotImplementedError("Trajectory initialization not yet supported")
        if config.place_dof != 4:
            raise NotImplementedError(f"Only 4-DOF grasp and placement supported for now, not {config.place_dof}")
        if config.grasp_dof != 4 and config.grasp_dof != 6:
            raise NotImplementedError(f"Only 4-DOF or 6-DOF grasp supported for now, not {config.grasp_dof}")
        self.world = world
        self.config = config
        self.q_init = world.q_init.repeat(config.num_particles, 1)

        # Sampler caching
        self.pick_cache = {}
        self.place_cache = {}

    def __call__(self, plan_skeleton: PlanSkeleton, verbose: bool = True) -> Optional[Particles]:
        config = self.config
        num_particles = self.config.num_particles
        world = self.world
        particles = {"q0": self.q_init.clone()}
        deferred_params = set()
        log_debug = _log.debug if verbose else lambda *args, **kwargs: None

        # Note: we don't consider state after executing earlier samples
        # Iterate through each ground operator in the plan skeleton and initialize and build up particles
        for idx, ground_op in enumerate(plan_skeleton):
            op_name = ground_op.operator.name
            params = ground_op.values
            header = f"{idx + 1}. {ground_op}"

            # MoveFree
            if op_name == MoveFree.name:
                q_start, _traj, q_end = params
                if q_start not in particles:
                    raise ValueError(f"{q_start=} should already be bound")
                deferred_params.add(q_end)
                log_debug(f"{header}. Deferred {q_end}")

            # MoveHolding
            elif op_name == MoveHolding.name:
                obj, grasp, q_start, _traj, q_end = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if q_start not in particles:
                    raise ValueError(f"{q_start=} should already be bound")
                deferred_params.add(q_end)
                log_debug(f"{header}. Deferred {q_end}")

            # Pick
            elif op_name == Pick.name:
                obj, grasp, q = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp in particles:
                    raise ValueError(f"{grasp=} shouldn't already be bound")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                # Note: pick cache currently assumes object is at same pose as when sampled
                if obj in self.pick_cache:
                    # important, we need to clone here
                    particles[grasp] = self.pick_cache[obj]["sampled_grasps"].clone()
                    ik_result = self.pick_cache[obj]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached grasp poses for {obj}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample grasps
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                num_faces = 4 if isinstance(obj_curobo, Cuboid) else None

                # Sample 4 times as many grasps as particles
                if config.grasp_dof == 4:
                    # Top grasp: yaw-only about the object axis.
                    sampled_grasps = grasp_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, num_faces=num_faces)
                    obj_from_grasp = action_4dof_to_mat4x4(sampled_grasps)
                else:
                    spout_deg = spout_bearings().get(obj) if SPOUT_CLEAR_DEG > 0 else None
                    # The poured vessel's spout on the pour side (SDL_POUR_SPOUT_TOL_DEG): only
                    # for a side grasp, the one the pour is made from.
                    pour_spout_deg = (spout_bearings().get(obj)
                                      if POUR_SPOUT_TOL_DEG > 0 and obj in POUR_SPOUT_VESSELS
                                      and obj not in TOP_GRASP_VESSELS else None)
                    world_from_obj0 = pose_list_to_mat4x4(obj_curobo.pose).to(world.tensor_args.device)
                    kept, drawn = [], 0
                    # About 2 tol / 360 of the side grasps keep the spout on the pour side.
                    for _ in range(24 if pour_spout_deg is not None else 8):
                        if obj in TOP_GRASP_VESSELS:
                            # Picked from above (SDL_TOP_GRASP), as a 6-DOF grasp.
                            batch = grasp_top_sampler(num_particles * 4, obj_curobo)
                        else:
                            # Side grasp on an upright vessel (2-finger gripper). NOT the
                            # upstream `grasp_6dof_sampler`, which is the bookshelf sampler
                            # and does not describe a vessel grasp -- see
                            # `grasp_side_sampler` for the measurements behind this.
                            batch = grasp_side_sampler(
                                num_particles * 4, obj_curobo, world.robot_container.gripper_spheres
                            )
                        drawn += len(batch)
                        if spout_deg is not None:
                            # Neither jaw on the spout (SDL_SPOUT_CLEAR_DEG).
                            off = jaw_spout_offset_deg(world_from_obj0 @ action_6dof_to_mat4x4(batch), spout_deg)
                            batch = batch[off >= SPOUT_CLEAR_DEG]
                        if pour_spout_deg is not None:
                            # Fingertips (the way the controller tips it) on the spout.
                            ee = world_from_obj0 @ action_6dof_to_mat4x4(batch) @ world.tool_from_ee
                            batch = batch[fingertip_spout_offset_deg(ee, pour_spout_deg) <= POUR_SPOUT_TOL_DEG]
                        kept.append(batch)
                        if sum(len(b) for b in kept) >= num_particles * 4:
                            break
                    sampled_grasps = torch.cat(kept)
                    n_kept = len(sampled_grasps)
                    sampled_grasps = sampled_grasps[: num_particles * 4]
                    if len(sampled_grasps) < num_particles:
                        raise RuntimeError(
                            f"{obj}: only {len(sampled_grasps)} of {drawn} sampled grasps keep the jaws "
                            f"{SPOUT_CLEAR_DEG:.0f} deg off the spout ({spout_deg}) and the fingertips within "
                            f"{POUR_SPOUT_TOL_DEG:.0f} deg of it ({pour_spout_deg}); need {num_particles}")
                    _log.info(
                        "%s. %s grasps of %s%s%s", header, "top" if obj in TOP_GRASP_VESSELS else "side", obj,
                        "" if spout_deg is None else ": jaws >= %.0f deg off the spout at %.0f deg, kept %d of %d"
                        % (SPOUT_CLEAR_DEG, spout_deg, n_kept, drawn),
                        "" if pour_spout_deg is None else ": fingertips within %.0f deg of the spout at %.0f deg "
                        "(the pour side), kept %d of %d" % (POUR_SPOUT_TOL_DEG, pour_spout_deg, n_kept, drawn))
                    obj_from_grasp = action_6dof_to_mat4x4(sampled_grasps)

                # Select the grasps that are not in collision with the object
                grasp_spheres = transform_spheres(world.robot_container.gripper_spheres, obj_from_grasp)
                grasp_coll = sphere_to_sphere_overlap(obj_spheres, grasp_spheres)
                good_idxs = grasp_coll.topk(num_particles, largest=False).indices
                particles[grasp] = sampled_grasps[good_idxs]

                # Transform grasps to hand frame
                if config.random_init:
                    q_sample = sample_between_bounds(num_particles, world.robot_container.joint_limits)
                    particles[q] = q_sample
                else:
                    obj_from_grasp = obj_from_grasp[good_idxs]
                    world_from_obj = pose_list_to_mat4x4(obj_curobo.pose).to(world.tensor_args.device)
                    world_from_grasp = world_from_obj @ obj_from_grasp
                    world_from_ee_mat = world_from_grasp @ world.tool_from_ee

                    # Solve IK with cuRobo
                    world_from_ee = Pose.from_matrix(world_from_ee_mat)
                    ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding
                    log_debug(
                        f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                    )

                    # Nothing in cuTAMP constrains the PRE-GRASP pose that cuRobo then
                    # has to reach, so the optimizer can return a "best" grasp whose
                    # approach lies outside the workspace -- the most common motion
                    # planning failure ("Failed to plan for approach for Pick"), and much
                    # more likely for a side grasp, whose approach retreats sideways
                    # rather than straight up. Solve the pre-grasp pose too (same batch
                    # shape, so cuRobo keeps its cached CUDA graph) and steer every
                    # particle onto a grasp that is reachable at BOTH poses.
                    approach_offset = torch.eye(4, device=world.tensor_args.device)
                    approach_offset[2, 3] = -APPROACH_RETREAT_M
                    approach_ik = world.ik_solver.solve_batch(
                        Pose.from_matrix(world_from_ee_mat @ approach_offset), seed_config=None
                    )
                    if DIAG_PICK:
                        # The diagnosis re-solves with the same solver; keep this solve's
                        # results out of reach of any buffer it reuses.
                        ik_result.success = ik_result.success.clone()
                        ik_result.solution = ik_result.solution.clone()
                        approach_ik.success = approach_ik.success.clone()
                        _diag_pick(world, obj, header, world_from_grasp, world_from_ee_mat, approach_offset)
                    reachable = ik_result.success.view(-1) & approach_ik.success.view(-1)
                    feasible_idxs = torch.nonzero(reachable).flatten()
                    log_debug(
                        f"{header}. reachable at grasp AND pre-grasp: {len(feasible_idxs)}/{num_particles}"
                    )
                    if 0 < len(feasible_idxs) < num_particles:
                        remap = torch.arange(num_particles, device=reachable.device)
                        blocked = torch.nonzero(~reachable).flatten()
                        draw = torch.randint(
                            len(feasible_idxs), (len(blocked),), device=feasible_idxs.device
                        )
                        remap[blocked] = feasible_idxs[draw]
                        particles[grasp] = particles[grasp][remap]
                        particles[q] = ik_result.solution[remap, 0]
                    else:
                        if len(feasible_idxs) == 0:
                            log_debug(
                                f"{header}. NO grasp is reachable at both poses; leaving the "
                                f"sampled particles as-is so the failure stays visible"
                            )
                        particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.pick_cache[obj] = {"sampled_grasps": particles[grasp], "ik_result": ik_result}

            # Place
            elif op_name == Place.name or op_name == Place_poured_beaker.name:
                if op_name == Place_poured_beaker.name:
                    obj, grasp, placement, surface, q, _ = params
                else:
                    obj, grasp, placement, surface, q = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if placement in particles:
                    raise ValueError(f"{placement=} shouldn't already be bound")
                if not world.has_object(surface):
                    raise ValueError(f"{surface=} not found in world")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                if (obj, surface) in self.place_cache:
                    # need to make sure the grasps match what is cached
                    actual_grasp = particles[grasp]
                    cached_grasp = self.place_cache[(obj, surface)]["grasp"]
                    if not (actual_grasp == cached_grasp).all():
                        raise RuntimeError(f"Grasps don't match for {obj} on {surface}")

                    # important, we need to clone here
                    sampled_placements = self.place_cache[(obj, surface)]["sampled_placements"].clone()
                    particles[placement] = sampled_placements
                    ik_result = self.place_cache[(obj, surface)]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached placement poses for {obj}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample placements pose of object (in world frame)
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                if config.random_init:
                    yaw = sample_yaw(num_particles * 4, None, self.world.tensor_args.device)
                    aabb = world.world_aabb.clone()
                    aabb[0, 2] = 0.0
                    aabb[1, 2] = max(aabb[1, 2], 0.2)
                    xyz = sample_between_bounds(num_particles * 4, aabb)
                    sampled_placements = torch.cat([xyz, yaw.unsqueeze(-1)], dim=1)
                else:
                    surface_curobo = world.get_object(surface)
                    plate_deg = plate_bearings().get(obj) if PLACE_PLATE_DEG else None
                    if plate_deg is None:
                        sampled_placements = place_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, surface_curobo)
                    else:
                        # Only where the vessel's tag plate ends inside SDL_PLACE_PLATE_DEG
                        # +- SDL_PLACE_PLATE_TOL_DEG (a side camera has to read it there).
                        qw, qx, qy, qz = (float(v) for v in obj_curobo.pose[3:7])
                        start_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                        kept, drawn = [], 0
                        for _ in range(8):
                            batch = place_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, surface_curobo)
                            drawn += len(batch)
                            off = plate_off_after_place_deg(batch[:, 3], start_yaw, plate_deg, float(PLACE_PLATE_DEG))
                            kept.append(batch[off <= PLACE_PLATE_TOL_DEG])
                            if sum(len(b) for b in kept) >= num_particles * 4:
                                break
                        sampled_placements = torch.cat(kept)
                        _log.info("%s. placements of %s: plate (now %.0f deg) to end at %s +- %.0f deg, kept %d of %d",
                                  header, obj, plate_deg, PLACE_PLATE_DEG, PLACE_PLATE_TOL_DEG,
                                  len(sampled_placements), drawn)
                        sampled_placements = sampled_placements[: num_particles * 4]
                        if len(sampled_placements) < num_particles:
                            raise RuntimeError(f"{obj}: only {len(sampled_placements)} placements keep its plate "
                                               f"within {PLACE_PLATE_TOL_DEG:.0f} deg of {PLACE_PLATE_DEG}")

                # Select the placements that are not in collision with the object
                world_from_obj = action_4dof_to_mat4x4(sampled_placements)  # desired placement pose
                obj_place_spheres = transform_spheres(obj_spheres, world_from_obj)
                place_coll = world.collision_fn(obj_place_spheres[:, None].contiguous())[:, 0]
                best_idxs = place_coll.topk(num_particles, largest=False).indices
                sampled_placements = sampled_placements[best_idxs]
                world_from_obj = world_from_obj[best_idxs]

                # Set particles and then solve for robot configurations
                particles[placement] = sampled_placements
                if config.random_init:
                    q_sample = sample_between_bounds(num_particles, world.robot_container.joint_limits)
                    particles[q] = q_sample
                else:
                    # Get the hand pose given the placement pose in world frame.
                    # Need to take grasp into account to transform into hand frame.
                    if config.grasp_dof == 4:
                        obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                    else:
                        obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                    world_from_grasp = world_from_obj @ obj_from_grasp
                    world_from_ee = world_from_grasp @ world.tool_from_ee

                    # Solve IK
                    world_from_ee = Pose.from_matrix(world_from_ee)
                    ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding?
                    log_debug(
                        f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                    )
                    particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.place_cache[(obj, surface)] = {
                        "sampled_placements": sampled_placements,
                        "ik_result": ik_result,
                        "grasp": particles[grasp],
                    }

            elif op_name == Place_magnet_to_beaker.name:
                obj, grasp, placement, surface, q, _, _ = ground_op.values

                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if placement in particles:
                    raise ValueError(f"{placement=} shouldn't already be bound")
                if not world.has_object(surface):
                    raise ValueError(f"{surface=} not found in world")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                if (obj, surface) in self.place_cache:
                    # need to make sure the grasps match what is cached
                    actual_grasp = particles[grasp]
                    cached_grasp = self.place_cache[(obj, surface)]["grasp"]
                    if not (actual_grasp == cached_grasp).all():
                        raise RuntimeError(f"Grasps don't match for {obj} on {surface}")

                    # important, we need to clone here
                    sampled_placements = self.place_cache[(obj, surface)]["sampled_placements"].clone()
                    particles[placement] = sampled_placements
                    ik_result = self.place_cache[(obj, surface)]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached placement poses for {obj}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # Sample placements pose of object (in world frame)
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                if config.random_init:
                    yaw = sample_yaw(num_particles * 4, None, self.world.tensor_args.device)
                    aabb = world.world_aabb.clone()
                    aabb[0, 2] = 0.0
                    aabb[1, 2] = max(aabb[1, 2], 0.2)
                    xyz = sample_between_bounds(num_particles * 4, aabb)
                    sampled_placements = torch.cat([xyz, yaw.unsqueeze(-1)], dim=1)
                else:
                    surface_curobo = world.get_object(surface)
                    sampled_placements = place_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, surface_curobo)

                # Select the placements that are not in collision with the object
                world_from_obj = action_4dof_to_mat4x4(sampled_placements)  # desired placement pose
                obj_place_spheres = transform_spheres(obj_spheres, world_from_obj)
                place_coll = world.collision_fn(obj_place_spheres[:, None].contiguous())[:, 0]
                best_idxs = place_coll.topk(num_particles, largest=False).indices
                sampled_placements = sampled_placements[best_idxs]
                world_from_obj = world_from_obj[best_idxs]

                # Set particles and then solve for robot configurations
                particles[placement] = sampled_placements
                if config.random_init:
                    q_sample = sample_between_bounds(num_particles, world.robot_container.joint_limits)
                    particles[q] = q_sample
                else:
                    # Get the hand pose given the placement pose in world frame.
                    # Need to take grasp into account to transform into hand frame.
                    if config.grasp_dof == 4:
                        obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                    else:
                        obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                    world_from_grasp = world_from_obj @ obj_from_grasp
                    world_from_ee = world_from_grasp @ world.tool_from_ee

                    # Solve IK
                    world_from_ee = Pose.from_matrix(world_from_ee)
                    ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding?
                    log_debug(
                        f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                    )
                    particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.place_cache[(obj, surface)] = {
                        "sampled_placements": sampled_placements,
                        "ik_result": ik_result,
                        "grasp": particles[grasp],
                    }

            # Move_to_Surface
            elif op_name == Move_to_Surface.name:
                obj, grasp, placement, surface, q = params
                if not world.has_object(obj):
                    raise ValueError(f"{obj=} not found in world")
                if grasp not in particles:
                    raise ValueError(f"{grasp=} should already be bound")
                if placement in particles:
                    raise ValueError(f"{placement=} shouldn't already be bound")
                if not world.has_object(surface):
                    raise ValueError(f"{surface=} not found in world")
                if q in particles:
                    raise ValueError(f"{q=} shouldn't already be bound")

                if (obj, surface) in self.place_cache:
                    # need to make sure the grasps match what is cached
                    actual_grasp = particles[grasp]
                    cached_grasp = self.place_cache[(obj, surface)]["grasp"]
                    if not (actual_grasp == cached_grasp).all():
                        raise RuntimeError(f"Grasps don't match for {obj} on {surface}")

                    # important, we need to clone here
                    sampled_placements = self.place_cache[(obj, surface)]["sampled_placements"].clone()
                    particles[placement] = sampled_placements
                    ik_result = self.place_cache[(obj, surface)]["ik_result"]
                    particles[q] = ik_result.solution[:, 0].clone()
                    deferred_params.remove(q)
                    log_debug(
                        f"{header}. Using cached placement poses for {obj}. {ik_result.success.sum()}/{num_particles} success"
                    )
                    continue

                # SDL_POUR_MIN_REACH_DEG: pours the controller can tip far enough from the handover.
                if (POUR_MIN_REACH_DEG > 0.0 or POUR_HEADING_DEG is not None) and not config.random_init:
                    q_pick = None
                    for gop in plan_skeleton:
                        if gop.operator.name == Pick.name and gop.values[0] == obj \
                                and gop.values[1] == grasp and gop.values[2] in particles:
                            q_pick = particles[gop.values[2]]
                    sp, qq, keep, ik_ok = _pour_particles_with_reach(
                        world, particles, grasp, obj, surface, num_particles, config, header, q_pick)
                    particles[placement], particles[q] = sp, qq
                    if 0 < int(keep.sum()) < num_particles:
                        _remap_particles(particles, keep, num_particles)
                        # The Pick of this vessel shares the grasps: keep its cache in step.
                        for gop in plan_skeleton:
                            if gop.operator.name == Pick.name and gop.values[0] == obj \
                                    and gop.values[1] == grasp and obj in self.pick_cache:
                                self.pick_cache[obj] = {
                                    "sampled_grasps": particles[grasp],
                                    "ik_result": _NS(solution=particles[gop.values[2]].unsqueeze(1),
                                                     success=torch.ones_like(keep))}
                    elif int(keep.sum()) == 0:
                        raise RuntimeError(
                            "POUR_REACH: no pour handover of %s reaches %.0f deg (SDL_POUR_MIN_REACH_DEG) in "
                            "%d rounds of placements" % (obj, POUR_MIN_REACH_DEG, POUR_REACH_ROUNDS))
                    ik_result = _NS(solution=particles[q].unsqueeze(1), success=torch.ones_like(keep))
                    deferred_params.remove(q)
                    if config.cache_subgraphs:
                        self.place_cache[(obj, surface)] = {
                            "sampled_placements": particles[placement],
                            "ik_result": ik_result,
                            "grasp": particles[grasp],
                        }
                    continue

                # Sample placements pose of object (in world frame)
                obj_curobo = world.get_object(obj)
                obj_spheres = world.get_collision_spheres(obj)
                if config.random_init:
                    yaw = sample_yaw(num_particles * 4, None, self.world.tensor_args.device)
                    aabb = world.world_aabb.clone()
                    aabb[0, 2] = 0.0
                    aabb[1, 2] = max(aabb[1, 2], 0.2)
                    xyz = sample_between_bounds(num_particles * 4, aabb)
                    sampled_placements = torch.cat([xyz, yaw.unsqueeze(-1)], dim=1)
                else:
                    surface_curobo = world.get_object(surface)
                    sampled_placements = place_4dof_sampler(num_particles * 4, obj_curobo, obj_spheres, surface_curobo)

                # Select the placements that are not in collision with the object
                world_from_obj = action_4dof_to_mat4x4(sampled_placements)  # desired placement pose
                obj_place_spheres = transform_spheres(obj_spheres, world_from_obj)
                place_coll = world.collision_fn(obj_place_spheres[:, None].contiguous())[:, 0]
                best_idxs = place_coll.topk(num_particles, largest=False).indices
                sampled_placements = sampled_placements[best_idxs]
                world_from_obj = world_from_obj[best_idxs]

                # SDL_POUR_AXIS_OFFSET_M: the real cell's pouring controller tips the vessel
                # toward the fingertips from just outside the receiver's near rim, so start
                # each pour (paired with its grasp particle) there: the vessel's axis that
                # far short of the pour region's centre (the target's axis, envs/transfer.py)
                # back along its fingertips. The gripper's heading stays the planner's.
                if POUR_AXIS_OFFSET_M > 0.0 and not config.random_init:
                    if config.grasp_dof == 4:
                        obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                    else:
                        obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                    centre = [float(v) for v in world.get_object(surface).pose[:2]]
                    sampled_placements, moved = pour_from_fingertips(
                        sampled_placements, obj_from_grasp, centre, POUR_AXIS_OFFSET_M)
                    world_from_obj = action_4dof_to_mat4x4(sampled_placements)
                    _log.info("%s. pour placements of %s moved %.3f m back from (%.3f, %.3f) along their "
                              "fingertips: %d of %d", header, obj, POUR_AXIS_OFFSET_M, centre[0], centre[1],
                              moved, len(sampled_placements))

                # Set particles and then solve for robot configurations
                particles[placement] = sampled_placements
                if config.random_init:
                    q_sample = sample_between_bounds(num_particles, world.robot_container.joint_limits)
                    particles[q] = q_sample
                else:
                    # Get the hand pose given the placement pose in world frame.
                    # Need to take grasp into account to transform into hand frame.
                    if config.grasp_dof == 4:
                        obj_from_grasp = action_4dof_to_mat4x4(particles[grasp])
                    else:
                        obj_from_grasp = action_6dof_to_mat4x4(particles[grasp])
                    world_from_grasp = world_from_obj @ obj_from_grasp
                    world_from_ee = world_from_grasp @ world.tool_from_ee

                    # Solve IK
                    world_from_ee = Pose.from_matrix(world_from_ee)
                    ik_result = world.ik_solver.solve_batch(world_from_ee, seed_config=None)  # TODO: seeding?
                    log_debug(
                        f"{header}. IK success: {ik_result.success.sum()}/{num_particles}, took {ik_result.solve_time:.2f}s"
                    )
                    particles[q] = ik_result.solution[:, 0]
                deferred_params.remove(q)

                # Store in cache
                if config.cache_subgraphs:
                    self.place_cache[(obj, surface)] = {
                        "sampled_placements": sampled_placements,
                        "ik_result": ik_result,
                        "grasp": particles[grasp],
                    }
                    
            # Unknown
            else:
                raise NotImplementedError(f"Unsupported operator {op_name}")

        # There should not be any deferred parameters left
        if deferred_params:
            raise RuntimeError(f"Deferred parameters not resolved: {deferred_params}")

        return particles
