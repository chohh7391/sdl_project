"""Straight flange paths on the FR5 model, for moves that must not curve: docking a tool.

The same IK-every-2-mm method as pour_series.straight_line (shift), in a module of
its own so a script that does not load the pour cell's interfaces can use it:
pour_series.py imports sdl_cell_interfaces at the top, tool_change.py must run on
the core alone.
"""
import math
import os
import subprocess
import tempfile

import numpy as np

JOINTS = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']


def model_from_urdf(urdf_xml):
    """(model, data, wrist3 frame id) from a URDF string."""
    import pinocchio as pin
    with tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False) as f:
        f.write(urdf_xml)
    try:
        model = pin.buildModelFromUrdf(f.name)
    finally:
        os.unlink(f.name)
    return model, model.createData(), model.getFrameId('wrist3_link')


def urdf_from_xacro(*args):
    """The FR5 description expanded here, for planning with no robot running."""
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory('cho_description_fr5'), 'urdf', 'fr5.urdf.xacro')
    return subprocess.run(['xacro', path, *args], check=True, capture_output=True, text=True).stdout


def fk(model, data, fid, joints):
    """wrist3_link in base_link for the six arm joints."""
    import pinocchio as pin
    q = pin.neutral(model)
    for name, value in zip(JOINTS, joints):
        q[model.joints[model.getJointId(name)].idx_q] = value
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return q, pin.SE3(data.oMf[fid])


def straight_line(model, data, fid, q0, delta, step=0.002, min_j5=0.1, max_joint_step=0.03):
    """Joint path carrying wrist3 from its pose at q0 by delta (base frame), attitude held.

    Refused when IK does not converge, a joint leaves its limits, |j5| falls under
    min_j5 (the wrist singularity) or a joint jumps more than max_joint_step in
    one step -- any of which would make the flange leave the line.
    """
    import pinocchio as pin
    idx = [model.joints[model.getJointId(j)].idx_q for j in JOINTS]
    vdx = [model.joints[model.getJointId(j)].idx_v for j in JOINTS]
    _, T0 = fk(model, data, fid, q0)
    delta = np.asarray(delta, float)
    length = float(np.linalg.norm(delta))
    n = max(1, int(math.ceil(length / step)))
    path, qa = [list(q0)], np.array(q0, float)
    for k in range(1, n + 1):
        target = pin.SE3(T0.rotation, T0.translation + delta * k / n)
        here = round(1000 * length * k / n)
        for _ in range(200):
            q, T = fk(model, data, fid, qa)
            err = pin.log6(T.actInv(target)).vector
            if np.linalg.norm(err) < 1e-6:
                break
            J = pin.computeFrameJacobian(model, data, q, fid, pin.LOCAL)[:, vdx]
            qa = qa + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), err)
        else:
            raise RuntimeError('IK did not converge %d mm along the line' % here)
        lo, hi = model.lowerPositionLimit[idx], model.upperPositionLimit[idx]
        if (qa < lo).any() or (qa > hi).any():
            raise RuntimeError('a joint leaves its limits %d mm along the line' % here)
        if abs(qa[4]) < min_j5:
            raise RuntimeError('j5 reaches %.3f rad %d mm along the line: the wrist singularity' % (qa[4], here))
        jump = float(np.max(np.abs(qa - np.array(path[-1]))))
        if jump > max_joint_step:
            raise RuntimeError('a joint jumps %.3f rad in one step %d mm along the line' % (jump, here))
        path.append(list(qa))
    return path


def cosine_times(length, points, peak_speed):
    """Time stamps for `points` evenly spaced along `length` [m]: a cosine speed profile.

    Starts and ends at rest; the speed peaks at `peak_speed` [m/s] mid-way. The
    fraction covered at time t of T is (1 - cos(pi t / T)) / 2, so T = pi L / (2 v).
    """
    if points < 2 or length <= 0.0:
        return [0.0] * max(points, 1)
    total = math.pi * length / (2.0 * peak_speed)
    return [total * math.acos(1.0 - 2.0 * k / (points - 1)) / math.pi for k in range(points)]


def solve_ik(model, data, fid, q_seed, target, iterations=400):
    """Joints putting wrist3 at `target` (a pinocchio SE3 in base_link), from q_seed; None if it fails."""
    import pinocchio as pin
    idx = [model.joints[model.getJointId(j)].idx_q for j in JOINTS]
    vdx = [model.joints[model.getJointId(j)].idx_v for j in JOINTS]
    qa = np.array(q_seed, float)
    for _ in range(iterations):
        q, T = fk(model, data, fid, qa)
        err = pin.log6(T.actInv(target)).vector
        if np.linalg.norm(err) < 1e-6:
            lo, hi = model.lowerPositionLimit[idx], model.upperPositionLimit[idx]
            return list(qa) if not ((qa < lo).any() or (qa > hi).any()) else None
        J = pin.computeFrameJacobian(model, data, q, fid, pin.LOCAL)[:, vdx]
        step = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), err)
        qa = qa + np.clip(step, -0.2, 0.2)
    return None


def through(model, data, fid, q0, positions, step=0.002, min_j5=0.1, max_joint_step=0.03):
    """Joint path carrying wrist3 from its pose at q0 through `positions` (base frame), attitude held.

    Each leg is a straight line (straight_line), so a polygon of short legs follows a curve.
    Returns (path, length [m]).
    """
    _, T0 = fk(model, data, fid, q0)
    here = np.array(T0.translation)
    path, length = [list(q0)], 0.0
    for p in positions:
        delta = np.asarray(p, float) - here
        if np.linalg.norm(delta) < 1e-6:
            continue
        leg = straight_line(model, data, fid, path[-1], delta, step, min_j5, max_joint_step)
        path.extend(leg[1:])
        length += float(np.linalg.norm(delta))
        here = np.asarray(p, float)
    return path, length
