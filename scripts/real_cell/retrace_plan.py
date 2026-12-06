#!/usr/bin/env python3
"""Move the arm along a plan's own path, from wherever it is on it, to another row (default: the start).

    retrace_plan.py RUN/deliver/traj_realcell_seedN.csv [--to-row N | --to-close] [--speed 0.3] [--dry-run]

For a replay that was stopped part-way (E-Stop, abort): the arm is somewhere on
the recorded path, and the path from there back to its first row is ground the
arm has just covered, so retracing it is the move least likely to meet anything.
The script finds the plan row nearest the arm's joints (it refuses when the arm is
more than --max-off rad from every row: then it is not on the path), and sends the
rows from there to the target row (back to row 0 unless --to-row / --to-close say
otherwise; forward runs the plan as recorded, the gripper untouched) to the
trajectory controller, at the plan's own timing stretched by 1/--speed. The first
point is the arm's present position, so nothing jumps. --to-close stops on the
row of the plan's first gripper close, the grasp pose, without closing.
"""
import argparse
import csv
import sys

import numpy as np

JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", help="deliver/traj_realcell_seedN.csv")
    ap.add_argument("--speed", type=float, default=0.3, help="fraction of the plan's speed (0, 1]")
    ap.add_argument("--max-off", type=float, default=0.03, help="rad; refuse when the arm is farther from the path")
    ap.add_argument("--to-row", type=int, default=0, help="the row to end on (default 0, the start)")
    ap.add_argument("--to-close", action="store_true", help="end on the row of the first gripper close")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not 0.0 < a.speed <= 1.0:
        sys.exit("--speed must be in (0, 1]")

    rows = list(csv.DictReader(open(a.plan)))
    t = np.array([float(r["t_s"]) for r in rows])
    q = np.array([[float(r[j]) for j in JOINTS] for r in rows])
    end = a.to_row
    if a.to_close:
        import json
        meta = json.load(open(a.plan[:-len(".csv")] + ".meta.json"))
        tc = [e["t_s"] for e in meta["gripper_events"] if e["event"] == "close"][0]
        end = int(np.argmin(np.abs(t - tc)))
    if not 0 <= end < len(rows):
        sys.exit("row %d is not in the plan (0..%d)" % (end, len(rows) - 1))

    import rclpy
    from rclpy.action import ActionClient
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    rclpy.init()
    node = rclpy.create_node("retrace_plan")
    got = []
    node.create_subscription(JointState, "/joint_states", lambda m: got.append(m), 10)
    while not got:
        rclpy.spin_once(node, timeout_sec=0.5)
    d = dict(zip(got[-1].name, got[-1].position))
    now = np.array([d[j] for j in JOINTS])
    off = np.abs(q - now).max(axis=1)
    near = np.flatnonzero(off <= a.max_off)
    if not len(near):
        k = int(np.argmin(off))
        sys.exit("the arm is %.3f rad from the nearest plan row (%d): not on this path; nothing sent" % (off[k], k))
    # The arm can be on the path more than once (a plan that starts and ends at home):
    # take the stretch of rows it is on that lies nearest the target, and in it the closest row.
    runs = np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)
    run = min(runs, key=lambda r: np.abs(r - end).min())
    k = int(run[np.argmin(off[run])])
    print("arm at plan row %d (t=%.2f s), %.4f rad off it; %s %d rows to row %d (t=%.2f s) at %.2fx: %.1f s"
          % (k, t[k], off[k], "retracing" if end < k else "following", abs(k - end) + 1, end, t[end],
             a.speed, abs(t[k] - t[end]) / a.speed))
    if a.dry_run or k == end:
        return 0

    traj = JointTrajectory(joint_names=JOINTS)
    def point(tt, qq):
        p = JointTrajectoryPoint(positions=[float(v) for v in qq])
        p.time_from_start = Duration(sec=int(tt), nanosec=int(round((tt % 1.0) * 1e9)) % 1000000000)
        return p
    # one stretch from the arm to row k, then the rows back, each gap on the plan's own clock
    traj.points.append(point(0.0, now))
    lead = max(0.5, off[k] / 0.1)                     # <= 0.1 rad/s to get onto the row
    for i in (range(k, end - 1, -1) if end < k else range(k, end + 1)):
        traj.points.append(point(lead + abs(t[i] - t[k]) / a.speed, q[i]))

    client = ActionClient(node, FollowJointTrajectory, "/joint_trajectory_controller/follow_joint_trajectory")
    if not client.wait_for_server(timeout_sec=5.0):
        sys.exit("no /joint_trajectory_controller/follow_joint_trajectory: is it active?")
    goal = FollowJointTrajectory.Goal(trajectory=traj)
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    handle = fut.result()
    if not handle.accepted:
        sys.exit("goal rejected")
    res = handle.get_result_async()
    rclpy.spin_until_future_complete(node, res)
    r = res.result().result
    print("result: error_code %d %s" % (r.error_code, r.error_string))
    return 0 if r.error_code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
