#!/usr/bin/env python3
"""Change tools on the FR5 through the Magbot changer: teach the rack, dock, undock.

    tool_change.py teach SLOT [--approach X,Y,Z] [--exit X,Y,Z ...]
                                                    record the docked flange pose of SLOT from /joint_states
    tool_change.py show                             the rack as taught, and each slot's paths
    tool_change.py lock | release                   one Magbot pulse, the arm untouched (bench check)
    tool_change.py dock SLOT                        put the tool on the flange into SLOT and let go of it
    tool_change.py undock SLOT                      take the tool in SLOT onto the flange
    tool_change.py change FROM TO                   dock FROM, then undock TO
    options: --rack FILE  --via moveit|direct  --approach-speed M/S  --dry-run  --offline

A slot is taught at ONE pose, docked: the flange mated with the tool standing
in the rack. Jog the arm there on the pendant with the bringup stopped, start
the bringup (it latches the measured pose and commands nothing), then `teach`.
The approach is a straight line from there by --approach (base frame, default
8 cm straight up) with the flange's attitude held; its far end is where the
arm goes first, by MoveIt (or a direct joint move with --via direct), before
it descends.

dock:   above -> straight down -> release pulse -> settle -> straight up, flange empty
undock: above -> straight down -> lock pulse    -> settle -> straight up, tool on the flange

A rack that holds its tool from below (a fork under the AG-95's flange) will not
let a LOADED flange leave straight up. Such a slot also takes an exit, taught as
--exit legs in order from the docked pose (base frame, each a straight line),
e.g. --exit 0,0,0.0035 --exit 0,0.095,0 --exit 0,0,0.22 for: lift off the fork,
slide out along the table edge, rise until the jaws clear the table. The
loaded flange then uses the exit and the empty one the approach:

undock: above -> straight down -> lock pulse -> settle -> exit legs in order, tool on the flange
dock:   exit end -> exit legs reversed -> release pulse -> settle -> straight up, flange empty

Each line runs on the trajectory controller at a cosine speed profile peaking
at --approach-speed (default 20 mm/s: 8 cm in 6.3 s), and stops at its end, so
an exit turns its corners at rest. The Magbot pulses go out through the
core's /tool_io_controller/tool_io (a bringup with tool_io on); the arm stands
still for them. Nothing confirms the coupling: watch it, and the log records
what was commanded. --offline plans on the description expanded from xacro
with no robot (implies --dry-run), to check a taught rack at the desk.

Log: ~/real_cell_runs/tool_change/log.csv, one row per step.
"""
import argparse
import csv
import math
import os
import sys
import threading
import time

import yaml

import flange_path
from flange_path import JOINTS

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RACK = os.path.join(HERE, 'tool_rack.yaml')
LOG = os.path.expanduser('~/real_cell_runs/tool_change/log.csv')
JTC = 'joint_trajectory_controller'
TOOL_IO = '/tool_io_controller/tool_io'
# Arm controllers that claim the joints the trajectory controller needs.
EXCLUSIVE = ['joint_space_position_controller', 'task_space_ik_controller', 'pouring_controller']
DEFAULTS = {
    # Magbot wiring (manual 4-3): white = ON (lock) on DO0, green = OFF
    # (release) on DO1, by default; a 0.2 s pulse each (manual 5, T2).
    'lock_do': 0,
    'release_do': 1,
    'pulse_s': 0.2,
    # Between the pulse and moving away: the magnet's switching time.
    'settle_s': 0.5,
    'slots': {},
}


# --------------------------------------------------------------------------- rack
def load_rack(path):
    rack = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path) as f:
            rack.update(yaml.safe_load(f) or {})
    rack['slots'] = rack.get('slots') or {}
    return rack


def save_rack(path, rack):
    with open(path, 'w') as f:
        f.write('# Taught by tool_change.py teach; joints in rad (j1..j6), approach and exit legs\n'
                '# in m, base frame.\n')
        yaml.safe_dump(rack, f, sort_keys=False, default_flow_style=None)


def approach_path(model, data, fid, slot):
    """(descent path above -> docked, length [m]) for one taught slot."""
    up = flange_path.straight_line(model, data, fid, slot['docked'], slot['approach'])
    return list(reversed(up)), math.dist([0, 0, 0], slot['approach'])


def exit_legs(model, data, fid, slot):
    """[(path, length [m])] of the slot's exit legs from docked, in order; [] without an exit."""
    legs, q = [], slot['docked']
    for k, delta in enumerate(slot.get('exit') or []):
        try:
            path = flange_path.straight_line(model, data, fid, q, delta)
        except RuntimeError as e:
            raise RuntimeError('exit leg %d %s: %s' % (k + 1, delta, e))
        legs.append((path, math.dist([0, 0, 0], delta)))
        q = path[-1]
    return legs


def show(model, data, fid, rack, names):
    """Each slot's path, or why it has none; True when every slot has one."""
    ok = True
    for name in names:
        try:
            describe(model, data, fid, name, rack['slots'][name])
        except RuntimeError as e:
            print('%s: REFUSED -- %s' % (name, e))
            ok = False
    return ok


def describe(model, data, fid, name, slot):
    """(approach path, its length, exit legs) of a slot, printed; RuntimeError when one is unreachable."""
    _, docked = flange_path.fk(model, data, fid, slot['docked'])
    path, length = approach_path(model, data, fid, slot)
    span = [max(q[i] for q in path) - min(q[i] for q in path) for i in range(6)]
    print('%s: docked wrist3 at (%.3f, %.3f, %.3f) m, approach %s m, %d points over %.0f mm;'
          ' joint travel %s rad; above %s'
          % (name, *docked.translation, slot['approach'], len(path), 1000 * length,
             ['%.3f' % s for s in span], ['%.4f' % q for q in path[0]]))
    legs = exit_legs(model, data, fid, slot)
    if legs:
        _, end = flange_path.fk(model, data, fid, legs[-1][0][-1])
        print('%s: exit %s m in %d legs, %.0f mm; loaded flange leaves at wrist3 (%.3f, %.3f, %.3f) m,'
              ' joints %s'
              % (name, slot['exit'], len(legs), 1000 * sum(n for _, n in legs), *end.translation,
                 ['%.4f' % q for q in legs[-1][0][-1]]))
    return path, length, legs


# --------------------------------------------------------------------------- log
class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new = not os.path.exists(path)
        self.f = open(path, 'a', newline='')
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(['time', 'command', 'slot', 'step', 'ok', 'detail'])

    def row(self, command, slot, step, ok, detail=''):
        self.w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), command, slot, step, int(bool(ok)), detail])
        self.f.flush()
        print('  [%s] %s %s' % ('ok' if ok else 'FAILED', step, detail))


# --------------------------------------------------------------------------- robot
class Cell:
    """The few things this needs from a running bringup, all on the core's interfaces."""

    def __init__(self, via):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from control_msgs.action import FollowJointTrajectory
        from controller_manager_msgs.srv import ListControllers, SwitchController
        from cho_interfaces.action import JointSpace, ToolIO
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        rclpy.init()
        self.node = Node('tool_change')
        self.joints = None
        self.urdf = None
        self.node.create_subscription(JointState, '/joint_states', self._on_joints, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(String, '/robot_description', lambda m: setattr(self, 'urdf', m.data), latched)
        self.jtc = ActionClient(self.node, FollowJointTrajectory, '/%s/follow_joint_trajectory' % JTC)
        self.tool_io = ActionClient(self.node, ToolIO, TOOL_IO)
        self.via = via
        if via == 'moveit':
            from cho_robot_config import controller_action_name, moveit_bridge_node
            self.moveit = ActionClient(self.node, JointSpace,
                                       controller_action_name(moveit_bridge_node('fr5'), 'joint_space'))
        self.list = self.node.create_client(ListControllers, '/controller_manager/list_controllers')
        self.switch = self.node.create_client(SwitchController, '/controller_manager/switch_controller')
        self.types = (FollowJointTrajectory, ListControllers, SwitchController, JointSpace, ToolIO)
        self.thread = threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True)
        self.thread.start()

    def _on_joints(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            self.joints = [d[j] for j in JOINTS]

    @staticmethod
    def wait(future, timeout):
        end = time.time() + timeout
        while not future.done():
            if time.time() > end:
                return None
            time.sleep(0.02)
        return future.result()

    def current(self, timeout=5.0):
        end = time.time() + timeout
        while self.joints is None and time.time() < end:
            time.sleep(0.05)
        if self.joints is None:
            raise RuntimeError('no /joint_states')
        return list(self.joints)

    def description(self, timeout=5.0):
        end = time.time() + timeout
        while self.urdf is None and time.time() < end:
            time.sleep(0.05)
        if self.urdf is None:
            raise RuntimeError('no /robot_description')
        return self.urdf

    def trajectory_controller(self):
        """Make the trajectory controller the one driving the arm."""
        _, ListControllers, SwitchController, _, _ = self.types
        if not self.list.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('no /controller_manager/list_controllers')
        res = self.wait(self.list.call_async(ListControllers.Request()), 5.0)
        active = {c.name for c in res.controller if c.state == 'active'} if res else set()
        if JTC in active:
            return
        from builtin_interfaces.msg import Duration
        req = SwitchController.Request()
        req.activate_controllers = [JTC]
        req.deactivate_controllers = [c for c in EXCLUSIVE if c in active]
        req.strictness = SwitchController.Request.STRICT
        req.activate_asap = True
        req.timeout = Duration(sec=5)
        if not self.switch.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('no /controller_manager/switch_controller')
        out = self.wait(self.switch.call_async(req), 15.0)
        if out is None or not out.ok:
            raise RuntimeError('could not switch to %s (active: %s)' % (JTC, sorted(active)))

    def go_to(self, joints, speed=0.25):
        """A joint move to `joints`: by MoveIt, or straight in joint space at `speed` rad/s."""
        q0 = self.current()
        if max(abs(a - b) for a, b in zip(q0, joints)) < 1e-3:
            return
        if self.via == 'moveit':
            JointSpace = self.types[3]
            if not self.moveit.wait_for_server(timeout_sec=5.0):
                raise RuntimeError('no MoveIt bridge; start the bringup with moveit:=true or use --via direct')
            goal = JointSpace.Goal()
            goal.target_joints.name = JOINTS
            goal.target_joints.position = [float(q) for q in joints]
            goal.duration_sec = 0.0
            h = self.wait(self.moveit.send_goal_async(goal), 10.0)
            if h is None or not h.accepted:
                raise RuntimeError('MoveIt refused the joint goal')
            res = self.wait(h.get_result_async(), 120.0)
            if res is None or not res.result.is_completed:
                raise RuntimeError('MoveIt joint move failed: %s' % (res.result.message if res else 'timeout'))
        else:
            span = max(abs(a - b) for a, b in zip(q0, joints))
            self.follow([q0, list(joints)], [0.0, span / speed + 1.0])
        left = max(abs(a - b) for a, b in zip(self.current(), joints))
        if left > 0.01:
            raise RuntimeError('arrived %.3f rad from the target' % left)

    def follow(self, points, times):
        from rclpy.duration import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint
        FollowJointTrajectory = self.types[0]
        if not self.jtc.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('no %s action server' % JTC)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        for t, q in zip(times, points):
            p = JointTrajectoryPoint()
            p.positions = [float(x) for x in q]
            p.time_from_start = Duration(seconds=float(t) + 0.2).to_msg()
            goal.trajectory.points.append(p)
        h = self.wait(self.jtc.send_goal_async(goal), 10.0)
        if h is None or not h.accepted:
            raise RuntimeError('trajectory refused')
        res = self.wait(h.get_result_async(), times[-1] + 30.0)
        if res is None or res.result.error_code != 0:
            raise RuntimeError('trajectory did not finish: %s' % (res.result.error_string if res else 'timeout'))

    def pulse(self, output, seconds):
        ToolIO = self.types[4]
        if not self.tool_io.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('no %s: start the bringup with tool_io on' % TOOL_IO)
        goal = ToolIO.Goal()
        goal.kind = ToolIO.Goal.KIND_DO_PULSE
        goal.index = int(output)
        goal.value = float(seconds)
        h = self.wait(self.tool_io.send_goal_async(goal), 10.0)
        if h is None or not h.accepted:
            raise RuntimeError('the tool I/O goal was rejected')
        res = self.wait(h.get_result_async(), seconds + 10.0)
        if res is None:
            raise RuntimeError('no tool I/O result')
        r = res.result
        return r.success, 'DO%d %.2f s: code %d, outputs 0x%04x %s' % (
            output, seconds, r.code, r.digital_outputs, r.message)

    def close(self):
        import rclpy
        self.node.destroy_node()
        rclpy.shutdown()


# --------------------------------------------------------------------------- commands
def couple(cell, model, data, fid, rack, name, lock, speed, log, command):
    """Undock (lock) or dock (release) at one slot; with an exit, the loaded flange takes it."""
    slot = rack['slots'][name]
    path, length, legs = describe(model, data, fid, name, slot)
    times = flange_path.cosine_times(length, len(path), speed)

    def line(points, mm, step):
        t = flange_path.cosine_times(mm / 1000.0, len(points), speed)
        cell.follow(points, t)
        log.row(command, name, step, True, '%.0f mm in %.1f s' % (mm, t[-1]))

    cell.trajectory_controller()
    if not lock and legs:
        # Docking a tool the rack holds from below: come in the way it leaves.
        cell.go_to(legs[-1][0][-1])
        log.row(command, name, 'exit end', True, 'joints %s' % ['%.4f' % q for q in legs[-1][0][-1]])
        for k, (leg, n) in reversed(list(enumerate(legs))):
            line(list(reversed(leg)), 1000 * n, 'in leg %d' % (k + 1))
    else:
        cell.go_to(path[0])
        log.row(command, name, 'above', True, 'joints %s' % ['%.4f' % q for q in path[0]])
        cell.follow(path, times)
        log.row(command, name, 'down', True, '%.0f mm in %.1f s' % (1000 * length, times[-1]))
    output = rack['lock_do'] if lock else rack['release_do']
    ok, detail = cell.pulse(output, rack['pulse_s'])
    log.row(command, name, 'lock' if lock else 'release', ok, detail)
    if not ok:
        raise RuntimeError('the pulse failed; the arm stays docked: ' + detail)
    time.sleep(rack['settle_s'])
    if lock and legs:
        for k, (leg, n) in enumerate(legs):
            line(leg, 1000 * n, 'out leg %d' % (k + 1))
        log.row(command, name, 'out', True, 'the flange carries the tool')
    else:
        cell.follow(list(reversed(path)), times)
        log.row(command, name, 'up', True, 'the flange %s' % ('carries the tool' if lock else 'is empty'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['teach', 'show', 'lock', 'release', 'dock', 'undock', 'change'])
    ap.add_argument('slots', nargs='*')
    ap.add_argument('--rack', default=DEFAULT_RACK)
    ap.add_argument('--approach', default='0,0,0.08', help='teach: docked -> above, base frame [m]')
    ap.add_argument('--exit', action='append', default=[], metavar='X,Y,Z',
                    help='teach: one leg of the loaded flange\'s way out of the slot, in order from docked,'
                         ' base frame [m]; repeat for each leg')
    ap.add_argument('--via', choices=['moveit', 'direct'], default='moveit')
    ap.add_argument('--approach-speed', type=float, default=0.020, help='peak speed on the line [m/s]')
    ap.add_argument('--dry-run', action='store_true', help='plan and print, move nothing')
    ap.add_argument('--offline', action='store_true', help='plan on the xacro description, no robot')
    a = ap.parse_args()

    need = {'teach': 1, 'show': 0, 'lock': 0, 'release': 0, 'dock': 1, 'undock': 1, 'change': 2}[a.command]
    if len(a.slots) != need:
        ap.error('%s takes %d slot name(s)' % (a.command, need))
    if not 0.001 <= a.approach_speed <= 0.05:
        ap.error('--approach-speed is 0.001-0.05 m/s')
    rack = load_rack(a.rack)
    for name in a.slots if a.command != 'teach' else []:
        if name not in rack['slots']:
            sys.exit('slot %s is not taught in %s (taught: %s)' % (name, a.rack, sorted(rack['slots'])))

    if a.offline:
        model, data, fid = flange_path.model_from_urdf(flange_path.urdf_from_xacro('hardware:=mock'))
        return 0 if show(model, data, fid, rack, a.slots or sorted(rack['slots'])) else 1

    cell = Cell(a.via)
    log = Log(LOG)
    try:
        if a.command == 'teach':
            approach = [float(v) for v in a.approach.split(',')]
            if len(approach) != 3 or math.dist([0, 0, 0], approach) < 0.02:
                sys.exit('--approach is X,Y,Z in m, at least 2 cm long')
            legs = [[float(v) for v in leg.split(',')] for leg in a.exit]
            if any(len(leg) != 3 or math.dist([0, 0, 0], leg) < 0.001 for leg in legs):
                sys.exit('each --exit is X,Y,Z in m, at least 1 mm long')
            model, data, fid = flange_path.model_from_urdf(cell.description())
            rack['slots'][a.slots[0]] = {'docked': [round(q, 6) for q in cell.current()], 'approach': approach}
            if legs:
                rack['slots'][a.slots[0]]['exit'] = legs
            describe(model, data, fid, a.slots[0], rack['slots'][a.slots[0]])   # refuses an unreachable line
            if not a.dry_run:
                save_rack(a.rack, rack)
                log.row('teach', a.slots[0], 'docked', True, str(rack['slots'][a.slots[0]]))
            return 0
        if a.command in ('lock', 'release'):
            if a.dry_run:
                return 0
            ok, detail = cell.pulse(rack['lock_do' if a.command == 'lock' else 'release_do'], rack['pulse_s'])
            log.row(a.command, '', a.command, ok, detail)
            return 0 if ok else 1
        model, data, fid = flange_path.model_from_urdf(cell.description())
        if a.command == 'show' or a.dry_run:
            return 0 if show(model, data, fid, rack, a.slots or sorted(rack['slots'])) else 1
        if a.command == 'dock':
            couple(cell, model, data, fid, rack, a.slots[0], False, a.approach_speed, log, 'dock')
        elif a.command == 'undock':
            couple(cell, model, data, fid, rack, a.slots[0], True, a.approach_speed, log, 'undock')
        else:
            couple(cell, model, data, fid, rack, a.slots[0], False, a.approach_speed, log, 'change')
            couple(cell, model, data, fid, rack, a.slots[1], True, a.approach_speed, log, 'change')
        return 0
    except RuntimeError as e:
        log.row(a.command, ' '.join(a.slots), 'error', False, str(e))
        return 1
    finally:
        cell.close()


if __name__ == '__main__':
    sys.exit(main())
