#!/usr/bin/env python3
"""Change tools on the FR5 through the Magbot changer: teach the rack, dock, undock.

    tool_change.py teach SLOT [--approach X,Y,Z ...] [--exit X,Y,Z ...] [--entry X,Y,Z ...] [--leave X,Y,Z ...]
                              [--press M]
                                                    record the docked flange pose of SLOT from /joint_states
    tool_change.py show                             the rack as taught, and each slot's paths
    tool_change.py lock | release                   one Magbot pulse, the arm untouched (bench check)
    tool_change.py home                             by MoveIt to the rack's home (else the registry task home)
    tool_change.py line --by X,Y,Z                  one straight line from where the arm is (base frame, m)
    tool_change.py goto SLOT approach|exit|entry    MoveIt to the far end of that path of SLOT
    tool_change.py leg SLOT approach|exit|entry K in|out
                                                    leg K (1 = the one at docked) of that path, as taught:
                                                    absolute, so a MoveIt arrival error does not carry on
                                                    (with lock / release / line / home: a cycle one step at a time)
    tool_change.py dock SLOT                        put the tool on the flange into SLOT and let go of it
    tool_change.py undock SLOT                      take the tool in SLOT onto the flange
    tool_change.py change FROM TO                   dock FROM, then undock TO
    options: --rack FILE  --via moveit|direct  --approach-speed M/S  --home  --dry-run  --offline

A slot is taught at ONE pose, docked: the flange mated with the tool standing
in the rack. Jog the arm there on the pendant with the bringup stopped, start
the bringup (it latches the measured pose and commands nothing), then `teach`.

The EMPTY flange's way in and out is the approach: --approach legs in order
from the docked pose outward (base frame, each a straight line with the
flange's attitude held; default one leg, 8 cm straight up). Its far end is
where the arm goes first, by MoveIt (or a direct joint move with --via direct),
before it comes in along the legs reversed.

A rack that holds its tool from below (a fork under the AG-95's flange) will not
let a LOADED flange leave straight up. Such a slot also takes an exit, the
LOADED flange's way, taught as --exit legs the same way, e.g. --exit 0,0,0.0027
--exit -0.076,0,0 --exit 0,0,0.08 for: lift off the fork, slide out toward the
robot, rise. Without an exit the loaded flange uses the approach too.

The loaded flange may come IN another way than it leaves: --entry legs, again
from docked outward, e.g. --entry 0,0,0.001 --entry -0.126,0,0 --entry 0,0,0.0833
to slide in 1 mm over the seat rather than at the exit's 4.3 mm. Without an
entry, dock comes in along the exit reversed. --press M has undock lock the tool
M lower than docked (the master pressed onto the slave) and come back up to
docked before it leaves.

The EMPTY flange may also leave after the release another way than it comes in
for undock: --leave legs, from docked outward, e.g. --leave 0,0,0.0035 --leave
-0.082,0,0 --leave 0,0,0.12 for the stir rod, which the empty master takes from
straight above (--approach 0,0,0.12) but leaves the way the loaded one does.
Without a leave, dock leaves by the approach.

undock: approach end -> approach reversed -> [press] lock pulse [unpress] -> settle -> exit legs
dock:   entry end    -> entry reversed    -> release pulse -> settle -> leave legs (else approach), flange empty

undock started from the docked pose itself (the arm jogged there, or `teach`
just run) skips the way in and pulses where it stands. --home ends either
command at the rack file's home (else the registry's task home), by MoveIt;
neither MoveIt nor the planning scene knows the rack, so the legs must leave
the flange clear of it first.

Each line runs on the trajectory controller at a cosine speed profile peaking
at --approach-speed (default: the slot's line_speed in the rack file, else 20 mm/s:
8 cm in 6.3 s), and stops at its end, so a path turns its corners at rest. MoveIt
moves (goto, home, the way to a slot) last at least the furthest joint's travel
over --joint-speed (default: the slot's joint_speed, else 0.25 rad/s). The Magbot pulses go out through the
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
import re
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
    """Write the rack, keeping the file's leading comment lines (the notes on why a value is what it is)."""
    head = ('# Taught by tool_change.py teach; joints in rad (j1..j6), approach, exit and entry legs\n'
            '# in m, base frame.\n')
    if os.path.exists(path):
        with open(path) as f:
            old = []
            for line in f:
                if not line.startswith('#'):
                    break
                old.append(line)
        if old:
            head = ''.join(old)
    # Dump first: a value yaml cannot represent must not leave the file half written.
    body = yaml.safe_dump(rack, sort_keys=False, default_flow_style=None)
    with open(path, 'w') as f:
        f.write(head + body)


#: At the docked pose already, within this on every joint [rad]: undock pulses where it stands.
AT_DOCKED = 0.002
RESUME_TOL = 0.01   # rad: --resume-out's check that the arm stands where the last leg ended


def leg_list(slot, key):
    """A slot's legs under `key` as [[x, y, z], ...]; an approach taught as one vector is one leg."""
    v = slot.get(key) or []
    if v and not isinstance(v[0], (list, tuple)):
        v = [v]
    return [list(map(float, d)) for d in v]


def legs_of(model, data, fid, slot, key):
    """[(path, length [m])] of the slot's `key` legs from docked outward, in order; [] if none."""
    legs, q = [], slot['docked']
    for k, delta in enumerate(leg_list(slot, key)):
        try:
            path = flange_path.straight_line(model, data, fid, q, delta)
        except RuntimeError as e:
            raise RuntimeError('%s leg %d %s: %s' % (key, k + 1, delta, e))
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
    """(approach, exit, entry, press path, leave) of a slot, printed; RuntimeError when a leg is unreachable.
    The exit is the approach when the slot has none, the entry the exit, and the leave the approach."""
    _, docked = flange_path.fk(model, data, fid, slot['docked'])
    print('%s: docked wrist3 at (%.3f, %.3f, %.3f) m, joints %s'
          % (name, *docked.translation, ['%.4f' % q for q in slot['docked']]))
    got = {}
    for key, who in (('approach', 'empty, in'), ('exit', 'loaded, out'), ('entry', 'loaded, in'),
                     ('leave', 'empty, out after release')):
        legs = legs_of(model, data, fid, slot, key)
        if not legs:
            continue
        _, end = flange_path.fk(model, data, fid, legs[-1][0][-1])
        pts = [q for path, _ in legs for q in path]
        span = [max(q[i] for q in pts) - min(q[i] for q in pts) for i in range(6)]
        print('%s: %s (%s) %s m in %d legs, %.0f mm, joint travel %s rad; far end wrist3'
              ' (%.3f, %.3f, %.3f) m, joints %s'
              % (name, key, who, leg_list(slot, key), len(legs), 1000 * sum(n for _, n in legs),
                 ['%.3f' % s for s in span], *end.translation, ['%.4f' % q for q in legs[-1][0][-1]]))
        got[key] = legs
    if 'approach' not in got:
        raise RuntimeError('no approach')
    approach = got['approach']
    exit_ = got.get('exit', approach)
    entry = got.get('entry', exit_)
    press = float(slot.get('press') or 0.0)
    down = None
    if press > 0:
        down = flange_path.straight_line(model, data, fid, slot['docked'], [0.0, 0.0, -press])
        print('%s: undock locks %.1f mm below docked, and comes back up before it leaves' % (name, 1000 * press))
    return approach, exit_, entry, down, got.get('leave', approach)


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
        self.joint_speed = 0.25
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

    def trajectory_controller(self, attempts=3):
        """Make the trajectory controller the one driving the arm.

        A switch that fails is tried again after a second, up to `attempts` times:
        "could not switch ... (active: [])" came up now and then at a command's start
        (the controller list read back empty), and the retry always went through.
        Nothing moves on a failed switch."""
        for attempt in range(attempts):
            try:
                return self._switch_to_jtc()
            except RuntimeError:
                if attempt == attempts - 1:
                    raise
                time.sleep(1.0)

    def _switch_to_jtc(self):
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

    def go_to(self, joints, speed=None):
        """A joint move to `joints`: by MoveIt, or straight in joint space at `speed` rad/s
        (default self.joint_speed, --joint-speed)."""
        speed = speed or self.joint_speed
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
            # The bridge's duration_sec is the motion's MINIMUM length and must
            # be positive (0 is rejected): no faster than `speed` on the joint
            # that moves furthest, as the direct move below.
            goal.duration_sec = max(2.0, max(abs(a - b) for a, b in zip(q0, joints)) / speed)
            # Right after a controller switch the bridge refuses goals until it sees the
            # trajectory controller active ("static floor planning scene is not ready",
            # ~0.4 s on 2026-12-06 after a replay parked the arm on another controller).
            # A refused goal moves nothing, so ask again for up to 5 s.
            deadline = time.time() + 5.0
            while True:
                h = self.wait(self.moveit.send_goal_async(goal), 10.0)
                if h is not None and h.accepted:
                    break
                if time.time() > deadline:
                    raise RuntimeError('MoveIt refused the joint goal')
                time.sleep(0.5)
            res = self.wait(h.get_result_async(), 120.0)
            if res is None or not res.result.is_completed:
                raise RuntimeError('MoveIt joint move failed: %s' % (res.result.message if res else 'timeout'))
        else:
            span = max(abs(a - b) for a, b in zip(q0, joints))
            self.follow([q0, list(joints)], [0.0, span / speed + 1.0])
        # The arm may still be settling when the trajectory's time is up: give it 2 s.
        end = time.time() + 2.0
        while True:
            left = max(abs(a - b) for a, b in zip(self.current(), joints))
            if left <= 0.01:
                break
            if time.time() > end:
                raise RuntimeError('arrived %.3f rad from the target' % left)
            time.sleep(0.05)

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
        # Stop the spin thread before the node goes: destroying it under a running
        # executor aborted the process at exit ("terminate called", 2026-12-03).
        import rclpy
        rclpy.shutdown()
        self.thread.join(timeout=2.0)
        self.node.destroy_node()


# --------------------------------------------------------------------------- commands
def couple(cell, model, data, fid, rack, name, lock, speed, log, command, out_legs=None, resume_out=None):
    """Undock (lock) or dock (release) at one slot.

    The flange comes in the way it is loaded (empty for undock: the approach;
    loaded for dock: the entry, else the exit), pulses, and leaves the way it is
    then loaded (the exit; the approach).

    out_legs N: leave by only the first N legs of the way out and stop there (the author
    2026-12-10: lock, lift the 4 mm off the seat, stop to plug in the gripper cable; and
    release, then stop before lifting (N = 0) to unplug it).
    resume_out K: the pulse is done and the arm stands where leg K-1 of the way out ends
    (K = 1: where it pulsed, docked; checked); no way in, no pulse, only legs K.. of the way
    out."""
    slot = rack['slots'][name]
    approach, exit_, entry, press, leave = describe(model, data, fid, name, slot)
    way_in, way_out = (approach, exit_) if lock else (entry, leave)
    key_in = 'approach' if lock else ('entry' if slot.get('entry') else 'exit')
    key_out = 'exit' if lock else ('leave' if slot.get('leave') else 'approach')
    n_out = len(way_out)
    if out_legs is not None and not 0 <= out_legs <= n_out:
        raise RuntimeError('--out-legs %d: the %s of %s has %d legs' % (out_legs, key_out, name, n_out))
    if resume_out is not None and not 1 <= resume_out <= n_out:
        raise RuntimeError('--resume-out %d: the %s of %s has %d legs (resume at 1..%d)'
                           % (resume_out, key_out, name, n_out, n_out))
    if resume_out == 1 and lock and press is not None:
        raise RuntimeError('--resume-out 1: %s is pressed when it locks; resume after the unpress' % name)

    def line(points, mm, step):
        t = flange_path.cosine_times(mm / 1000.0, len(points), speed)
        cell.follow(points, t)
        log.row(command, name, step, True, '%.0f mm in %.1f s' % (mm, t[-1]))

    cell.trajectory_controller()
    if resume_out is not None:
        stop = way_out[resume_out - 2][0][-1] if resume_out >= 2 else slot['docked']
        where = 'out leg %d ends' % (resume_out - 1) if resume_out >= 2 else 'it pulsed (docked)'
        off = max(abs(a - b) for a, b in zip(cell.current(), stop))
        if off > RESUME_TOL:
            raise RuntimeError('--resume-out %d: the arm is %.4f rad from where %s (> %.3f); '
                               'nothing moved' % (resume_out, off, where, RESUME_TOL))
        log.row(command, name, 'resume', True, 'where %s (%.4f rad off)' % (where, off))
        for k in range(resume_out - 1, n_out):
            leg, n = way_out[k]
            line(leg, 1000 * n, 'out leg %d (%s)' % (k + 1, key_out))
        log.row(command, name, 'out', True, 'the flange %s' % ('carries the tool' if lock else 'is empty'))
        return True
    off = max(abs(a - b) for a, b in zip(cell.current(), slot['docked']))
    if lock and off <= AT_DOCKED:
        log.row(command, name, 'in', True, 'already docked (%.4f rad off): no way in' % off)
    else:
        far = way_in[-1][0][-1]
        cell.go_to(far)
        log.row(command, name, '%s end' % key_in, True, 'joints %s' % ['%.4f' % q for q in far])
        for k, (leg, n) in reversed(list(enumerate(way_in))):
            line(list(reversed(leg)), 1000 * n, 'in leg %d' % (k + 1))
    pressed = lock and press is not None
    if pressed:
        line(press, 1000 * float(slot['press']), 'press')
    output = rack['lock_do'] if lock else rack['release_do']
    ok, detail = cell.pulse(output, rack['pulse_s'])
    log.row(command, name, 'lock' if lock else 'release', ok, detail)
    if not ok:
        raise RuntimeError('the pulse failed; the arm stays docked: ' + detail)
    time.sleep(rack['settle_s'])
    if pressed:
        line(list(reversed(press)), 1000 * float(slot['press']), 'unpress')
    for k, (leg, n) in enumerate(way_out[:out_legs]):
        line(leg, 1000 * n, 'out leg %d (%s)' % (k + 1, key_out))
    if out_legs is not None and out_legs < n_out:
        log.row(command, name, 'stop', True, '%s (%s, %d legs): %s; --resume-out %d goes on'
                % ('after out leg %d' % out_legs if out_legs else 'before the first out leg', key_out, n_out,
                   'the tool is still in the rack' if lock else 'the released tool is in the rack, the flange '
                   'still at it', out_legs + 1))
        return False
    log.row(command, name, 'out', True, 'the flange %s' % ('carries the tool' if lock else 'is empty'))
    return True


def go_home(cell, rack, log, command):
    """The rack file's own `home` (joints) if it has one, else the registry's task home."""
    if rack.get('home'):
        home, where = [float(q) for q in rack['home']], 'rack home'
    else:
        from cho_robot_config import load_robot_config, task_home_pose
        home, where = [float(q) for q in task_home_pose(load_robot_config('fr5'))], 'registry task home'
    cell.trajectory_controller()
    cell.go_to(home)
    log.row(command, '', 'home', True, '%s, joints %s' % (where, ['%.4f' % q for q in home]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['teach', 'show', 'lock', 'release', 'home', 'line', 'goto', 'leg',
                                        'dock', 'undock', 'change'])
    ap.add_argument('slots', nargs='*')
    ap.add_argument('--by', metavar='X,Y,Z', help='line: the straight line from where the arm is, base frame [m]')
    ap.add_argument('--rack', default=DEFAULT_RACK)
    ap.add_argument('--approach', action='append', default=None, metavar='X,Y,Z',
                    help='teach: one leg of the empty flange\'s way out of the slot, in order from docked,'
                         ' base frame [m]; repeat for each leg (default one leg, 0,0,0.08)')
    ap.add_argument('--exit', action='append', default=[], metavar='X,Y,Z',
                    help='teach: one leg of the loaded flange\'s way out of the slot, in order from docked,'
                         ' base frame [m]; repeat for each leg')
    ap.add_argument('--entry', action='append', default=[], metavar='X,Y,Z',
                    help='teach: the loaded flange\'s way IN, as legs from docked outward like --exit'
                         ' (default: the exit)')
    ap.add_argument('--leave', action='append', default=[], metavar='X,Y,Z',
                    help='teach: the EMPTY flange\'s way OUT after the release, as legs from docked outward'
                         ' (default: the approach)')
    ap.add_argument('--press', type=float, default=0.0, metavar='M',
                    help='teach: undock locks this far below docked [m], then comes back up')
    ap.add_argument('--via', choices=['moveit', 'direct'], default='moveit')
    ap.add_argument('--approach-speed', type=float, default=None,
                    help='peak speed on the line [m/s] (default: the slot\'s line_speed, else 0.020)')
    ap.add_argument('--joint-speed', type=float, default=None,
                    help='MoveIt (goto, home, the way to a slot): the joint that moves furthest goes no'
                         ' faster than this [rad/s] (default: the slot\'s joint_speed, else 0.25);'
                         ' the bringup\'s MoveIt scaling may still slow it')
    ap.add_argument('--home', action='store_true', help='dock/undock/change: end at the registry\'s task home')
    ap.add_argument('--out-legs', type=int, default=None, metavar='N',
                    help='undock/dock (change: its dock half): leave by only the first N legs of the way out and '
                         'stop at the rack (undock 1 = locked and 4 mm off the seat; dock 0 = released, before '
                         'lifting); not with --home')
    ap.add_argument('--resume-out', type=int, default=None, metavar='K',
                    help='undock/dock (change: its dock half): the pulse is done and the arm stands where out leg '
                         'K-1 ends (K = 1: where it pulsed), as an --out-legs K-1 run left it: run out legs K.. '
                         'only, no way in, no pulse (change then takes TO); with --home as usual')
    ap.add_argument('--dry-run', action='store_true', help='plan and print, move nothing')
    ap.add_argument('--offline', action='store_true', help='plan on the xacro description, no robot')
    # argparse takes "-0.076,0,0" for an option (it only knows plain negative numbers), so
    # `--exit -0.076,0,0` as the docs and the rack generators print it would be refused:
    # glue a vector to the option before it.
    argv, k = [], 1
    while k < len(sys.argv):
        if (sys.argv[k] in ('--approach', '--exit', '--entry', '--leave', '--by') and k + 1 < len(sys.argv)
                and re.fullmatch(r'-?[\d.]+(,-?[\d.]+){2}', sys.argv[k + 1])):
            argv.append('%s=%s' % (sys.argv[k], sys.argv[k + 1]))
            k += 2
        else:
            argv.append(sys.argv[k])
            k += 1
    a = ap.parse_args(argv)

    need = {'teach': 1, 'show': 0, 'lock': 0, 'release': 0, 'home': 0, 'line': 0, 'goto': 2, 'leg': 4,
            'dock': 1, 'undock': 1, 'change': 2}[a.command]
    if len(a.slots) != need:
        ap.error('%s takes %d argument(s)' % (a.command, need))
    if (a.out_legs is not None or a.resume_out is not None) and a.command not in ('undock', 'dock', 'change'):
        ap.error('--out-legs / --resume-out are for undock, dock and change (its dock half)')
    if a.out_legs is not None and (a.home or a.resume_out is not None):
        ap.error('--out-legs stops with the tool still in the rack: not with --home or --resume-out')
    if a.command == 'goto':
        if a.slots[1] not in ('approach', 'exit', 'entry', 'leave'):
            ap.error('goto SLOT approach|exit|entry|leave')
        a.slots, a.path = a.slots[:1], a.slots[1]
    if a.command == 'leg':
        if a.slots[1] not in ('approach', 'exit', 'entry', 'leave') or not a.slots[2].isdigit() \
                or a.slots[3] not in ('in', 'out'):
            ap.error('leg SLOT approach|exit|entry|leave K in|out')
        a.slots, a.path, a.k, a.way = a.slots[:1], a.slots[1], int(a.slots[2]), a.slots[3]
    if a.command == 'line':
        by = [float(v) for v in (a.by or '').split(',') if v.strip()]
        if len(by) != 3 or not 0.0005 <= math.dist([0, 0, 0], by) <= 0.25:
            ap.error('line --by X,Y,Z, 0.5 mm to 0.25 m')
    rack = load_rack(a.rack)

    def speeds(name=None):
        """(line m/s, joint rad/s): the option, else the slot's line_speed / joint_speed, else 0.020 / 0.25."""
        slot = rack['slots'].get(name) or {}
        line_speed = a.approach_speed or float(slot.get('line_speed') or 0.020)
        joint_speed = a.joint_speed or float(slot.get('joint_speed') or 0.25)
        if not 0.001 <= line_speed <= 0.05:
            sys.exit('line speed %.3f m/s: it is 0.001-0.05 m/s' % line_speed)
        if not 0.05 <= joint_speed <= 1.0:
            sys.exit('joint speed %.3f rad/s: it is 0.05-1.0 rad/s' % joint_speed)
        return line_speed, joint_speed

    for name in [None] + list(a.slots if a.command != 'teach' else []):
        speeds(name)   # refuse a bad value before anything moves
    for name in a.slots if a.command != 'teach' else []:
        if name not in rack['slots']:
            sys.exit('slot %s is not taught in %s (taught: %s)' % (name, a.rack, sorted(rack['slots'])))

    if a.offline:
        model, data, fid = flange_path.model_from_urdf(flange_path.urdf_from_xacro('hardware:=mock'))
        return 0 if show(model, data, fid, rack, a.slots or sorted(rack['slots'])) else 1

    cell = Cell(a.via)
    first = a.slots[0] if a.slots and a.command != 'teach' else None
    line_speed, cell.joint_speed = speeds(first)
    log = Log(LOG)
    try:
        if a.command == 'teach':
            approach = [[float(v) for v in leg.split(',')] for leg in (a.approach or ['0,0,0.08'])]
            if any(len(leg) != 3 for leg in approach) or math.dist([0, 0, 0], approach[0]) < 0.02:
                sys.exit('each --approach is X,Y,Z in m, the first at least 2 cm long')
            legs = [[float(v) for v in leg.split(',')] for leg in a.exit]
            entry = [[float(v) for v in leg.split(',')] for leg in a.entry]
            leave = [[float(v) for v in leg.split(',')] for leg in a.leave]
            if any(len(leg) != 3 or math.dist([0, 0, 0], leg) < 0.001 for leg in legs + entry + leave):
                sys.exit('each --exit / --entry / --leave is X,Y,Z in m, at least 1 mm long')
            if not 0.0 <= a.press <= 0.005:
                sys.exit('--press is 0-0.005 m')
            model, data, fid = flange_path.model_from_urdf(cell.description())
            rack['slots'][a.slots[0]] = {'docked': [round(q, 6) for q in cell.current()],
                                         'approach': approach if len(approach) > 1 else approach[0]}
            if legs:
                rack['slots'][a.slots[0]]['exit'] = legs
            if entry:
                rack['slots'][a.slots[0]]['entry'] = entry
            if leave:
                rack['slots'][a.slots[0]]['leave'] = leave
            if a.press:
                rack['slots'][a.slots[0]]['press'] = a.press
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
        if a.command == 'home':
            if not a.dry_run:
                go_home(cell, rack, log, 'home')
            return 0
        model, data, fid = flange_path.model_from_urdf(cell.description())
        if a.command == 'line':
            q0 = cell.current()
            path = flange_path.straight_line(model, data, fid, q0, by)
            _, w0 = flange_path.fk(model, data, fid, q0)
            _, w1 = flange_path.fk(model, data, fid, path[-1])
            print('line %s m: wrist3 (%.4f, %.4f, %.4f) -> (%.4f, %.4f, %.4f), %d points, joint travel %s rad'
                  % (by, *w0.translation, *w1.translation, len(path),
                     ['%.3f' % (max(q[i] for q in path) - min(q[i] for q in path)) for i in range(6)]))
            if a.dry_run:
                return 0
            cell.trajectory_controller()
            mm = 1000 * math.dist([0, 0, 0], by)
            t = flange_path.cosine_times(mm / 1000.0, len(path), line_speed)
            cell.follow(path, t)
            log.row('line', '', 'line %s' % by, True, '%.1f mm in %.1f s' % (mm, t[-1]))
            return 0
        if a.command == 'leg':
            approach, exit_, entry, _, leave = describe(model, data, fid, a.slots[0], rack['slots'][a.slots[0]])
            legs = {'approach': approach, 'exit': exit_, 'entry': entry, 'leave': leave}[a.path]
            if not 1 <= a.k <= len(legs):
                sys.exit('%s has %d legs' % (a.path, len(legs)))
            path, n = legs[a.k - 1]
            points = list(path) if a.way == 'out' else list(reversed(path))
            _, w0 = flange_path.fk(model, data, fid, cell.current())
            _, w1 = flange_path.fk(model, data, fid, points[0])
            _, w2 = flange_path.fk(model, data, fid, points[-1])
            print('leg %s %d %s: the arm at (%.4f, %.4f, %.4f), the leg %.1f mm from (%.4f, %.4f, %.4f) to'
                  ' (%.4f, %.4f, %.4f); off its start by %.1f mm'
                  % (a.path, a.k, a.way, *w0.translation, 1000 * n, *w1.translation, *w2.translation,
                     1000 * math.dist(w0.translation, w1.translation)))
            if math.dist(w0.translation, w1.translation) > 0.003:
                sys.exit('the arm is more than 3 mm from the start of that leg: refused')
            if a.dry_run:
                return 0
            cell.trajectory_controller()
            t = flange_path.cosine_times(n, len(points), line_speed)
            cell.follow(points, t)
            log.row('leg', a.slots[0], '%s %d %s' % (a.path, a.k, a.way), True, '%.1f mm in %.1f s' % (1000 * n, t[-1]))
            return 0
        if a.command == 'goto':
            approach, exit_, entry, _, leave = describe(model, data, fid, a.slots[0], rack['slots'][a.slots[0]])
            far = {'approach': approach, 'exit': exit_, 'entry': entry, 'leave': leave}[a.path][-1][0][-1]
            if a.dry_run:
                return 0
            cell.trajectory_controller()
            cell.go_to(far)
            log.row('goto', a.slots[0], '%s end' % a.path, True, 'joints %s' % ['%.4f' % q for q in far])
            return 0
        if a.command == 'show' or a.dry_run:
            return 0 if show(model, data, fid, rack, a.slots or sorted(rack['slots'])) else 1
        part = dict(out_legs=a.out_legs, resume_out=a.resume_out)
        if a.command == 'dock':
            couple(cell, model, data, fid, rack, a.slots[0], False, line_speed, log, 'dock', **part)
        elif a.command == 'undock':
            couple(cell, model, data, fid, rack, a.slots[0], True, line_speed, log, 'undock', **part)
        else:
            # --out-legs / --resume-out act on the first half (the dock of FROM): change ag95 stir_rod
            # --out-legs 0 releases the AG-95 and stops; --resume-out 1 leaves it, then takes TO.
            if not couple(cell, model, data, fid, rack, a.slots[0], False, line_speed, log, 'change', **part):
                return 0
            line_speed, cell.joint_speed = speeds(a.slots[1])
            couple(cell, model, data, fid, rack, a.slots[1], True, line_speed, log, 'change')
        if a.home:
            go_home(cell, rack, log, a.command)
        return 0
    except RuntimeError as e:
        log.row(a.command, ' '.join(a.slots), 'error', False, str(e))
        return 1
    finally:
        cell.close()


if __name__ == '__main__':
    sys.exit(main())
