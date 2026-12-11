#!/usr/bin/env python3
"""Run the planned part of a real-cell workflow straight through: the transfer(s), then the stir.

Case A (two beakers, one transfer):
    run_chain.py PARAMS --receiver E [--source D --obstacle O --grams 30]
    run_chain.py --move BASE --receiver E --out DIR --run N --case receiver_blocks_source

Round two's scenario A, B, C (author 2026-12-08: transfer A->B by weight, pour all of B into C,
stir C; "Whole chain each run"), all plans made beforehand:
    run_chain.py AB_PARAMS --params2 BC_PARAMS --move C_MOVE_BASE --grams 30 --tip-z Z
                 --source beaker1 --receiver beaker2 --receiver2 beaker3
                 --out DIR --run N --case c_blocks_a|c_clear [--move-at auto|first|between]
or one piece at a time, perceiving and planning in between (same --out and --run; each call
carries on from the run's first step not yet done, and the plans already given carry over):
    C blocks:  run_chain.py --move C_MOVE_BASE ... --stop-after rearrange
               (perceive, plan A->B and B->C)  run_chain.py AB_PARAMS --params2 BC_PARAMS ... --tip-z Z
    C clear:   run_chain.py AB_PARAMS --move C_MOVE_BASE ... --stop-after to_stir_spot
               (perceive, plan B->C)           run_chain.py --params2 BC_PARAMS ... --tip-z Z

C's move by script instead of a plan (the author 2026-12-09: "rearrange는 간단한 pick and place니깐
... 그냥 제어로 하자. 굳이 TAMP를 쓸 필요가 있나 싶어"): --rearrange-to X,Y,H --survey W.txt in place of
--move BASE runs rearrange.py (a top grasp, every pose checked against the cell) from where the wrist
survey W.txt has C, onto the support of height H [m] at (X, Y); e.g. --rearrange-to 0.45,0.05,0.047.
    C blocks:  run_chain.py --rearrange-to X,Y,H --survey W0 ... --stop-after rearrange
               (survey again, plan A->B and B->C)  run_chain.py AB_PARAMS --params2 BC_PARAMS ...
    C clear:   (plan A->B on W0)  run_chain.py AB_PARAMS --rearrange-to X,Y,H --survey W0 ... --stop-after to_stir_spot
               (survey again, plan B->C)           run_chain.py --params2 BC_PARAMS ...
The blocking rule, the layout check and the record read C's start, A and the two supports from W0
and --rearrange-to as they read a --move plan's REQUEST.env.

--check-only runs every check above (and rearrange.py --offline for a scripted move), prints the
chain and stops: nothing moves and no run_NNN.json is written. Plans on --assume positions are
accepted there (noted), so a sim layout can be checked end to end.

Common options: [--rod-length 0.350 --depth 0.005] [--replay-speed 0.45] [--end change|dock]
                [--bringup-log FILE] [--start STEP] [--stop-after STEP] [--no-relay]
                [--no-layout-check] [--check-only]

PARAMS is a transfer's task_params.yaml (check_replay.py --write-params; for B->C with
--grams all). The steps run one after another, each only when the one before it succeeded, with
no prompt between them:

    transfer      ros2 launch cho_task_manager run_task_manager.launch.py task:=sdl_beaker_transfer
                  ok = "Task finished with status: Status.SUCCESS" AND the pour action succeeded
                  (the pour is not required by the tree, so the task can succeed after a failed pour)
    transfer2     the same with --params2: B picked off the pan and poured out into C
    tool_to_rod   tool_change.py change ag95 stir_rod --home
    stir          stir.py --vessel V --rod-length L --depth H --tip-z Z   (xy perceived, height fixed)
    tool_to_ag95  tool_change.py change stir_rod ag95 --home   (--end dock: dock stir_rod --home,
                  both tools in their racks and the flange empty)

--begin rack (the flange empty, both tools in their racks; the author's full run from 12-09) puts one
step before all of these:

    ag95_from_rack  tool_change.py undock ag95 --home   (--rack-stop: --out-legs 1, locked and 4 mm up, then
    ag95_home       tool_change.py undock ag95 --resume-out 2 --home   after the cable is plugged in;
                    and tool_to_rod = change ag95 stir_rod --out-legs 0 (released, not lifted: the cable
                    comes out), then rod_home = change ag95 stir_rod --resume-out 1 --home)

--move BASE replays a plan_remote.sh --move plan (BASE = its traj_realcell_seedN, without .csv)
with sdl_trajectory_replay. Where it goes:

    --move-at only     (the default without --params2) run that one step, record it and stop; the
                       next run_chain.py with the same --out and --run appends to the same
                       run_NNN.json. Case A moved E onto the scale this way (receiver_to_scale).
    --move-at first    before the transfer: scenario A, B, C when C blocks A's pick (rearrange)
    --move-at between  between transfer and transfer2: C blocks nothing and goes to the stir spot
                       only for B -> C and the stir (to_stir_spot)
    --move-at auto     (the default with --params2) first or between from blocking_rule.py on the
                       positions the --move plan was made from (its REQUEST.env): C blocks A's +x
                       corridor -> first, else between. That is the framework's decision, recorded.

Before anything moves, the plans' REQUEST.env files are read and where each plan assumed each
vessel is printed. The chain stops before the first motion (--no-layout-check skips this) when
  - a transfer was planned for C somewhere other than where the chain will have put it, or for A
    or B somewhere other than the other plans had them (further than 20 mm);
  - a plan left out one of the two 37 mm supports, C's start spot (empty once C has moved) and
    the stir spot (empty until it has): plan every step with --support for both.
A plan made on --assume positions is refused outright, as plan_remote.sh refuses to replay it.

Each transfer first points held_vessel_relay at the vessel it lifts (`ros2 param set
/held_vessel_relay source ...`: A for the transfer, B for transfer2); --no-relay leaves it alone.
The pan is read (1.5 s mean of /scale/reading) before and after each transfer: B stands on it the
whole time, so after transfer2 it shows what B kept.

The first failure stops the chain where it is (the manuscript's Halt_And_Report); the next call
with the same --out and --run (or --start STEP) carries on after the operator has dealt with it.
The run's record keeps every attempt, the failed one too, and a run with a failure never counts
as completed. Every step's output goes to OUT/<step>.log (a later attempt to OUT/<step>.2.log)
and the console; OUT/run_NNN.json follows workflow_stats.py's schema, with the execution
side only (perception and planning are recorded by whoever planned).

Start it only on the operator's go, asked right before: the arm moves from the first second.
The shell must have ROS 2 and ros2_cell_ws sourced; the bringup, the scale relay and
held_vessel_relay must be running (held_vessel_relay OFF while perceiving for a plan).
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TAIL = ['tool_to_rod', 'stir', 'tool_to_ag95']
# --rack-stop splits tool_to_rod at the AG-95's release: tool_to_rod releases it and stops (the author
# unplugs the gripper cable), rod_home leaves it and takes the stir rod home.
TAIL_RACK_STOP = ['tool_to_rod', 'rod_home', 'stir', 'tool_to_ag95']
ALL_STEPS = ['ag95_from_rack', 'ag95_home', 'rearrange', 'receiver_to_scale', 'transfer', 'to_stir_spot', 'transfer2'] + TAIL_RACK_STOP
POURED = re.compile(r'Poured ([0-9.]+) g in ([0-9.]+) s, peak tilt ([0-9.]+) deg')
POURED_ALL = re.compile(r'Poured everything out in ([0-9.]+) s, peak tilt ([0-9.]+) deg')
LAYOUT_TOL_M = 0.020
BENCH_Z = -0.013                 # base_link z of the bench top (rearrange.py, preview_plan.py)


def run(cmd, log_path):
    """Run `cmd`, its output to the console and `log_path`; (exit code, output, seconds)."""
    t0 = time.time()
    lines = []
    with open(log_path, 'w') as log:
        log.write('$ %s\n' % ' '.join(cmd))
        p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            lines.append(line)
        p.wait()
    return p.returncode, ''.join(lines), time.time() - t0


class Pan:
    """The scale's mean reading over a short window, or None (no rclpy, no scale relay)."""

    def __init__(self, enabled=True):
        self.node = None
        self.samples = []
        if not enabled:
            return
        try:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data
            from sdl_cell_interfaces.msg import ScaleReading
            rclpy.init()
            self.rclpy = rclpy
            self.node = rclpy.create_node('run_chain_pan')
            self.node.create_subscription(ScaleReading, '/scale/reading',
                                          lambda m: self.samples.append((time.time(), m.grams)),
                                          qos_profile_sensor_data)
        except Exception as e:  # no ROS in this shell: the chain still runs, the pan is not read
            print('=== the pan will not be read (%s)' % e, flush=True)
            self.node = None

    def read(self, window=1.5):
        if self.node is None:
            return None
        flush = time.time() + 0.3  # what queued while nobody listened is older than it looks
        while time.time() < flush:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        t0 = time.time()
        while time.time() - t0 < window:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        recent = [g for t, g in self.samples if t >= t0 and math.isfinite(g)]
        return round(sum(recent) / len(recent), 2) if recent else None

    def close(self):
        if self.node is not None:
            self.node.destroy_node()
            self.rclpy.try_shutdown()


def relay(a, vessel):
    """Point held_vessel_relay at `vessel`; (ok, detail)."""
    if a.no_relay:
        return True, 'held_vessel_relay left alone'
    try:
        p = subprocess.run(['ros2', 'param', 'set', '/held_vessel_relay', 'source', vessel],
                           capture_output=True, text=True, timeout=30)
        out = (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        out, p = str(e), None
    ok = p is not None and p.returncode == 0 and 'successful' in out.lower()
    print('=== held_vessel_relay source %s: %s' % (vessel, out or ('ok' if ok else 'no answer')), flush=True)
    return ok, 'held_vessel_relay source %s %s' % (vessel, 'set' if ok else 'NOT set (%s)' % (out or 'no answer'))


def transfer(a, log_path, params, lifted, pour):
    """One transfer: relay -> pan -> task -> pan. `pour` (the record's pour dict) is filled in."""
    # The relay's `ros2 param set` (a CLI round trip, ~2 s) runs while the pan is read (~1.8 s):
    # neither needs the other, and the step starts ~2 s sooner (12-10, the author: the wait between
    # A -> B and B -> C).
    box = {}
    th = threading.Thread(target=lambda: box.update(r=relay(a, lifted)))
    th.start()
    before = a.pan.read()
    th.join()
    ok_relay, relay_detail = box.get('r', (False, 'held_vessel_relay: no answer'))
    if not ok_relay:
        return False, 0.0, relay_detail + '; is held_vessel_relay running?', None
    pour['scale_before_g'] = before
    start = os.path.getsize(a.bringup_log) if a.bringup_log and os.path.exists(a.bringup_log) else None
    code, out, sec = run(['ros2', 'launch', 'cho_task_manager', 'run_task_manager.launch.py',
                          'task:=sdl_beaker_transfer', 'robot_type:=fr5', 'task_params:=%s' % params,
                          'home_via:=moveit', 'replay_speed_scale:=%g' % a.replay_speed], log_path)
    pour['scale_after_g'] = a.pan.read()
    task_ok = 'Task finished with status: Status.SUCCESS' in out
    found = re.findall(r'\[\d+_Pour_[^\]]*\] Action (Succeeded|Failed)', out)
    pour_ok = bool(found) and found[-1] == 'Succeeded'
    grams = None
    detail = []
    if start is not None:
        with open(a.bringup_log, errors='replace') as f:
            f.seek(start)
            text = f.read()
        weighed, drained = POURED.findall(text), POURED_ALL.findall(text)
        if weighed:
            grams = float(weighed[-1][0])
            detail.append('poured %s g in %s s, peak tilt %s deg' % weighed[-1])
        elif drained:
            pour['seconds'], pour['peak_tilt_deg'] = float(drained[-1][0]), float(drained[-1][1])
            detail.append('poured everything out in %s s, peak tilt %s deg' % drained[-1])
    detail.append('task %s, pour action %s' % ('SUCCESS' if task_ok else 'not SUCCESS',
                                                found[-1].lower() if found else 'not reached'))
    detail.append('pan %s -> %s g' % (pour['scale_before_g'], pour['scale_after_g']))
    return task_ok and pour_ok and code == 0, sec, '; '.join(detail), grams


def move(a, log_path):
    base = a.move
    code, out, sec = run(['ros2', 'launch', 'cho_task_manager', 'run_task_manager.launch.py',
                          'task:=sdl_trajectory_replay', 'robot_type:=fr5',
                          'replay_trajectory:=%s.csv' % base, 'replay_meta:=%s.meta.json' % base,
                          'replay_layout:=%s_cell.yaml' % base, 'task_params:=%s.task_params.yaml' % base,
                          'home_via:=moveit', 'replay_speed_scale:=%g' % a.replay_speed], log_path)
    task_ok = 'Task finished with status: Status.SUCCESS' in out
    where = 'E is checked on the pan by the next perception' if not a.receiver2 else \
        '%s placed at the stir spot' % a.receiver2
    return task_ok and code == 0, sec, 'task %s (%s)' % ('SUCCESS' if task_ok else 'not SUCCESS', where), None


def read_survey(path):
    """{name: (x, y, z_bottom, plate_deg)} from a wrist survey file (rearrange.read_vessels)."""
    out = {}
    for line in open(path):
        f = line.split('#', 1)[0].split()
        if len(f) == 5 and f[0].startswith('beaker'):
            out[f[0]] = tuple(float(v) for v in f[1:])
    return out


def scripted_env(a):
    """A --move plan's REQUEST.env, as the scripted move (--rearrange-to) stands for it: the moved
    vessel (C) is the planner's "beaker" and A its "beaker2", PLACE where C goes, and both supports
    (C's start, under where the survey has C, and the one at --rearrange-to) as declared risers."""
    v = read_survey(a.survey)
    tx, ty, h = a.rearrange_to
    env = {'POUR_FROM': a.receiver2, 'POUR_TO': a.source, 'PLACE': '%.4f,%.4f' % (tx, ty), 'ASSUMED': '0',
           'SCRIPTED': '1'}
    lay, risers = [], ['riser_empty1:%.4f,%.4f,%.4f' % (tx, ty, h)]
    if a.receiver2 in v:
        x, y, z, _ = v[a.receiver2]
        lay.append('beaker:%.4f,%.4f' % (x, y))
        risers.insert(0, 'riser_empty0:%.4f,%.4f,%.4f' % (x, y, z - BENCH_Z))
    if a.source in v:
        lay.append('beaker2:%.4f,%.4f' % v[a.source][:2])
    env['SDL_LAYOUT_XY'] = ';'.join(lay)
    env['SDL_RISERS'] = ';'.join(risers)
    return env


def env_of(a, name, path):
    """The REQUEST.env of plan `name` (the scripted move's stand-in for 'move')."""
    if name == 'move' and a.rearrange_to:
        return scripted_env(a)
    return request_env(path) if path else {}


def rearrange(a, log_path):
    """C's scripted move: rearrange.py from the survey's C onto the support at --rearrange-to."""
    v = read_survey(a.survey)
    x, y, z, _ = v[a.receiver2]
    bottom_z = os.environ.get('SDL_REARRANGE_BOTTOM_Z', '')   # fixed C bottom z (the survey's drifts; author 12-10)
    if bottom_z:
        z = float(bottom_z)
    tx, ty, h = a.rearrange_to
    cmd = [sys.executable, 'rearrange.py', '--vessels', a.survey, '--vessel', a.receiver2,
           '--to', '%.4f,%.4f' % (tx, ty), '--surface-z', '%.4f' % (BENCH_Z + h),
           '--support', '%.4f,%.4f,%.4f' % (x, y, z - BENCH_Z), '--support', '%.4f,%.4f,%.4f' % (tx, ty, h)]
    if a.rearrange_plate is not None:
        cmd += ['--plate', '%g' % a.rearrange_plate]
    if a.rearrange_clearance is not None:
        cmd += ['--clearance', '%g' % a.rearrange_clearance]
    if a.rearrange_speed_scale != 1.0:
        cmd += ['--speed-scale', '%g' % a.rearrange_speed_scale]
    if bottom_z:
        cmd += ['--bottom-z', bottom_z]
    if a.check_only:
        cmd.append('--offline')
    code, out, sec = run(cmd, log_path)
    verdict = [l.strip() for l in out.splitlines() if l.startswith(('OK:', 'REFUSED:', 'rearrange:'))]
    ok = code == 0 and any(l.startswith('OK:') for l in verdict)
    return ok, sec, '%s: (%.3f, %.3f) -> (%.3f, %.3f) on %.0f mm; %s' % (
        a.receiver2, x, y, tx, ty, 1000 * h, verdict[-1] if verdict else 'exit %d' % code), None


def request_env(path):
    """The REQUEST.env of the plan run `path` (a BASE or a task_params file) belongs to, or {}."""
    d = os.path.dirname(os.path.abspath(path))
    for _ in range(3):
        req = os.path.join(d, 'REQUEST.env')
        if os.path.exists(req):
            env = {}
            for line in open(req):
                if '=' in line:
                    k, v = line.rstrip('\n').split('=', 1)
                    env[k] = v
            return env
        d = os.path.dirname(d)
    return {}


def plan_layout(env):
    """{real vessel name: (x, y)} as a plan assumed them: planner beaker = POUR_FROM, beaker2 =
    POUR_TO, beaker3 = OBSTACLE (plan_remote.sh names them so)."""
    lay = dict(item.split(':', 1) for item in env.get('SDL_LAYOUT_XY', '').split(';') if ':' in item)
    out = {}
    for slot, key in (('beaker', 'POUR_FROM'), ('beaker2', 'POUR_TO'), ('beaker3', 'OBSTACLE')):
        if slot in lay and env.get(key):
            out[env[key]] = tuple(float(v) for v in lay[slot].split(','))
    return out


def plan_supports(env):
    """[(name, x, y)] of what a plan stood the vessels on or modelled as empty: SDL_RISER_XY (the
    picked vessel's own riser, D's box or the pan) and every SDL_RISERS entry (riser_emptyN = a
    declared --support with nothing on it)."""
    out = []
    if env.get('SDL_RISER_XY'):
        x, y = (float(v) for v in env['SDL_RISER_XY'].split(',')[:2])
        out.append(('riser', x, y))
    for item in env.get('SDL_RISERS', '').split(';'):
        if ':' in item:
            name, vals = item.split(':', 1)
            x, y = (float(v) for v in vals.split(',')[:2])
            out.append((name, x, y))
    return out


def move_decision(a):
    """The blocking rule on the positions the --move plan was made from (its REQUEST.env).

    In a --move plan the planner's "beaker" is the vessel moved and "beaker2" the one whose pick it
    may block (case A: D; scenario A, B, C: A). Returns (decision, expected) for run_NNN.json.
    """
    sys.path.insert(0, HERE)
    import blocking_rule
    env = env_of(a, 'move', a.move)
    lay = dict(item.split(':', 1) for item in env.get('SDL_LAYOUT_XY', '').split(';') if ':' in item)
    abc = bool(a.receiver2)
    moved = a.receiver2 if abc else a.receiver
    decision = {'rearrange': True, 'object': moved, 'zone': 'stir_spot' if abc else 'scale'}
    if 'beaker' in lay and 'beaker2' in lay:
        e = tuple(float(v) for v in lay['beaker'].split(','))
        d = tuple(float(v) for v in lay['beaker2'].split(','))
        case, _, near = blocking_rule.decide(d, None, e, False)
        decision.update({'blocks': case == 'C', 'rule_case': case, 'D_xy': d, 'E_xy': e,
                         'near_edge': near, 'assumed': env.get('ASSUMED') == '1'})
        if abc:
            # C is moved in every run; it is a REARRANGEMENT only when it is in A's way
            decision['rearrange'] = case == 'C'
            decision.update({'A_xy': d, 'C_xy': e})
    expected = None
    if a.case in ('receiver_blocks_source', 'receiver_off_scale'):
        expected = {'rearrange': True, 'object': moved, 'zone': 'scale',
                    'blocks': a.case == 'receiver_blocks_source'}
    elif a.case in ('c_blocks_a', 'c_clear'):
        expected = {'rearrange': a.case == 'c_blocks_a', 'object': moved, 'zone': 'stir_spot',
                    'blocks': a.case == 'c_blocks_a'}
    return decision, expected


def check_layout(a, plans, move_at):
    """Print where each plan assumed each vessel; the problems that must stop the chain.

    `plans` is {step: path} for every plan this run has had (this call's and the record's)."""
    envs = [(name, path, env_of(a, name, path)) for name, path in plans.items() if path]
    move_env = next((env for name, _, env in envs if name == 'move'), {})
    place = None
    for key in ('PLACE', 'SDL_PLACE_XY'):
        if move_env.get(key):
            place = tuple(float(v) for v in move_env[key].split(','))
            break
    c_start = plan_layout(move_env).get(a.receiver2) if move_env else None
    print('=== where each plan put the vessels (REQUEST.env)', flush=True)
    for name, path, env in envs:
        lay = plan_layout(env)
        cells = ', '.join('%s (%.3f, %.3f)' % (v, *lay[v]) for v in sorted(lay)) or 'no REQUEST.env found'
        print('    %-9s %s%s' % (name, cells, '  [assumed positions]' if env.get('ASSUMED') == '1' else ''),
              flush=True)
    problems = []
    if not a.receiver2:
        return problems
    if move_env.get('POUR_FROM') and move_env['POUR_FROM'] != a.receiver2:
        problems.append('the move plan moves %s, not %s' % (move_env['POUR_FROM'], a.receiver2))
    # A and B stand still through the whole chain (each transfer puts its vessel back)
    lays = [(name, plan_layout(env)) for name, _, env in envs]
    for v in (a.source, a.receiver):
        seen = [(name, lay[v]) for name, lay in lays if v in lay]
        for name, xy in seen[1:]:
            off = math.hypot(xy[0] - seen[0][1][0], xy[1] - seen[0][1][1])
            if off > LAYOUT_TOL_M:
                problems.append('%s: %s planned at (%.3f, %.3f), %.0f mm from where the %s plan had it'
                                % (name, v, xy[0], xy[1], 1000 * off, seen[0][0]))
    # Both 37 mm supports stand in the cell the whole run: C's start spot (empty once C has
    # moved) and the stir spot (empty until it has). A plan that left either out does not know
    # an obstacle in its path (plan_remote.sh --support X,Y, given for both).
    for name, path, env in envs:
        sup = plan_supports(env)
        for what, want in (("C's start", c_start), ('the stir spot', place)):
            if want is None:
                continue
            if not any(math.hypot(x - want[0], y - want[1]) <= LAYOUT_TOL_M for _, x, y in sup):
                problems.append('%s was planned without the support at %s (%.3f, %.3f): plan it with '
                                '--support %.3f,%.3f' % (name, what, want[0], want[1], want[0], want[1]))
    if not move_env:
        # no move in this run (or its plan has no REQUEST.env): C stands still, so every plan
        # must have it at the same spot, and every plan must say where that is
        seen = []
        for name, path, env in envs:
            got = plan_layout(env).get(a.receiver2)
            if got is None:
                problems.append('%s: cannot tell where its plan had %s (REQUEST.env %s)'
                                % (name, a.receiver2, 'has no layout' if env else 'not found'))
            else:
                seen.append((name, got))
        for name, xy in seen[1:]:
            off = math.hypot(xy[0] - seen[0][1][0], xy[1] - seen[0][1][1])
            if off > LAYOUT_TOL_M:
                problems.append('%s was planned with %s at (%.3f, %.3f), %.0f mm from where the %s plan had it, '
                                'and nothing moves it in between' % (name, a.receiver2, xy[0], xy[1], 1000 * off,
                                                                    seen[0][0]))
        if plans.get('move'):
            problems.append('the move plan %s has no REQUEST.env: where C starts and goes is unknown' % plans['move'])
    # where C stands during each transfer, by the order the chain runs in
    if move_env:
        c_during = {'transfer': place if move_at == 'first' else c_start, 'transfer2': place}
        for name, path, env in envs:
            if name not in c_during:
                continue
            lay = plan_layout(env)
            want, got = c_during[name], lay.get(a.receiver2)
            if want is None or got is None:
                problems.append('%s: cannot tell where its plan had %s (REQUEST.env %s)'
                                % (name, a.receiver2, 'has no layout' if env else 'not found'))
                continue
            off = math.hypot(got[0] - want[0], got[1] - want[1])
            if off > LAYOUT_TOL_M:
                problems.append('%s was planned with %s at (%.3f, %.3f), but moved %s the transfer it will stand at '
                                '(%.3f, %.3f), %.0f mm away' % (name, a.receiver2, got[0], got[1],
                                                                 'before' if move_at == 'first' else 'after',
                                                                 want[0], want[1], 1000 * off))
    return problems


def tool(a, args, log_path):
    code, out, sec = run([sys.executable, 'tool_change.py'] + args, log_path)
    bad = [l.strip() for l in out.splitlines() if l.strip().startswith('[FAILED]')]
    return code == 0, sec, bad[-1] if bad else ' '.join(args), None


def stir(a, log_path):
    height = ['--tip-z', '%g' % a.tip_z] if a.tip_z is not None else []
    where = ['--at', a.stir_at] if a.stir_at else ['--vessel', a.stir_vessel]
    code, out, sec = run([sys.executable, 'stir.py'] + where + ['--rod-length', '%g' % a.rod_length,
                          '--depth', '%g' % a.depth] + height, log_path)
    rows = [l.strip() for l in out.splitlines() if l.strip().startswith('[')]
    return code == 0, sec, rows[-1] if rows else '', None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('params', nargs='?', default='', help="the (first) transfer's task_params.yaml")
    ap.add_argument('--params2', default='', help="scenario A, B, C: the B -> C transfer's task_params.yaml "
                    "(check_replay.py --grams all)")
    ap.add_argument('--move', metavar='BASE', help="replay this --move plan (traj_realcell_seedN path without .csv)")
    ap.add_argument('--move-at', choices=['only', 'first', 'between', 'auto'], default=None,
                    help='where --move goes (default: only for case A, auto for A, B, C)')
    ap.add_argument('--move-name', default=None, help='the move step\'s name in the record (default: '
                    'receiver_to_scale for case A; rearrange (first) / to_stir_spot (between) for A, B, C)')
    ap.add_argument('--receiver', required=True, help='E / B: the vessel poured into by weight (e.g. beaker2)')
    ap.add_argument('--source', default='beaker1', help='D / A: the vessel the first transfer lifts')
    ap.add_argument('--receiver2', default=None, help='C: the vessel B is poured out into; makes the run '
                    'scenario A, B, C (transfer2 after the transfer)')
    ap.add_argument('--obstacle', default=None, help='O, for the record (case A)')
    ap.add_argument('--stir-at', metavar='X,Y,Z', default=None,
                    help="stir at this vessel bottom centre (base_link, m) instead of the live pose: from home the "
                         "wrist camera cannot read C's tag at (0.45, 0.05), so give the survey's line for it "
                         "(12-09, run_03)")
    ap.add_argument('--stir-vessel', default=None, help='the vessel stirred (default: --receiver2, else --receiver)')
    ap.add_argument('--grams', type=float, default=None, help='the weighed pour\'s target, for the record')
    ap.add_argument('--rod-length', type=float, default=0.350, help='wrist3 to rod tip [m] (author 12-06: 0.350)')
    ap.add_argument('--depth', type=float, default=0.005, help="rod tip over the bottom [m] (author 12-06: 0.005)")
    ap.add_argument('--tip-z', type=float, default=None,
                    help="the rod tip's fixed height in the stir, base_link z [m]; the vessel's perceived z is not"
                         " used. Case A default 0.0887 (author 12-07: E on the pan; 0.0837 pressed on the pan)."
                         " A, B, C has no default: C stands on the 37 mm support at the stir spot, with no"
                         " scale under it to tell a press. A negative value goes back to the perceived"
                         " bottom + --depth")
    ap.add_argument('--rearrange-speed-scale', type=float, default=1.0,
                    help='rearrange.py --speed-scale for the scripted C move (2 = twice as fast; the author, 2026-12-10)')
    ap.add_argument('--replay-speed', type=float, default=0.45,
                    help='replay_speed_scale of the planned replays (transfers, --move; the scripted --rearrange-to keeps rearrange.py\'s own speeds). 0.45 since '
                         '2026-12-10, 1.5x the 0.3 before, at the author\'s call; the j6 ceiling (0.4 rad/s) '
                         'still stretches a plan that needs it (run_09: x1.8 vs x2.22 at 0.45)')
    ap.add_argument('--begin', choices=['mounted', 'rack'], default='mounted',
                    help='mounted = the AG-95 is on the flange (the workflow); rack = the flange is empty and '
                         'the run first takes the AG-95 from its rack (ag95_from_rack)')
    ap.add_argument('--rack-stop', action='store_true',
                    help="with --begin rack: ag95_from_rack locks the AG-95 and lifts it only the exit's first leg "
                         "(4 mm off the seat, still in the rack: tool_change.py undock ag95 --out-legs 1) and stops; "
                         "a step ag95_home (undock ag95 --resume-out 2 --home: the rest of the exit, then home) "
                         "follows. The author 2026-12-10: stop there to plug in the gripper cable; e.g. "
                         "--stop-after ag95_from_rack, then the next call starts with ag95_home. Likewise the "
                         "AG-95's release: tool_to_rod releases it and stops before lifting (the cable comes out), "
                         "rod_home goes on (--stop-after tool_to_rod, then --start rod_home)")
    ap.add_argument('--end', choices=['change', 'dock'], default='change',
                    help='change = back to the AG-95 (the workflow); dock = both tools in their racks')
    ap.add_argument('--bringup-log', help="the bringup's console log, to read the pours' results from")
    ap.add_argument('--out', help='output directory (default ~/real_cell_runs/chain_<stamp>)')
    ap.add_argument('--run', type=int, default=0, help='run number for run_NNN.json')
    ap.add_argument('--case', default='none', help='intended case for run_NNN.json (case A: none; two beakers: '
                    'receiver_blocks_source = C, receiver_off_scale = C0; A, B, C: c_blocks_a, c_clear)')
    ap.add_argument('--start', choices=ALL_STEPS, default=None,
                    help='carry on from this step (default: the run\'s first step not yet done)')
    ap.add_argument('--stop-after', choices=ALL_STEPS, default=None,
                    help='stop after this step: the run goes on in a later call with the same --out and --run '
                         '(e.g. after perceiving and planning the next transfer)')
    ap.add_argument('--no-relay', action='store_true', help='do not touch held_vessel_relay')
    ap.add_argument('--no-layout-check', action='store_true', help='start even when the plans do not match')
    ap.add_argument('--rearrange-to', metavar='X,Y,H', default=None,
                    type=lambda s: tuple(float(v) for v in s.split(',')),
                    help="C's move by rearrange.py instead of --move: onto the support of height H [m] at (X, Y)")
    ap.add_argument('--survey', default=None, help='the wrist survey (NAME X Y Z BEARING lines) the scripted move '
                    'starts from')
    ap.add_argument('--rearrange-clearance', type=float, default=None, metavar='M',
                    help="rearrange.py's least clearance [m] (its default 0.015). 2026-12-10 run_12, the author: "
                         "C's tag plate stood 4 mm from D's box on the grasp and lift, go anyway")
    ap.add_argument('--rearrange-plate', type=float, default=None,
                    help="C's tag plate bearing after the scripted move [deg] (default: as it stood)")
    ap.add_argument('--check-only', action='store_true',
                    help='run the checks (and rearrange.py --offline), print the chain, move nothing')
    a = ap.parse_args()
    if a.rearrange_to is not None and len(a.rearrange_to) != 3:
        ap.error('--rearrange-to X,Y,H (H: the support height under C there, m)')

    a.params = os.path.abspath(os.path.expanduser(a.params)) if a.params else ''
    a.params2 = os.path.abspath(os.path.expanduser(a.params2)) if a.params2 else ''
    if a.move:
        a.move = os.path.abspath(os.path.expanduser(a.move))
        a.move = a.move[:-4] if a.move.endswith('.csv') else a.move
        for ext in ('.csv', '.meta.json', '_cell.yaml', '.task_params.yaml'):
            if not os.path.exists(a.move + ext):
                sys.exit('no %s%s (plan_remote.sh writes it beside the plan)' % (a.move, ext))
    for p in (a.params, a.params2):
        if p and not os.path.exists(p):
            sys.exit('no %s' % p)
    if a.rearrange_to and a.move:
        ap.error('--rearrange-to moves C by script; --move replays a plan: give one of them')
    if a.survey:
        a.survey = os.path.abspath(os.path.expanduser(a.survey))
        if not os.path.exists(a.survey):
            sys.exit('no %s' % a.survey)
    if a.rearrange_to and not a.survey:
        ap.error('--rearrange-to needs --survey (where the wrist survey has C)')

    out = os.path.expanduser(a.out or '~/real_cell_runs/chain_%s' % time.strftime('%Y%m%d-%H%M%S'))
    path = os.path.join(out, 'run_%03d.json' % a.run)
    old = None
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    old_plans = (old or {}).get('plans') or {}
    # a run under way (anything but case A's lone --move record) keeps its scenario, roles, chain, plans
    underway = bool(old) and old.get('move_at') != 'only' and bool(old.get('chain'))
    if old and old.get('scenario') == 'ABC':
        roles = old.get('roles') or {}
        a.receiver2 = a.receiver2 or roles.get('C')
        for opt, val, want in (('--source', a.source, roles.get('A')), ('--receiver', a.receiver, roles.get('B')),
                               ('--receiver2', a.receiver2, roles.get('C'))):
            if want and val != want:
                ap.error('%s is %s in %s, not %s' % (opt, want, path, val))
        a.stir_vessel = a.stir_vessel or roles.get('stirred')
    elif old and a.receiver2:
        ap.error('%s is a case A run; --receiver2 makes an A, B, C run: use a new --run' % path)
    abc = bool(a.receiver2)
    if a.params2 and not abc:
        ap.error('--params2 needs --receiver2 (C)')
    if a.tip_z is None and not abc:
        a.tip_z = 0.0887
    a.stir_vessel = a.stir_vessel or a.receiver2 or a.receiver
    old_re = (old or {}).get('rearrange')
    if underway and old_re:
        moved = any(s.get('name') == old.get('move_name') and (s.get('exec') or {}).get('ok')
                    for s in old.get('steps', []))
        if a.move:
            ap.error('%s moves C by script (rearrange.py); --move needs a new --run' % path)
        if a.rearrange_to is None:
            a.rearrange_to, a.survey = tuple(old_re['to']), old_re['survey']
            a.rearrange_plate = old_re.get('plate') if a.rearrange_plate is None else a.rearrange_plate
        elif moved and (list(a.rearrange_to) != list(old_re['to']) or (a.survey or '') != old_re['survey']):
            ap.error('%s already moved C by script to %s from %s; a different move needs a new --run'
                     % (path, old_re['to'], old_re['survey']))
    if a.rearrange_to and not abc:
        ap.error('--rearrange-to is for scenario A, B, C (--receiver2 C)')
    if underway:
        for opt, given, had in (('--move', a.move, None if old_re else old_plans.get('move')),
                                ('PARAMS', a.params, old_plans.get('transfer')),
                                ('--params2', a.params2, old_plans.get('transfer2'))):
            done_step = {'--move': old.get('move_name'), 'PARAMS': 'transfer', '--params2': 'transfer2'}[opt]
            ok_before = any(s.get('name') == done_step and (s.get('exec') or {}).get('ok') for s in old.get('steps', []))
            if given and had and given != had and (opt == '--move' or ok_before):
                ap.error('%s already ran with %s %s; a different plan needs a new --run' % (path, opt, had))
        a.move = a.move or (None if old_re else old_plans.get('move'))
        a.params = a.params or old_plans.get('transfer', '')
        a.params2 = a.params2 or old_plans.get('transfer2', '')
    if old and a.case == 'none' and old.get('intended_case'):
        a.case = old['intended_case']

    # the order: kept from the run's record, else from the move plan (and the blocking rule)
    decision = expected = None
    if a.move or a.rearrange_to:
        decision, expected = move_decision(a)
        print('=== blocking rule on the move plan\'s positions: %s' % decision.get('rule_case', 'unknown'), flush=True)
    if underway:
        chain, move_at, move_name = list(old['chain']), old.get('move_at'), old.get('move_name')
        if a.rack_stop and 'tool_to_rod' in chain and 'rod_home' not in chain:
            # the run's record was started before --rack-stop split the rod change at the release
            chain.insert(chain.index('tool_to_rod') + 1, 'rod_home')
        if a.move_at not in (None, 'auto') and a.move_at != move_at:
            ap.error('%s runs the move %s; --move-at %s disagrees' % (path, move_at, a.move_at))
        if (a.move or a.rearrange_to) and move_name not in chain:
            ap.error('%s has no move in its chain (%s); a move needs a new --run' % (path, ' -> '.join(chain)))
    else:
        move_at = a.move_at
        if move_at is None:
            move_at = ('auto' if abc else 'only') if (a.move or a.rearrange_to) else None
        if move_at == 'auto':
            if decision is None or 'rule_case' not in decision:
                sys.exit('--move-at auto needs the move plan\'s layout (--move BASE and its REQUEST.env, or '
                         '--survey with C and A in it); or give --move-at first|between')
            move_at = 'first' if decision['rule_case'] == 'C' else 'between'
            print('=== %s %s A\'s corridor: moved %s the transfer' % (
                a.receiver2 or a.receiver, 'blocks' if move_at == 'first' else 'is clear of',
                'before' if move_at == 'first' else 'after'), flush=True)
        if move_at in ('first', 'between', 'only') and not (a.move or a.rearrange_to):
            ap.error('--move-at %s needs --move BASE or --rearrange-to' % move_at)
        if abc and move_at == 'only':
            ap.error('A, B, C runs the move inside the chain: --move-at first|between|auto')
        move_name = a.move_name or (old or {}).get('move_name') or (
            'receiver_to_scale' if not abc else 'rearrange' if move_at == 'first' else 'to_stir_spot')
        if move_at == 'only':
            chain = [move_name]
        else:
            chain = ['transfer'] + (['transfer2'] if abc else []) + (TAIL_RACK_STOP if a.rack_stop else TAIL)
            if move_at == 'first':
                chain.insert(0, move_name)
            elif move_at == 'between':
                chain.insert(1, move_name)
            if a.begin == 'rack':
                chain.insert(0, 'ag95_from_rack')
                if a.rack_stop:
                    chain.insert(1, 'ag95_home')
        if old:
            # case A's lone --move record (or a pre-chain record) came first; the chain follows it
            prior = old.get('chain') or [s['name'] for s in old.get('steps', [])]
            chain = prior + [n for n in chain if n not in prior]
            if 'rod_home' in chain and 'tool_to_rod' in chain:
                # a record made before --rack-stop split the rod change: rod_home belongs right after it
                chain.remove('rod_home')
                chain.insert(chain.index('tool_to_rod') + 1, 'rod_home')
    done = {s['name'] for s in (old or {}).get('steps', []) if (s.get('exec') or {}).get('ok')}
    start = a.start or next((n for n in chain if n not in done), None)
    if start is None:
        sys.exit('%s has every step of %s done; use a new --run' % (path, ' -> '.join(chain)))
    if start not in chain:
        ap.error('--start %s is not in this run\'s chain: %s' % (start, ' -> '.join(chain)))
    stop = a.stop_after or chain[-1]
    if stop not in chain or chain.index(stop) < chain.index(start):
        ap.error('--stop-after %s is not at or after %s in %s' % (stop, start, ' -> '.join(chain)))
    todo = chain[chain.index(start):chain.index(stop) + 1]
    again = [n for n in todo if n in done]
    if again:
        sys.exit('%s already has %s done; use a new --run, or --start after them' % (path, ', '.join(again)))
    skipped = [n for n in chain[:chain.index(start)] if n not in done]

    # what each step needs, from this call or (plans) the record
    plans = {'move': a.move or (a.survey if a.rearrange_to else None) or old_plans.get('move'),
             'transfer': a.params or old_plans.get('transfer'),
             'transfer2': a.params2 or old_plans.get('transfer2')}
    need = {move_name: ('move', '--move BASE or --rearrange-to'), 'transfer': ('transfer', 'PARAMS'),
            'transfer2': ('transfer2', '--params2')}
    missing = ['%s needs %s' % (n, need[n][1]) for n in todo if n in need and not
               ((a.move or a.rearrange_to) if n == move_name else a.params if n == 'transfer' else a.params2)]
    if missing:
        ap.error('; '.join(missing))
    if 'stir' in todo and abc and a.tip_z is None:
        ap.error('give --tip-z for the stir of %s: no default off the scale pan' % a.stir_vessel)
    if a.tip_z is not None and a.tip_z < 0:
        a.tip_z = None
    if move_at == 'only' and not a.out:
        ap.error('--move needs --out (the transfer appends to the same run_NNN.json)')

    # Refused outright, whatever --no-layout-check says: a plan replayed here must be one
    # plan_remote.sh would replay (perceived, not --assume'd) and must be for these vessels.
    key = {move_name: 'move', 'transfer': 'transfer', 'transfer2': 'transfer2'}
    roles_of = {'move': (a.receiver2 if abc else a.receiver, a.source),
                'transfer': (a.source, a.receiver), 'transfer2': (a.receiver, a.receiver2)}
    refused, noted = [], []
    for n in todo:
        if n not in key or not plans.get(key[n]):
            continue
        env = env_of(a, key[n], plans[key[n]])
        if not env:
            if abc:
                refused.append('%s: no REQUEST.env beside or above %s (positions, roles and supports cannot be '
                               'checked)' % (n, plans[key[n]]))
            continue
        if env.get('ASSUMED') == '1':
            (noted if a.check_only else refused).append(
                '%s: planned on ASSUMED positions (plan_remote.sh --assume), a test of the pipeline '
                'and never a plan for the arm' % n)
        want_from, want_to = roles_of[key[n]]
        got_from, got_to = env.get('POUR_FROM'), env.get('POUR_TO')
        if abc and (got_from is None or got_to is None):
            refused.append('%s: its REQUEST.env names no POUR_FROM/POUR_TO' % n)
        elif (got_from and got_from != want_from) or (got_to and got_to != want_to):
            refused.append('%s: the plan is %s -> %s, this run needs %s -> %s%s' % (
                n, got_from, got_to, want_from, want_to,
                ' (the move plan: moved vessel -> the vessel whose pick it may block)' if key[n] == 'move' else ''))
    for r in noted:
        print('--- check-only, accepted here only: %s' % r, flush=True)
    if refused:
        for r in refused:
            print('!!! refused: %s' % r, flush=True)
        sys.exit('refused before any motion')
    # Every plan this call replays ends at home by its own planned way (plan_home.py); the scripted
    # move checks that it starts at home and ends there by a checked joint move (rearrange.py).
    sys.path.insert(0, HERE)
    import plan_home
    no_home = [r for r in (plan_home.refusal(plans['move'] if n == move_name else plans.get(n))
                           for n in todo if n in (move_name, 'transfer', 'transfer2')
                           and not (n == move_name and a.rearrange_to)) if r]
    if no_home:
        for r in no_home:
            print('!!! refused: %s' % r, flush=True)
        sys.exit('refused before any motion')
    if move_at != 'only':
        print('=== this call: %s   (the run: %s)' % (' -> '.join(todo), ' -> '.join(chain)), flush=True)
        problems = check_layout(a, plans, move_at)
        if move_name in skipped:
            problems.append('--start %s skips %s, which is not done in this run\'s record: the plans assume %s '
                            'has already moved' % (start, move_name, a.receiver2 or a.receiver))
        for p in problems:
            print('!!! %s' % p, flush=True)
        if problems and not a.no_layout_check:
            sys.exit('stopped before any motion: the plans do not match the cell this chain runs in '
                     '(--no-layout-check to start anyway)')
    if a.check_only:
        print('=== check-only: the chain would run %s (move at: %s); nothing moves' % (' -> '.join(todo), move_at),
              flush=True)
        if a.rearrange_to and move_name in todo:
            d = os.path.join(out, 'check_only')
            os.makedirs(d, exist_ok=True)
            ok, sec, detail, _ = rearrange(a, os.path.join(d, '%s.offline.log' % move_name))
            print('=== check-only %s (rearrange.py --offline): %s, %s' % (move_name, 'ok' if ok else 'NOT ok',
                                                                         detail), flush=True)
            if not ok:
                return 1
        return 0

    os.makedirs(out, exist_ok=True)
    if abc:
        roles = {'A': a.source, 'B': a.receiver, 'C': a.receiver2, 'stirred': a.stir_vessel}
    else:
        roles = {'D': a.source, 'E': a.receiver, 'obstacle': a.obstacle}
    record = {'run': a.run, 'intended_case': a.case, 'scenario': 'ABC' if abc else 'A',
              'roles': roles, 'chain': chain, 'move_at': move_at, 'move_name': move_name,
              'plans': {k: v for k, v in plans.items() if v}, 'steps': [], 'calls': [],
              'pour': {'target_g': a.grams, 'pan_g': None}, 'completed': False, 'stopped_at': None, 'note': ''}
    if abc:
        record['pour2'] = {'mode': 'all', 'from': a.receiver, 'to': a.receiver2}
    if decision is not None:
        record['decision'], record['expected'] = decision, expected
    if a.rearrange_to:
        record['rearrange'] = {'to': list(a.rearrange_to), 'survey': a.survey, 'plate': a.rearrange_plate,
                               'by': 'rearrange.py (scripted top grasp, no plan)'}
    if old:
        # this run's earlier calls (or case A's --move step): keep all of it, failures too
        record['steps'] = old.get('steps', [])
        record['calls'] = old.get('calls', [])
        record['note'] = old.get('note', '')
        for k in ('decision', 'expected', 'stopped_at', 'seconds'):
            if old.get(k) is not None and (k in ('stopped_at', 'seconds') or decision is None):
                record[k] = old[k]
        for k in ('pour', 'pour2'):
            if old.get(k):  # what an earlier call measured, under what this call was told
                record[k] = dict(old[k], **{n: v for n, v in record.get(k, {}).items() if v is not None})
        if old.get('intended_case') not in (None, 'none') and a.case == 'none':
            record['intended_case'] = old['intended_case']
    record['calls'].append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'steps': todo, 'plans': {
        k: v for k, v in (('move', a.move or (a.survey if a.rearrange_to else None)), ('transfer', a.params),
                          ('transfer2', a.params2)) if v},
        'tip_z': a.tip_z, 'stir_at': a.stir_at, 'begin': a.begin, 'end': a.end})
    note = 'run_chain.py %s' % ' -> '.join(todo)
    record['note'] = (record['note'] + '; ' if record['note'] else '') + note

    a.pan = Pan(enabled=any(n in ('transfer', 'transfer2') for n in todo))
    do = {
        move_name: lambda p: rearrange(a, p) if a.rearrange_to else move(a, p),
        'transfer': lambda p: transfer(a, p, a.params, a.source, record['pour']),
        'transfer2': lambda p: transfer(a, p, a.params2, a.receiver, record['pour2']),
        'ag95_from_rack': lambda p: tool(a, ['undock', 'ag95'] + (['--out-legs', '1'] if a.rack_stop else ['--home']), p),
        'ag95_home': lambda p: tool(a, ['undock', 'ag95', '--resume-out', '2', '--home'], p),
        'tool_to_rod': lambda p: tool(a, ['change', 'ag95', 'stir_rod'] + (['--out-legs', '0'] if a.rack_stop
                                                                          else ['--home']), p),
        'rod_home': lambda p: tool(a, ['change', 'ag95', 'stir_rod', '--resume-out', '1', '--home'], p),
        'stir': lambda p: stir(a, p),
        'tool_to_ag95': lambda p: tool(a, ['change', 'stir_rod', 'ag95', '--home'] if a.end == 'change'
                                        else ['dock', 'stir_rod', '--home'], p),
    }
    t_all = time.time()
    failed = None
    try:
        for name in todo:
            print('\n=== %s %s' % (time.strftime('%H:%M:%S'), name), flush=True)
            log_path, n = os.path.join(out, '%s.log' % name), 1
            while os.path.exists(log_path):  # an earlier attempt's log stays
                n += 1
                log_path = os.path.join(out, '%s.%d.log' % (name, n))
            t_step = time.time()
            try:
                ok, sec, detail, grams = do[name](log_path)
            except BaseException as e:  # Ctrl-C, a crash: the step did not finish, and the record says so
                record['steps'].append({'name': name, 'plan': None, 'started': time.strftime(
                    '%Y-%m-%d %H:%M:%S', time.localtime(t_step)), 'exec': {
                    'ok': False, 'seconds': round(time.time() - t_step, 1),
                    'detail': 'interrupted: %s %s' % (type(e).__name__, e)}})
                record['stopped_at'] = record.get('stopped_at') or '%s.exec' % name
                record['seconds'] = round(record.get('seconds', 0.0) + time.time() - t_all, 1)
                with open(path, 'w') as f:
                    json.dump(record, f, indent=1)
                print('\n=== %s interrupted (%s); recorded as failed in %s' % (name, type(e).__name__, path),
                      flush=True)
                raise
            record['steps'].append({'name': name, 'plan': None, 'started': time.strftime('%Y-%m-%d %H:%M:%S',
                                    time.localtime(time.time() - sec)),
                                    'exec': {'ok': ok, 'seconds': round(sec, 1), 'detail': detail}})
            if grams is not None and name == 'transfer':
                record['pour']['pan_g'] = grams
            print('=== %s %s: %s, %.1f s, %s' % (time.strftime('%H:%M:%S'), name, 'ok' if ok else 'FAILED', sec,
                                               detail), flush=True)
            if not ok:
                failed = name
                record['stopped_at'] = record.get('stopped_at') or '%s.exec' % name
            with open(path, 'w') as f:
                json.dump(record, f, indent=1)
            if not ok:
                break
    finally:
        a.pan.close()
    p1, p2 = record['pour'], record.get('pour2')
    if p2 and p2.get('scale_before_g') is not None and p2.get('scale_after_g') is not None:
        p2['left_b_g'] = round(p2['scale_before_g'] - p2['scale_after_g'], 2)
        if p1.get('scale_before_g') is not None:
            # the pan read B empty before the first transfer; what it reads now over that is what B kept
            p2['kept_in_b_g'] = round(p2['scale_after_g'] - p1['scale_before_g'], 2)
    ok_names = {s['name'] for s in record['steps'] if (s.get('exec') or {}).get('ok')}
    # completed = every step of the run's chain done, and none of them ever failed on the way
    record['completed'] = (record.get('stopped_at') is None and all(n in ok_names for n in record['chain'])
                           and move_at != 'only')  # case A's lone move: the rest of the run is still to come
    if failed is None and not record['completed'] and record.get('stopped_at') and \
            all(n in ok_names for n in record['chain']):
        print('=== every step now done, but the run had a failure (%s) and stays not completed' % record['stopped_at'])
    record['seconds'] = round(record.get('seconds', 0.0) + time.time() - t_all, 1)
    with open(path, 'w') as f:
        json.dump(record, f, indent=1)
    left = [n for n in record['chain'] if n not in ok_names]
    print('\n=== %s in %.1f s; %s%s' % ('stopped at %s' % failed if failed else 'done: ' + ' -> '.join(todo),
                                       time.time() - t_all, path,
                                       '; still to run: %s' % ' -> '.join(left) if left and not failed else ''))
    return 0 if failed is None else 1


if __name__ == '__main__':
    sys.exit(main())
