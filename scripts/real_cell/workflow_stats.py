#!/usr/bin/env python3
"""Tables from round two's physical workflow runs: what happened at each stage, with Wilson 95 % CIs.

    workflow_stats.py RUNS_DIR [--out report.md] [--csv rows.csv]

RUNS_DIR holds one run_NNN.json per run (the workflow driver writes them; the
schema is below). Nothing is pooled across intended cases: every table is given
per case and then overall, and the overall line is labelled as such. Failures are
not dropped: a run that stopped counts against every later stage as "not
reached", and the report says where each run stopped and why.

run_NNN.json:
    run              int, the pre-registered layout index
    intended_case    none | obstacle_blocks | source_blocks_receiver | receiver_blocks_source
    roles            {"D": name, "E": name, "obstacle": name}
    decision         {"rearrange": bool, "object": name|null, "zone": str|null}
                     -- what the framework decided from perception
    expected         {"rearrange": bool, "object": name|null, "zone": str|null}
                     -- what the layout was built to need
    steps            [{"name": str, "plan": {"ok": bool, "seconds": float, "detail": str} | null,
                       "exec": {"ok": bool, "seconds": float, "detail": str} | null, ...extra}]
                     step names: perceive, decide, rearrange, receiver_to_scale, transfer,
                     tool_to_rod, stir, tool_to_ag95. A step not run is absent.
    pour             {"target_g": float, "pan_g": float|null}   (the transfer's result)
    completed        bool, every step of the workflow done
    stopped_at       str|null, "<step>.<plan|exec>" of the first failure
    note             str, the operator's remark (e.g. what the video shows)
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import OrderedDict

STEPS = ['perceive', 'decide', 'rearrange', 'receiver_to_scale', 'transfer', 'tool_to_rod', 'stir', 'tool_to_ag95']
CASES = ['none', 'obstacle_blocks', 'source_blocks_receiver', 'receiver_blocks_source']


def wilson(k, n, z=1.959964):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def rate(k, n):
    if n == 0:
        return '—'
    lo, hi = wilson(k, n)
    return '%d/%d = %.1f %% [%.1f, %.1f]' % (k, n, 100 * k / n, lo, hi)


def load(directory):
    runs = []
    for path in sorted(glob.glob(os.path.join(directory, 'run_*.json'))):
        with open(path) as f:
            run = json.load(f)
        run['_file'] = os.path.basename(path)
        runs.append(run)
    return runs


def step(run, name):
    for s in run.get('steps', []):
        if s.get('name') == name:
            return s
    return None


def stage_table(runs):
    """Per step: runs that reached it, planned it, executed it. Steps a run did not need are not counted."""
    lines = ['| step | needed | plan ok | exec ok | not reached |', '|---|---|---|---|---|']
    for name in STEPS:
        needed = planned = executed = unreached = 0
        for run in runs:
            s = step(run, name)
            if s is None:
                # A rearrangement the run never needed is not "not reached".
                if name == 'rearrange' and not (run.get('decision') or {}).get('rearrange'):
                    continue
                stopped = (run.get('stopped_at') or '').split('.')[0]
                if stopped in STEPS and STEPS.index(stopped) < STEPS.index(name):
                    needed += 1
                    unreached += 1
                continue
            needed += 1
            if s.get('plan') is None or s['plan'].get('ok'):
                planned += 1
                if s.get('exec') and s['exec'].get('ok'):
                    executed += 1
        if needed:
            cells = (name, needed, rate(planned, needed), rate(executed, needed), unreached)
            lines.append('| %s | %d | %s | %s | %d |' % cells)
    return lines


def decision_table(runs):
    lines = ['| intended case | runs | rearrangement decided as built | object right | zone right |',
             '|---|---|---|---|---|']
    for case in CASES + ['all']:
        group = [r for r in runs if case == 'all' or r.get('intended_case') == case]
        if not group:
            continue
        flag = obj = zone = 0
        for r in group:
            d, e = r.get('decision') or {}, r.get('expected') or {}
            flag += d.get('rearrange') == e.get('rearrange')
            obj += d.get('object') == e.get('object')
            zone += d.get('zone') == e.get('zone')
        label = 'overall (pooled across cases)' if case == 'all' else case
        lines.append('| %s | %d | %s | %s | %s |' % (label, len(group), rate(flag, len(group)), rate(obj, len(group)),
                                                     rate(zone, len(group))))
    return lines


def outcome_table(runs):
    lines = ['| intended case | runs | workflow completed | transfer done | stir done |', '|---|---|---|---|---|']
    for case in CASES + ['all']:
        group = [r for r in runs if case == 'all' or r.get('intended_case') == case]
        if not group:
            continue

        def done(name):
            return sum(1 for r in group if ((step(r, name) or {}).get('exec') or {}).get('ok'))
        label = 'overall (pooled across cases)' if case == 'all' else case
        completed = sum(bool(r.get('completed')) for r in group)
        n = len(group)
        cells = (label, n, rate(completed, n), rate(done('transfer'), n), rate(done('stir'), n))
        lines.append('| %s | %d | %s | %s | %s |' % cells)
    return lines


def pour_table(runs):
    errors = []
    for r in runs:
        p = r.get('pour') or {}
        if p.get('pan_g') is not None and p.get('target_g') is not None:
            errors.append((r['run'], p['target_g'], p['pan_g'] - p['target_g']))
    if not errors:
        return ['No pour results.']
    absolute = [abs(e) for _, _, e in errors]
    within = sum(a <= 1.0 for a in absolute)
    return ['Pours with a pan reading: %d. Mean absolute error %.2f g, max %.2f g; within +-1.0 g: %s.'
            % (len(errors), sum(absolute) / len(absolute), max(absolute), rate(within, len(errors)))]


def failures(runs):
    lines = ['| run | intended case | stopped at | detail | note |', '|---|---|---|---|---|']
    for r in runs:
        if r.get('completed'):
            continue
        where = r.get('stopped_at') or '?'
        s = step(r, where.split('.')[0]) or {}
        part = s.get(where.split('.')[-1]) if '.' in where else None
        lines.append('| %s | %s | %s | %s | %s |' % (r.get('run'), r.get('intended_case'), where,
                                                     (part or {}).get('detail', ''), r.get('note', '')))
    return lines if len(lines) > 2 else ['Every run completed.']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs')
    ap.add_argument('--out')
    ap.add_argument('--csv')
    a = ap.parse_args()
    runs = load(a.runs)
    if not runs:
        sys.exit('no run_*.json in %s' % a.runs)
    by_case = OrderedDict((c, sum(r.get('intended_case') == c for r in runs)) for c in CASES)
    report = ['# Physical workflow runs: %d' % len(runs), '',
              'Intended cases: ' + ', '.join('%s %d' % kv for kv in by_case.items()), '',
              '## Rearrangement decisions (framework vs. how the layout was built)', ''] + decision_table(runs) + [
              '', '## Each step (runs that needed it)', ''] + stage_table(runs) + [
              '', '## Outcomes per intended case', ''] + outcome_table(runs) + [
              '', '## Pouring within the workflow', ''] + pour_table(runs) + [
              '', '## Runs that did not complete', ''] + failures(runs)
    text = '\n'.join(report) + '\n'
    if a.out:
        with open(a.out, 'w') as f:
            f.write(text)
    print(text)
    if a.csv:
        import csv
        with open(a.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['run', 'intended_case', 'completed', 'stopped_at'] + ['%s_%s' % (s, k) for s in STEPS
                                                                              for k in ('plan', 'exec')])
            for r in runs:
                row = [r.get('run'), r.get('intended_case'), int(bool(r.get('completed'))), r.get('stopped_at') or '']
                for s in STEPS:
                    st = step(r, s) or {}
                    for k in ('plan', 'exec'):
                        v = st.get(k)
                        row.append('' if v is None else int(bool(v.get('ok'))))
                w.writerow(row)
    return 0


if __name__ == '__main__':
    sys.exit(main())
