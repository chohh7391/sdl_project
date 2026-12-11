#!/usr/bin/env python3
"""Tables from round two's physical workflow runs: what happened at each stage, with Wilson 95 % CIs.

    workflow_stats.py RUNS_DIR [--out report.md] [--csv rows.csv]

RUNS_DIR holds one run_NNN.json per run, directly or one folder down (the workflow driver writes them; the
schema is below). Nothing is pooled across intended cases: every table is given
per case and then overall, and the overall line is labelled as such. Failures are
not dropped: a run that stopped counts against every later stage as "not
reached", and the report says where each run stopped and why.

run_NNN.json:
    run              int, the pre-registered layout index
    intended_case    none | obstacle_blocks | source_blocks_receiver | receiver_blocks_source
                     | receiver_off_scale  (two beakers, 2026-12-08: E blocks nothing but stands
                     off the scale, so it is moved there all the same; blocking_rule.py C0)
                     | c_blocks_a | c_clear  (scenario A, B, C, 2026-12-08: C stands in A's +x
                     corridor and is moved to the stir spot first / C blocks nothing and is moved
                     there between the two transfers)
    scenario         "A" (one transfer) | "ABC" (A->B by weight, B->C all of it, stir C)
    roles            {"D": name, "E": name, "obstacle": name}  or, for ABC, {"A", "B", "C", "stirred"}
    chain            [step names] the run was to execute, in order (run_chain.py); a step outside
                     it was not needed by that run
    decision         {"rearrange": bool, "object": name|null, "zone": str|null}
                     -- what the framework decided from perception
    expected         {"rearrange": bool, "object": name|null, "zone": str|null}
                     -- what the layout was built to need
    steps            [{"name": str, "plan": {"ok": bool, "seconds": float, "detail": str} | null,
                       "exec": {"ok": bool, "seconds": float, "detail": str} | null, ...extra}]
                     step names: perceive, decide, rearrange, receiver_to_scale, transfer,
                     to_stir_spot, transfer2, tool_to_rod, stir, tool_to_ag95. A step not run is
                     absent; a step tried again after --start appears again, the failure first.
    pour             {"target_g": float, "pan_g": float|null, "scale_before_g", "scale_after_g"}
                     (the weighed transfer: pan_g is the controller's own count)
    pour2            ABC only: {"mode": "all", "seconds", "peak_tilt_deg", "scale_before_g",
                     "scale_after_g", "left_b_g" (what left B), "kept_in_b_g" (what B kept,
                     over the pan's reading with B empty before the first transfer)}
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

STEPS = ['perceive', 'decide', 'rearrange', 'receiver_to_scale', 'transfer', 'to_stir_spot', 'transfer2',
         'tool_to_rod', 'stir', 'tool_to_ag95']
CASES = ['none', 'obstacle_blocks', 'source_blocks_receiver', 'receiver_blocks_source', 'receiver_off_scale',
         'c_blocks_a', 'c_clear']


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
    # RUNS_DIR/run_NNN.json, or one folder per run (RUNS_DIR/run_NNN/run_NNN.json, as run_chain.py --out does)
    paths = glob.glob(os.path.join(directory, 'run_*.json')) + glob.glob(os.path.join(directory, '*', 'run_*.json'))
    for path in sorted(paths, key=os.path.basename):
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
            chain = run.get('chain')
            if chain is not None and name not in chain and s is None:
                continue  # this run's chain never had it (run_chain.py records the chain)
            if s is None:
                # A rearrangement the run never needed is not "not reached".
                if name == 'rearrange' and not (run.get('decision') or {}).get('rearrange'):
                    continue
                stopped = (run.get('stopped_at') or '').split('.')[0]
                order = chain if chain is not None and stopped in chain else STEPS
                if stopped in order and name in order and order.index(stopped) < order.index(name):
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
    """Decisions vs. the layout's intent, over the runs that recorded both (the rest are counted
    as "not recorded", never as right). Two-beaker runs (2026-12-08) also record whether E
    blocked D (decision.blocks vs. expected.blocks: blocking_rule.py C vs C0)."""
    lines = ['| intended case | runs | not recorded | rearrangement decided as built | object right | zone right'
             ' | blocking right |', '|---|---|---|---|---|---|---|']
    for case in CASES + ['all']:
        group = [r for r in runs if case == 'all' or r.get('intended_case') == case]
        if not group:
            continue
        rec = [r for r in group if r.get('decision') and r.get('expected')]
        flag = obj = zone = blk = nblk = 0
        for r in rec:
            d, e = r['decision'], r['expected']
            flag += d.get('rearrange') == e.get('rearrange')
            obj += d.get('object') == e.get('object')
            zone += d.get('zone') == e.get('zone')
            if 'blocks' in e:
                nblk += 1
                blk += d.get('blocks') == e.get('blocks')
        n = len(rec)
        label = 'overall (pooled across cases)' if case == 'all' else case
        lines.append('| %s | %d | %d | %s | %s | %s | %s |' % (label, len(group), len(group) - n, rate(flag, n),
                                                              rate(obj, n), rate(zone, n), rate(blk, nblk)))
    return lines


def outcome_table(runs):
    lines = ['| intended case | runs | workflow completed | transfer done | transfer2 done | stir done |',
             '|---|---|---|---|---|---|']
    for case in CASES + ['all']:
        group = [r for r in runs if case == 'all' or r.get('intended_case') == case]
        if not group:
            continue

        def done(name):
            return sum(1 for r in group if ((step(r, name) or {}).get('exec') or {}).get('ok'))
        label = 'overall (pooled across cases)' if case == 'all' else case
        completed = sum(bool(r.get('completed')) for r in group)
        n = len(group)
        two = [r for r in group if 'transfer2' in (r.get('chain') or [])]
        t2 = rate(sum(1 for r in two if ((step(r, 'transfer2') or {}).get('exec') or {}).get('ok')), len(two)) \
            if two else '—'
        cells = (label, n, rate(completed, n), rate(done('transfer'), n), t2, rate(done('stir'), n))
        lines.append('| %s | %d | %s | %s | %s | %s |' % cells)
    return lines


def pour_table(runs):
    """The weighed pours, one row per target (never pooled across targets), then the pour-alls."""
    by_target = OrderedDict()
    for r in sorted(runs, key=lambda r: (r.get('pour') or {}).get('target_g') or 0):
        p = r.get('pour') or {}
        if p.get('target_g') is None:
            continue
        by_target.setdefault(p['target_g'], []).append(r)
    lines = []
    if by_target:
        lines += ['| target g | runs | poured (pan) | mean g | mean abs error g | max abs error g | within +-1.0 g |',
                  '|---|---|---|---|---|---|---|']
        for target, group in by_target.items():
            got = [r['pour']['pan_g'] for r in group if r['pour'].get('pan_g') is not None]
            err = [abs(g - target) for g in got]
            if got:
                cells = (target, len(group), len(got), sum(got) / len(got), sum(err) / len(err), max(err),
                         rate(sum(e <= 1.0 for e in err), len(got)))
                lines.append('| %g | %d | %d | %.2f | %.2f | %.2f | %s |' % cells)
            else:
                lines.append('| %g | %d | 0 | — | — | — | — |' % (target, len(group)))
        lines.append('')
        lines.append('Runs whose weighed pour has no pan reading (not reached, or no --bringup-log) are counted in'
                     ' "runs" but not in the errors.')
    two = [r for r in runs if r.get('pour2')]
    if two:
        lines += ['', '| target g (A->B) | runs | B->C done | B kept g (mean, max) | left B g (mean) | seconds (mean) |',
                  '|---|---|---|---|---|---|']
        groups = OrderedDict()
        for r in sorted(two, key=lambda r: (r.get('pour') or {}).get('target_g') or 0):
            groups.setdefault((r.get('pour') or {}).get('target_g'), []).append(r)
        for target, group in groups.items():
            ok = [r for r in group if ((step(r, 'transfer2') or {}).get('exec') or {}).get('ok')]
            kept = [r['pour2']['kept_in_b_g'] for r in ok if r['pour2'].get('kept_in_b_g') is not None]
            left = [r['pour2']['left_b_g'] for r in ok if r['pour2'].get('left_b_g') is not None]
            secs = [r['pour2']['seconds'] for r in ok if r['pour2'].get('seconds') is not None]
            mean = lambda v, f='%.2f': (f % (sum(v) / len(v))) if v else '—'
            lines.append('| %s | %d | %s | %s | %s | %s |' % (
                '—' if target is None else '%g' % target, len(group), rate(len(ok), len(group)),
                ('%s, %.2f' % (mean(kept), max(kept))) if kept else '—', mean(left), mean(secs, '%.1f')))
    return lines or ['No pour results.']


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
            extra = ['target_g', 'pan_g', 'kept_in_b_g', 'left_b_g', 'pour2_seconds']
            w.writerow(['run', 'intended_case', 'completed', 'stopped_at'] + extra + ['%s_%s' % (s, k) for s in STEPS
                                                                                      for k in ('plan', 'exec')])
            for r in runs:
                p1, p2 = r.get('pour') or {}, r.get('pour2') or {}
                row = [r.get('run'), r.get('intended_case'), int(bool(r.get('completed'))), r.get('stopped_at') or '']
                row += ['' if v is None else v for v in (p1.get('target_g'), p1.get('pan_g'), p2.get('kept_in_b_g'),
                                                          p2.get('left_b_g'), p2.get('seconds'))]
                for s in STEPS:
                    st = step(r, s) or {}
                    for k in ('plan', 'exec'):
                        v = st.get(k)
                        row.append('' if v is None else int(bool(v.get('ok'))))
                w.writerow(row)
    return 0


if __name__ == '__main__':
    sys.exit(main())
