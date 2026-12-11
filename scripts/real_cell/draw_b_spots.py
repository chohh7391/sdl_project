#!/usr/bin/env python3
"""Draw where B's support stands in each run of round two's final scenario (author, 2026-12-08).

Two beakers: A (beaker1) on D's box, B (beaker2) on one 80 x 80 x 37 support at a spot of
hardware/riser/spot_sheet_a4.pdf. Every run moves B onto the pan, pours A into it and stirs
B; the blocking rule only logs why B was moved (C: it blocked A; C0: it did not).

    draw_b_spots.py SPOTS.txt [--runs 30] [--seed 20261208] [--skip ID ...] [--out runs.csv]

SPOTS.txt has one spot per line: ID X Y PLATE_DEG BAND (make_spot_sheet.py's table). Every
spot not skipped appears once, in random order; the remaining runs draw spots uniformly
at random (with replacement). The seed makes the list reproducible: write it down with the
results. Nothing moves.
"""
import argparse
import csv
import random
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('spots')
    ap.add_argument('--runs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--skip', nargs='*', default=[], help='spot IDs the simulation found unusable')
    ap.add_argument('--out', default='-')
    a = ap.parse_args()
    spots = []
    for line in open(a.spots):
        f = line.split()
        if len(f) >= 5 and f[0] not in a.skip:
            spots.append((f[0], float(f[1]), float(f[2]), float(f[3]), f[4]))
    if not spots:
        sys.exit('no spots left')
    rng = random.Random(a.seed)
    order = spots[:]
    rng.shuffle(order)
    order = order[:a.runs] + [rng.choice(spots) for _ in range(a.runs - len(order))]
    rng.shuffle(order)
    out = sys.stdout if a.out == '-' else open(a.out, 'w', newline='')
    w = csv.writer(out)
    w.writerow(['run', 'spot', 'x', 'y', 'plate_deg', 'band', 'seed_of_list'])
    for i, (sid, x, y, plate, band) in enumerate(order, 1):
        w.writerow([i, sid, '%.3f' % x, '%.3f' % y, '%+.0f' % plate, band, a.seed])
    n_c = sum(1 for s in order if s[4] == 'C')
    print('%d runs: %d with B blocking A (C), %d not (C0); %d spots' % (len(order), n_c, len(order) - n_c,
                                                                         len(spots)), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
