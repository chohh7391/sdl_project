#!/usr/bin/env python3
"""A4 sheet, printed at 100 %, that marks where B's support may stand (round two, 2026-12-08).

The final round-two scenario (author, 2026-12-08) has two beakers: A (beaker1) on D's box
and B (beaker2) on one 80 x 80 x 37 support (make_riser.py) at a random spot. Every run moves
B onto the scale pan and then pours A into it; the blocking rule (scripts/real_cell/
blocking_rule.py) only logs whether B stood in A's +x corridor (case C) or not (case C0).

The spots are the crossings of grid lines:
  x = 0.47, 0.515, 0.56            (base_link, m)
  y = -0.26, -0.23, -0.20          band C:  B blocks A, tag plate at +30 deg
  y = -0.15, -0.10, -0.05          band C0: B blocks nothing, tag plate at -30 deg
The 2 cm either side of the corridor edge (y = -0.173 for A at y -0.303) is left empty so
that perception error cannot flip the decision (blocking_rule.MARGIN_M).

The support's four side grooves (make_riser.py) sit on the two lines that cross at its spot.
The sheet is laid on the bench with two fiducials, F1 and F2, under the jaw tips that
scripts/real_cell/point_at.py brings over them (that MOVES THE ARM: author's go first).

Sheet frame, seen from above with the robot base below the page: robot +x points up the
page, robot +y to the left.
The sheet covers x 0.42..0.63 and y -0.29..+0.007: clear of D's box (x <= 0.414), the stir
rack (y <= -0.294) and the side_2 stand.

    python3 make_spot_sheet.py [--skip ID ...] [--out spot_sheet_a4.pdf]

--skip greys out spots the simulation found unusable (they stay on the sheet, crossed).
"""
import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402

W_MM, H_MM = 297.0, 210.0                # A4 landscape
Y_LEFT, X_BOTTOM = 0.007, 0.42           # robot y at the left edge, robot x at the bottom edge
XS = (0.47, 0.515, 0.56)
BANDS = (('C', (-0.26, -0.23, -0.20), 30.0), ('C0', (-0.15, -0.10, -0.05), -30.0))
A_Y, CORRIDOR = -0.3034, 0.13            # A (beaker1) at case A run 4's spot; blocking_rule half width
FIDUCIALS = (('F1', 0.44, -0.27), ('F2', 0.61, -0.01))
SIDE = 0.080


def sheet(x, y):
    """Robot (x, y) [m] -> sheet (u, v) [mm] from the bottom-left corner."""
    return (Y_LEFT - y) * 1e3, (x - X_BOTTOM) * 1e3


def spot_ids():
    out = []
    for band, ys, plate in BANDS:
        n = 0
        for y in ys:
            for x in XS:
                n += 1
                out.append(('%s%d' % ('B' if band == 'C' else 'N', n), band, x, y, plate))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skip', nargs='*', default=[])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  'spot_sheet_a4.pdf'))
    a = ap.parse_args()

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.set_aspect('equal')
    ax.axis('off')
    grey, ink = '0.55', 'black'

    # the corridor edge and the 2 cm band either side of it
    edge = A_Y + CORRIDOR
    u0, _ = sheet(0, edge + 0.02)
    u1, _ = sheet(0, edge - 0.02)
    ax.add_patch(Rectangle((u0, 0), u1 - u0, H_MM, color='0.92', lw=0))
    ue, _ = sheet(0, edge)
    ax.plot([ue, ue], [8, H_MM - 8], color=grey, lw=0.8, ls=(0, (4, 3)))
    ax.text(ue - 1.5, H_MM / 2 + 18, "A's corridor edge y %.3f (no spot within 2 cm)" % edge,
            ha='right', va='center', fontsize=6.5, color=grey, rotation=90)

    # grid lines
    for x in XS:
        _, v = sheet(x, 0)
        ax.plot([6, W_MM - 6], [v, v], color=ink, lw=0.35)
        ax.text(W_MM - 5, v + 1, 'x %.3f' % x, ha='right', va='bottom', fontsize=6)
    for band, ys, plate in BANDS:
        for y in ys:
            u, _ = sheet(0, y)
            ax.plot([u, u], [6, H_MM - 14], color=ink, lw=0.35)
            ax.text(u + 1, 7, 'y %.2f' % y, ha='left', va='bottom', fontsize=6, rotation=90)

    # spots: a cross, the id, and the support's outline in faint grey
    skip = set(a.skip)
    for sid, band, x, y, plate in spot_ids():
        u, v = sheet(x, y)
        col = '0.75' if sid in skip else ink
        ax.add_patch(Rectangle((u - SIDE * 500, v - SIDE * 500), SIDE * 1e3, SIDE * 1e3,
                               fill=False, ec='0.85', lw=0.3))
        ax.plot([u - 4, u + 4], [v, v], color=col, lw=1.0)
        ax.plot([u, u], [v - 4, v + 4], color=col, lw=1.0)
        ax.text(u + 2, v + 2, sid, fontsize=8, color=col, weight='bold', ha='left', va='bottom')
        if sid in skip:
            ax.plot([u - 6, u + 6], [v - 6, v + 6], color='0.6', lw=0.8)
            ax.plot([u - 6, u + 6], [v + 6, v - 6], color='0.6', lw=0.8)

    # each band's plate bearing, as an arrow from a spot of the band
    for band, ys, plate in BANDS:
        x, y = XS[1], ys[1]
        u, v = sheet(x, y)
        du, dv = -math.sin(math.radians(plate)), math.cos(math.radians(plate))   # robot (cos, sin) -> sheet
        ax.add_patch(FancyArrow(u + du * 8, v + dv * 8, du * 22, dv * 22, width=0.6, head_width=3,
                                head_length=4, color='tab:blue', length_includes_head=True))
        ax.text(u + du * 33, v + dv * 33, 'plate %+.0f deg' % plate, color='tab:blue', fontsize=6.5,
                ha='center', va='center')

    # fiducials
    for name, x, y in FIDUCIALS:
        u, v = sheet(x, y)
        ax.plot([u - 7, u + 7], [v, v], color='tab:red', lw=0.8)
        ax.plot([u, u], [v - 7, v + 7], color='tab:red', lw=0.8)
        ax.add_patch(plt.Circle((u, v), 3, fill=False, ec='tab:red', lw=0.6))
        right = u > W_MM / 2
        ax.text(u + (-4 if right else 4), v - 4, '%s (%.2f, %.2f)' % (name, x, y), color='tab:red',
                fontsize=6.5, ha='right' if right else 'left', va='top')

    # robot axes and a 100 mm scale check
    ax.add_patch(FancyArrow(14, 20, 0, 18, width=0.5, head_width=3, head_length=4, color=ink))
    ax.text(14, 44, '+x', ha='center', fontsize=7)
    ax.add_patch(FancyArrow(30, 20, -14, 0, width=0.5, head_width=3, head_length=4, color=ink))
    ax.text(8, 20, '+y', ha='right', va='center', fontsize=7)
    ax.plot([40, 140], [196, 196], color=ink, lw=1.2)
    for t in (40, 140):
        ax.plot([t, t], [193, 199], color=ink, lw=1.2)
    ax.text(90, 199.5, '100 mm: check the print scale', ha='center', fontsize=6.5)
    ax.text(W_MM - 8, 200, "round two: B's support spots (B1-B9 block A, plate +30; N1-N9 do not, plate -30)",
            ha='right', fontsize=7)
    ax.text(W_MM - 8, 194, 'robot base is below this page; print at 100 %, A4 landscape',
            ha='right', fontsize=6.5, color=grey)
    fig.savefig(a.out)
    fig.savefig(os.path.splitext(a.out)[0] + '.png', dpi=110)
    print('wrote %s (+ .png)' % a.out)
    for sid, band, x, y, plate in spot_ids():
        print('%-3s %-2s (%.3f, %.3f) plate %+.0f%s' % (sid, band, x, y, plate, '  SKIPPED' if sid in skip else ''))


if __name__ == '__main__':
    main()
