#!/usr/bin/env python3
r"""Printed beaker stand-in: a plain cylinder cup the size of the cell's glass beakers.

The cell is one glass beaker short for the three-beaker workflow (beakers A, B, C = beaker1/2/3 on
tags 0/1/2, ros2_cell_ws/src/sdl_cell_tasks/config/perception/three_beakers.yaml). This cup stands
in for the missing one until a glass beaker arrives. It stands on a tag mount's round pad
(hardware/tag_mount, R20, 2 mm) like the glass ones, and it may hold liquid (the run's D or E).

The glass beakers (author, calipers, 2026-12-04): 70 mm tall, body 54 mm across; at the mouth a
banded rim 60 mm across, and the spout 4 mm past the rim. The author chose a plain cylinder of the
body's size, with no rim and no spout ("그냥 높이 7cm, 지름 5.4cm로만 해", "원통형으로").

Half section through the axis, mm, z up from the bed (the cup's bottom):

     r=0        RI   R
      |          |   |
      |          +---+  z = HEIGHT     flat top, WALL thick
      |          |   |
      |          |   |                 bore RI = R - WALL, straight
      +--.       |   |
      |   `.     |   |  z = FLOOR + INNER_CHAMFER
      +------`---+   |  z = FLOOR      floor; 45 deg where it meets the wall (leak-prone corner)
      |              |
      +-----------.  |  z = FOOT       0.5 mm 45 deg at the outer bottom edge: the first layer's
      +-------------`+  z = 0          squish (elephant foot) then stays inside the 54 mm

The STL is the print orientation: bottom on the bed, nothing overhangs, no supports.

    python3 make_beaker_standin.py [--od 54 --height 70 --wall 3 --floor 3] [--preview] [--out DIR]
"""
import argparse
import math
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))

OD = 54.0              # glass beaker body, across (author, calipers, 2026-12-04)
HEIGHT = 70.0          # glass beaker, bottom to mouth (author, 2026-12-04; also the cell's records)
WALL = 3.0             # grasped from the side by the AG-95 at 60 % force, and must not leak
FLOOR = 3.0            # 15 layers at 0.2: all solid
INNER_CHAMFER = 2.0    # 45 deg fill where the floor meets the wall
FOOT = 0.5             # 45 deg at the outer bottom edge
SEGMENTS = 256         # vertices on the circle; chord sag 0.002 mm at r 27

GLASS_RIM_OD = 60.0    # for the preview only: what the stand-in leaves out
GLASS_SPOUT = 4.0      # spout past the rim

# hardware/tag_mount/make_tag_mount.py defaults: the pad the beaker stands on
PAD_R, PAD_T, TAG_SQUARE, TAG_CENTER, BRIDGE_W = 20.0, 2.0, 88.0, 110.0, 8.0

PETG_DENSITY = 1.27    # g/cm3, for the mass estimate


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--od', type=float, default=OD, help='outside diameter [mm]')
    p.add_argument('--height', type=float, default=HEIGHT, help='overall height [mm]')
    p.add_argument('--wall', type=float, default=WALL, help='side wall [mm]')
    p.add_argument('--floor', type=float, default=FLOOR, help='bottom [mm]')
    p.add_argument('--preview', action='store_true', help='write preview_beaker_standin.png (matplotlib)')
    p.add_argument('--out', default=HERE, help='output directory')
    return p.parse_args(argv)


def design(a):
    R, H, W, T = a.od / 2, a.height, a.wall, a.floor
    RI = R - W
    c = min(INNER_CHAMFER, RI / 2, H - T - 1.0)
    if W < 1.2:
        raise SystemExit('wall %.2f: under 3 lines of a 0.4 nozzle' % W)
    if T < 1.0 or H - T < 5.0:
        raise SystemExit('floor %.2f in a %.1f cup makes no cup' % (T, H))
    profile = [(0.0, 0.0), (R - FOOT, 0.0), (R, FOOT), (R, H), (RI, H),
               (RI, T + c), (RI - c, T), (0.0, T)]          # CCW in (r, z)
    inner_area = math.pi * RI ** 2
    return dict(R=R, RI=RI, H=H, W=W, T=T, c=c, profile=profile, inner_area=inner_area)


def ring(r, z, n=SEGMENTS):
    if r == 0.0:
        return [(0.0, 0.0, z)] * n
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for k in range(n)]


def band(A, B):
    """Triangles between two rings, A then B along the profile."""
    n = len(A)
    tris = []
    for k in range(n):
        k1 = (k + 1) % n
        for t in ((A[k], A[k1], B[k1]), (A[k], B[k1], B[k])):
            if len({t[0], t[1], t[2]}) == 3:                 # drop the slivers where a ring is the axis
                tris.append(t)
    return tris


def revolve(profile, n=SEGMENTS):
    """Triangles of the solid swept by a closed (r, z) profile about the z axis, outward-facing."""
    rings = [ring(r, z, n) for r, z in profile]
    tris = []
    for i in range(len(profile)):
        if profile[i][0] == 0.0 and profile[(i + 1) % len(profile)][0] == 0.0:
            continue                                          # along the axis: no surface
        tris += band(rings[i], rings[(i + 1) % len(profile)])
    if volume(tris) < 0:
        tris = [(p, r, q) for p, q, r in tris]
    return tris


def volume(tris):
    v = 0.0
    for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in tris:
        v += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return v / 6.0


def closed(tris):
    """True if every edge is used once in each direction (watertight, consistently oriented)."""
    edges = {}
    for t in tris:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[e] = edges.get(e, 0) + 1
    return all(c == 1 and edges.get((b, a)) == 1 for (a, b), c in edges.items())


def normal(p, q, r):
    u = [q[i] - p[i] for i in range(3)]
    v = [r[i] - p[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    m = math.sqrt(sum(x * x for x in n)) or 1.0
    return [x / m for x in n]


def write_stl(path, tris, label):
    with open(path, 'wb') as f:
        f.write(label.encode()[:80].ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for t in tris:
            f.write(struct.pack('<12fH', *normal(*t), *t[0], *t[1], *t[2], 0))


def fill_ml(d, depth):
    """Liquid volume [mL] at a depth over the floor (the chamfer ring taken out)."""
    c = d['c']
    lost = math.pi * c * c * (d['RI'] - c / 3.0) if depth >= c else 0.0   # 45 deg fillet ring, Pappus
    return (d['inner_area'] * depth - lost) / 1000.0


def report(a, d, path, vol, ok):
    pr = print
    pr('== beaker stand-in: OD %.1f, height %.1f, wall %.1f, floor %.1f' % (a.od, d['H'], d['W'], d['T']))
    pr('   bore %.1f across, %.1f deep; 45 deg %.1f at the floor, %.1f at the outer bottom edge'
       % (2 * d['RI'], d['H'] - d['T'], d['c'], FOOT))
    lost = (d['inner_area'] * d['c'] - fill_ml(d, d['c']) * 1000.0)         # the floor chamfer's ring
    pr('   holds %.0f mL to the brim; water depth for 10 / 30 / 50 g: %.1f / %.1f / %.1f mm'
       % (fill_ml(d, d['H'] - d['T']), *[(g * 1000.0 + lost) / d['inner_area'] for g in (10, 30, 50)]))
    pr('   material %.1f cm3 (solid), %.0f g in PETG' % (vol / 1000.0, vol / 1000.0 * PETG_DENSITY))
    pr('   mesh closed: %s; %s' % (ok, os.path.relpath(path)))
    pr('   glass beaker for comparison (author): rim %.0f across, spout +%.0f: left out' % (GLASS_RIM_OD, GLASS_SPOUT))


def preview(a, d, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle, Polygon, Rectangle

    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', size=10.5)
    fb = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=11.5)
    ft = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=14)
    R, RI, H, T, c = d['R'], d['RI'], d['H'], d['T'], d['c']
    cup, bore = '#e8a64c', 'white'

    fig, (s, t) = plt.subplots(1, 2, figsize=(14, 7.2), gridspec_kw=dict(width_ratios=[1, 1.35]))
    fig.suptitle('비커 대용 컵: 지름 %g × 높이 %g, 벽 %g · 바닥 %g (단위 mm)' % (a.od, H, d['W'], T),
                 fontproperties=ft)

    # --- section through the axis, standing on the tag pad
    half = [(r, z) for r, z in d['profile']]
    full = half + [(-r, z) for r, z in reversed(half)]
    s.add_patch(Rectangle((-PAD_R, -PAD_T), 2 * PAD_R, PAD_T, fc='#bbbbbb', ec='#555'))
    s.add_patch(Polygon(full, closed=True, fc=cup, ec='#8a5a10', lw=1.2))
    s.add_patch(Polygon([(-RI, H), (-RI, T + c), (-RI + c, T), (RI - c, T), (RI, T + c), (RI, H)],
                        closed=True, fc=bore, ec='#8a5a10', lw=1.0))
    s.plot([-GLASS_RIM_OD / 2, -R], [H, H], color='#3060c0', lw=1.0, ls='--')
    s.plot([R, GLASS_RIM_OD / 2 + GLASS_SPOUT], [H, H], color='#3060c0', lw=1.0, ls='--')
    s.text(R + 2.5, H + 1.0, '유리 비커의 입구 테 %g, 주둥이 +%g\n(대용 컵에는 없음)' % (GLASS_RIM_OD, GLASS_SPOUT),
           color='#3060c0', fontproperties=fp, va='bottom', ha='left')

    def dim(x0, y0, x1, y1, text, off=(0, 0), ha='center'):
        s.annotate('', xy=(x0, y0), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='<->', color='#c00000', lw=1.1, shrinkA=0, shrinkB=0))
        s.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], text, color='#c00000', fontproperties=fb,
               ha=ha, va='center')

    dim(-R, -9, R, -9, '%g' % a.od, off=(0, -3))
    dim(-RI, H - 8, RI, H - 8, '%.0f' % (2 * RI), off=(0, 3))
    dim(R + 6, 0, R + 6, H, '%g' % H, off=(2, 0), ha='left')
    dim(RI, 46, R, 46, '%g' % d['W'], off=(0, 3.5))
    dim(-R - 5, 0, -R - 5, T, '%g' % T, off=(-2, 0), ha='right')
    s.text(0, -PAD_T - 17, '태그 마운트 패드 (R%g, %g mm)' % (PAD_R, PAD_T), ha='center', fontproperties=fp,
           color='#555')
    s.text(0, T + 12, '안쪽 바닥 모서리 45° %g\n바깥 바닥 모서리 45° %g' % (c, FOOT), ha='center',
           fontproperties=fp)
    s.set_xlim(-R - 16, R + 30)
    s.set_ylim(-PAD_T - 22, H + 12)
    s.set_aspect('equal')
    s.axis('off')
    s.set_title('축 단면 (출력 자세: 바닥이 베드)', fontproperties=fb)

    # --- top view on the tag mount: plate at the origin, pad at TAG_CENTER
    h, b = TAG_SQUARE / 2, BRIDGE_W / 2
    t.add_patch(Rectangle((-h, -h), 2 * h, 2 * h, fc='#dddddd', ec='#555'))
    t.add_patch(Rectangle((-35, -35), 70, 70, fc='#222222', ec='none'))
    t.text(0, 0, 'tag 70', color='white', ha='center', va='center', fontproperties=fb)
    t.add_patch(Rectangle((h, -b), TAG_CENTER - h - PAD_R + 1, 2 * b, fc='#dddddd', ec='#555'))
    t.add_patch(Circle((TAG_CENTER, 0), PAD_R, fc='#bbbbbb', ec='#555'))
    t.add_patch(Circle((TAG_CENTER, 0), R, fc=cup, ec='#8a5a10', alpha=0.55, lw=1.4))
    t.add_patch(Circle((TAG_CENTER, 0), RI, fc='none', ec='#8a5a10', ls=':', lw=1.0))
    t.add_patch(Circle((TAG_CENTER, 0), GLASS_RIM_OD / 2, fc='none', ec='#3060c0', ls='--', lw=1.0))
    t.plot([TAG_CENTER], [0], 'k+', ms=10)
    t.annotate('', xy=(0, -h - 8), xytext=(TAG_CENTER, -h - 8),
               arrowprops=dict(arrowstyle='<->', color='#c00000', lw=1.1, shrinkA=0, shrinkB=0))
    t.text(TAG_CENTER / 2, -h - 12, '%g (태그 중심 → 패드 중심)' % TAG_CENTER, color='#c00000', ha='center',
           va='top', fontproperties=fb)
    t.text(TAG_CENTER, R + 10, '컵 바닥 %g이 패드 %g를 덮는다\n패드 가운데에 놓는다' % (a.od, 2 * PAD_R),
           ha='center', va='bottom', fontproperties=fp)
    t.set_xlim(-h - 8, TAG_CENTER + R + 18)
    t.set_ylim(-h - 28, h + 24)
    t.set_aspect('equal')
    t.axis('off')
    t.set_title('위에서 본 모습: 태그 마운트 위 (점선 파랑: 유리 비커 입구 테 %g)' % GLASS_RIM_OD, fontproperties=fb)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    a = parse()
    d = design(a)
    tris = revolve(d['profile'])
    vol, ok = volume(tris), closed(tris)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'beaker_standin.stl')
    write_stl(path, tris, 'beaker stand-in OD %g H %g wall %g, mm, print pose' % (a.od, a.height, a.wall))
    report(a, d, path, vol, ok)
    if not ok:
        raise SystemExit('mesh not closed')
    if a.preview:
        p = os.path.join(a.out, 'preview_beaker_standin.png')
        preview(a, d, p)
        print('   preview: %s' % os.path.relpath(p))


if __name__ == '__main__':
    main()
