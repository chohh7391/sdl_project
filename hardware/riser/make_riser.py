#!/usr/bin/env python3
r"""Printed beaker riser for round two (Access-2026-51865): an 80 x 80 x 37 mm block.

The AG-95's level side grasp cannot pick a beaker off the bare bench or set one down on it, so every
beaker it picks or places stands on a support of D's box height. Case B moves O (beaker3) off D's
box and sets it down at base_link (0.50, 0.10); in case C, E starts on its own support at
(0.48, -0.30) (author's choice). Print two of this block, one for each spot; case B+C uses both.

The planner models it as an axis-aligned box. Keep these two numbers equal to the planner's:
  side   80 mm  RISER_SIDE_M 0.080 (scripts/real_cell/plan_remote.sh --risers)
  height 37 mm  SDL_BEAKER_RISER_M 0.037 (round two's environment, scripts/real_cell/WORKFLOW.md),
                the height of D's real 160 x 80 x 37 box
A different size here means a different size there.

What stands on it: a beaker on a tag mount (hardware/tag_mount): R20 pad, 2 mm, and an 8 mm bridge
to an 88 mm tag plate centred 110 mm from the pad centre. The bridge and plate overhang the edge in
whatever direction the plate points, so the top is flat and nothing rises above it anywhere.

Section through the middle of a side, mm, z up from the bed (= the bench):

         -40            0             40
          +-------------+-+-----------+   z = HEIGHT   flat top; centre cross CROSS_W wide,
          |             cross         |                CROSS_D deep (index only)
          |                          ||
          |                     side groove GROOVE_W wide, GROOVE_D deep, full height,
          |                          ||   at the middle of each of the four sides
          |                           |
          +.                         .+   z = FOOT_H
           +-------------------------+    z = 0        FOOT inset: the first layers' squish
                                                       (elephant's foot) stays inside 80

Every feature is axis-aligned, so the solid is a set of cells of a rectilinear grid and the mesh is
the boundary faces between filled and empty cells (no boolean library needed). The STL is the print
orientation and the use orientation: bottom on the bed, centre of the footprint at x = y = 0.

    python3 make_riser.py [--side 80 --height 37] [--no-cross] [--preview] [--out DIR]
"""
import argparse
import math
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))

SIDE = 80.0         # RISER_SIDE_M 0.080 (planner)
HEIGHT = 37.0       # SDL_BEAKER_RISER_M 0.037 (planner); D's box is 37 tall
GROOVE_W = 2.0      # side alignment grooves: line them up with tape on the bench
GROOVE_D = 1.0
CROSS_W = 1.0       # top centre cross: where the pad landed, read against it
CROSS_D = 0.4       # two 0.2 layers; the brief allows up to 0.6
FOOT = 0.5          # bottom-edge step inset against elephant's foot
FOOT_H = 0.4        # two 0.2 layers

# hardware/tag_mount/make_tag_mount.py defaults, for the preview
PAD_R, PAD_T, TAG_SQUARE, TAG_CENTER, BRIDGE_W = 20.0, 2.0, 88.0, 110.0, 8.0
BEAKER_OD, BEAKER_H = 54.0, 70.0     # glass beaker body (author, 2026-12-04), for the preview

PLA_DENSITY = 1.24  # g/cm3, for the solid-mass figure only


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--side', type=float, default=SIDE, help='footprint, square [mm]')
    p.add_argument('--height', type=float, default=HEIGHT, help='height [mm]')
    p.add_argument('--groove-w', type=float, default=GROOVE_W, help='side groove width [mm]')
    p.add_argument('--groove-d', type=float, default=GROOVE_D, help='side groove depth [mm], 0 = none')
    p.add_argument('--cross-w', type=float, default=CROSS_W, help='top cross width [mm]')
    p.add_argument('--cross-d', type=float, default=CROSS_D, help='top cross depth [mm], at most 0.6')
    p.add_argument('--no-cross', action='store_true', help='leave the top plain')
    p.add_argument('--foot', type=float, default=FOOT, help='bottom-edge step inset [mm], 0 = none')
    p.add_argument('--foot-h', type=float, default=FOOT_H, help='bottom-edge step height [mm]')
    p.add_argument('--preview', action='store_true', help='write preview_riser.png (matplotlib)')
    p.add_argument('--out', default=HERE, help='output directory')
    return p.parse_args(argv)


def design(a):
    h, H = a.side / 2, a.height
    cross_d = 0.0 if a.no_cross else a.cross_d
    if cross_d > 0.6:
        raise SystemExit('cross %.2f deep: the pad may catch on it (at most 0.6)' % cross_d)
    if a.groove_d and (a.groove_w <= 0 or a.groove_d >= h / 4):
        raise SystemExit('groove %g x %g: not a shallow groove' % (a.groove_w, a.groove_d))
    if a.foot and (a.foot_h <= 0 or a.foot_h >= H / 4):
        raise SystemExit('foot step %g tall: not a small step' % a.foot_h)
    gw, cw = a.groove_w / 2, a.cross_w / 2

    def solid(x, y, z):
        """True if the point (a cell centre) is inside the riser."""
        if abs(x) > h or abs(y) > h or not 0 < z < H:
            return False
        if a.foot and z < a.foot_h and max(abs(x), abs(y)) > h - a.foot:
            return False
        if a.groove_d:
            if abs(y) < gw and abs(x) > h - a.groove_d:
                return False
            if abs(x) < gw and abs(y) > h - a.groove_d:
                return False
        if cross_d and z > H - cross_d and (abs(x) < cw or abs(y) < cw):
            return False
        return True

    planes = {-h, h, 0.0}
    if a.foot:
        planes |= {-(h - a.foot), h - a.foot}
    if a.groove_d:
        planes |= {-gw, gw, -(h - a.groove_d), h - a.groove_d}
    if cross_d:
        planes |= {-cw, cw}
    xs = sorted(planes)
    zs = sorted({0.0, H} | ({a.foot_h} if a.foot else set()) | ({H - cross_d} if cross_d else set()))
    return dict(h=h, H=H, xs=xs, ys=xs, zs=zs, solid=solid, cross_d=cross_d)


def cell_mesh(d):
    """Triangles of the boundary between filled and empty cells, outward-facing."""
    xs, ys, zs, solid = d['xs'], d['ys'], d['zs'], d['solid']
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    mid = lambda v, i: (v[i] + v[i + 1]) / 2

    def filled(i, j, k):
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            return False
        return solid(mid(xs, i), mid(ys, j), mid(zs, k))

    tris = []

    def quad(p0, p1, p2, p3):            # counter-clockwise seen from outside
        tris.append((p0, p1, p2))
        tris.append((p0, p2, p3))

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if not filled(i, j, k):
                    continue
                x0, x1, y0, y1, z0, z1 = xs[i], xs[i + 1], ys[j], ys[j + 1], zs[k], zs[k + 1]
                if not filled(i + 1, j, k):
                    quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))
                if not filled(i - 1, j, k):
                    quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))
                if not filled(i, j + 1, k):
                    quad((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0))
                if not filled(i, j - 1, k):
                    quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
                if not filled(i, j, k + 1):
                    quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
                if not filled(i, j, k - 1):
                    quad((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0))
    return tris


def volume(tris):
    v = 0.0
    for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in tris:
        v += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return v / 6.0


def closed(tris):
    """True if every edge is used once in each direction (watertight, 2-manifold edges, oriented)."""
    edges = {}
    for t in tris:
        for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[e] = edges.get(e, 0) + 1
    return all(c == 1 and edges.get((b, a)) == 1 for (a, b), c in edges.items())


def manifold_vertices(tris):
    """True if the faces around every vertex form one fan (no pinch points)."""
    around = {}
    for t in tris:
        for k in range(3):
            around.setdefault(t[k], []).append((t[(k + 1) % 3], t[(k + 2) % 3]))
    for fans in around.values():
        nxt = {a: b for a, b in fans}
        if len(nxt) != len(fans):
            return False
        start = fans[0][0]
        v, n = start, 0
        while True:
            v = nxt.get(v)
            n += 1
            if v is None or n > len(fans):
                return False
            if v == start:
                break
        if n != len(fans):
            return False
    return True


def euler(tris):
    verts = {p for t in tris for p in t}
    edges = {frozenset(e) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    return len(verts) - len(edges) + len(tris)


def bbox(tris):
    pts = [p for t in tris for p in t]
    return [(min(p[i] for p in pts), max(p[i] for p in pts)) for i in range(3)]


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


def report(a, d, path, tris, vol, checks):
    pr = print
    pr('== riser %g x %g x %g (planner: RISER_SIDE_M %.3f, SDL_BEAKER_RISER_M %.3f)'
       % (a.side, a.side, d['H'], a.side / 1000, d['H'] / 1000))
    pr('   side grooves %g wide x %g deep, full height, middle of each side' % (a.groove_w, a.groove_d)
       if a.groove_d else '   no side grooves')
    pr('   top cross %g wide x %g deep, edge to edge' % (a.cross_w, d['cross_d'])
       if d['cross_d'] else '   plain top')
    pr('   bottom-edge step %g in x %g up' % (a.foot, a.foot_h) if a.foot else '   no bottom step')
    (x0, x1), (y0, y1), (z0, z1) = bbox(tris)
    pr('   bounding box x %.2f..%.2f, y %.2f..%.2f, z %.2f..%.2f' % (x0, x1, y0, y1, z0, z1))
    pr('   volume %.2f cm3 solid (%.0f g in PLA at 100 %%); %d triangles' % (vol / 1000.0,
       vol / 1000.0 * PLA_DENSITY, len(tris)))
    pr('   closed %s, vertex fans %s, Euler %d; %s' % (checks['closed'], checks['fans'], checks['euler'],
                                                     os.path.relpath(path)))


def preview(a, d, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle, Polygon, Rectangle

    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', size=10.5)
    fb = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=11.5)
    ft = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=14)
    h, H, cd = d['h'], d['H'], d['cross_d']
    gw, gd, cw = a.groove_w / 2, a.groove_d, a.cross_w / 2
    body, edge, red = '#8fb3d9', '#2c5a8a', '#c00000'

    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.55, 0.8, 0.8], height_ratios=[1.1, 1])
    t = fig.add_subplot(gs[:, 0])
    s = fig.add_subplot(gs[0, 1:])
    dA = fig.add_subplot(gs[1, 1])
    dB = fig.add_subplot(gs[1, 2])
    fig.suptitle('라운드 2 받침대: %g × %g × %g mm, 같은 STL을 2개 출력 (B: (0.50, 0.10), C: (0.48, −0.30))'
                 % (a.side, a.side, H), fontproperties=ft)

    def dim(ax, x0, y0, x1, y1, text, off=(0, 0), ha='center', fpp=fb):
        ax.annotate('', xy=(x0, y0), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='<->', color=red, lw=1.1, shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], text, color=red, fontproperties=fpp,
                ha=ha, va='center')

    # --- top view, with a tag mount whose plate points +x
    outline = [(-h, -h), (-gw, -h), (-gw, -h + gd), (gw, -h + gd), (gw, -h), (h, -h),
               (h, -gw), (h - gd, -gw), (h - gd, gw), (h, gw), (h, h),
               (gw, h), (gw, h - gd), (-gw, h - gd), (-gw, h), (-h, h),
               (-h, gw), (-h + gd, gw), (-h + gd, -gw), (-h, -gw)]
    t.add_patch(Polygon(outline, closed=True, fc=body, ec=edge, lw=1.3))
    if cd:
        t.add_patch(Rectangle((-h, -cw), 2 * h, 2 * cw, fc=edge, ec='none'))
        t.add_patch(Rectangle((-cw, -h), 2 * cw, 2 * h, fc=edge, ec='none'))
    hp, b = TAG_SQUARE / 2, BRIDGE_W / 2
    px = TAG_CENTER                                   # plate centre, pad at the origin
    t.add_patch(Rectangle((px - hp, -hp), TAG_SQUARE, TAG_SQUARE, fc='none', ec='#555', ls='--', lw=1.1))
    t.add_patch(Rectangle((PAD_R - 1, -b), px - hp - PAD_R + 1, 2 * b, fc='none', ec='#555', ls='--', lw=1.1))
    t.add_patch(Circle((0, 0), PAD_R, fc='none', ec='#555', ls='--', lw=1.1))
    t.add_patch(Circle((0, 0), BEAKER_OD / 2, fc='none', ec='#b06000', ls=':', lw=1.2))
    t.text(px, 0, '태그 판 %g\n(받침대 밖으로\n나간다, 방향은 아무 쪽)' % TAG_SQUARE, ha='center', va='center',
           fontproperties=fp, color='#555')
    t.text(-9, 9, '패드 R%g' % PAD_R, ha='center', va='center', fontproperties=fp, color='#333',
           bbox=dict(fc=body, ec='none', pad=0.5))
    t.text(h - 2, -h + 2.5, '비커 몸통 %g\n(주황 점선)' % BEAKER_OD, ha='right', va='bottom', fontproperties=fp,
           color='#b06000')
    dim(t, -h, -h - 9, h, -h - 9, '%g' % a.side, off=(0, -4))
    dim(t, -h - 9, -h, -h - 9, h, '%g' % a.side, off=(-3, 0), ha='right')
    t.annotate('옆면 홈 %g × 깊이 %g\n(벤치 테이프 선에 맞춘다)' % (a.groove_w, gd), xy=(gw, h - gd / 2),
               xytext=(14, h + 14), fontproperties=fp, arrowprops=dict(arrowstyle='->', color='#333'))
    if cd:
        t.annotate('윗면 십자 %g × 깊이 %g' % (a.cross_w, cd), xy=(-h + 8, 0), xytext=(-h + 2, -h + 16),
                   fontproperties=fp, arrowprops=dict(arrowstyle='->', color='#333'))
    t.set_xlim(-h - 22, px + hp + 6)
    t.set_ylim(-max(h, hp) - 22, max(h, hp) + 24)
    t.set_aspect('equal')
    t.axis('off')
    t.set_title('위에서 본 모습 (회색 점선: 태그 마운트, 판이 +x를 향할 때)', fontproperties=fb)

    # --- front view (seen from -y), with the pad, the tag bridge and a beaker on top
    f = a.foot if a.foot else 0.0
    fh = a.foot_h if a.foot else 0.0
    s.add_patch(Polygon([(-h + f, 0), (h - f, 0), (h - f, fh), (h, fh), (h, H), (-h, H), (-h, fh), (-h + f, fh)],
                        closed=True, fc=body, ec=edge, lw=1.2))
    if gd:
        s.add_patch(Rectangle((-gw, 0), 2 * gw, H, fc='#6f97c4', ec=edge, lw=0.8))
        s.annotate('홈 %g (전체 높이)' % a.groove_w, xy=(gw, H * 0.3), xytext=(12, H * 0.22),
                   fontproperties=fp, arrowprops=dict(arrowstyle='->', color='#333'))
    s.plot([-h - 14, h + 60], [0, 0], color='#333', lw=1.5)
    s.text(h + 58, -1.5, '벤치', ha='right', va='top', fontproperties=fp)
    s.add_patch(Rectangle((-PAD_R, H), 2 * PAD_R, PAD_T, fc='#bbbbbb', ec='#555'))
    s.add_patch(Rectangle((PAD_R, H), h + 58 - PAD_R, PAD_T, fc='#dddddd', ec='#555', ls='--'))
    s.text(h + 4, H + PAD_T + 2.5, '브리지·태그 판은 받침대 밖으로 떠서 나간다', fontproperties=fp, color='#555')
    s.add_patch(Rectangle((-BEAKER_OD / 2, H + PAD_T), BEAKER_OD, 28, fc='none', ec='#b06000', ls=':'))
    s.text(0, H + PAD_T + 14, '비커', ha='center', fontproperties=fp, color='#b06000')
    s.text(-h / 2 - 4, H / 2, '속이 찬 블록\n(채움은 슬라이서)', ha='center', va='center', fontproperties=fp)
    dim(s, -h - 6, 0, -h - 6, H, '%g' % H, off=(-2, 0), ha='right')
    dim(s, -h, -6, h, -6, '%g' % a.side, off=(0, -3.5))
    s.set_xlim(-h - 18, h + 60)
    s.set_ylim(-13, H + PAD_T + 32)
    s.set_aspect('equal')
    s.axis('off')
    s.set_title('앞에서 본 모습: 윗면 위로 튀어나온 것 없음 (패드가 가운데에 놓인다)', fontproperties=fb)

    # --- detail A: bottom-edge step, x10
    if a.foot:
        f, fh = a.foot, a.foot_h
        dA.add_patch(Polygon([(-3, 0), (-f, 0), (-f, fh), (0, fh), (0, 2.5), (-3, 2.5)], closed=True,
                             fc=body, ec=edge, lw=1.4))
        dA.plot([-3.2, 1.2], [0, 0], color='#333', lw=1.5)
        dA.plot([0, 0], [-0.3, fh], color=red, lw=0.8, ls=':')
        dim(dA, -f, -0.45, 0, -0.45, '%g' % f, off=(0, -0.3), fpp=fp)
        dim(dA, 0.35, 0, 0.35, fh, '%g' % fh, off=(0.12, 0), ha='left', fpp=fp)
        dA.text(-1.5, 1.4, '바닥 모서리 턱\n(첫 층이 퍼져도\n%g 안쪽)' % a.side, ha='center', va='center', fontproperties=fp)
        dA.set_xlim(-3.3, 1.5)
        dA.set_ylim(-1.2, 2.7)
    dA.set_aspect('equal')
    dA.axis('off')
    dA.set_title('상세 A: 바닥 모서리 (확대)', fontproperties=fb)

    # --- detail B: top cross groove section, x10
    if cd:
        dB.add_patch(Polygon([(-3, -2), (3, -2), (3, 0), (cw, 0), (cw, -cd), (-cw, -cd), (-cw, 0), (-3, 0)],
                             closed=True, fc=body, ec=edge, lw=1.4))
        dim(dB, -cw, 0.45, cw, 0.45, '%g' % a.cross_w, off=(0, 0.35), fpp=fp)
        dim(dB, cw + 0.5, -cd, cw + 0.5, 0, '%g' % cd, off=(0.15, 0), ha='left', fpp=fp)
        dB.add_patch(Rectangle((-2.6, 0), 2.1, 0.12, fc='#bbbbbb', ec='#555', lw=0.6))
        dB.text(-1.55, 0.6, '패드 (2 mm)', ha='center', fontproperties=fp, color='#555')
        dB.text(0, -1.2, '1 mm 홈은 패드(지름 %g)가\n걸리지 않고 넘어간다' % (2 * PAD_R), ha='center', va='center',
                fontproperties=fp)
        dB.set_xlim(-3.3, 3.3)
        dB.set_ylim(-2.3, 1.6)
    dB.set_aspect('equal')
    dB.axis('off')
    dB.set_title('상세 B: 윗면 십자 단면 (확대)', fontproperties=fb)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    a = parse()
    d = design(a)
    tris = cell_mesh(d)
    vol = volume(tris)
    checks = dict(closed=closed(tris), fans=manifold_vertices(tris), euler=euler(tris))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'riser_%gx%gx%g.stl' % (a.side, a.side, a.height))
    write_stl(path, tris, 'round-two riser %g x %g x %g, mm, print pose' % (a.side, a.side, a.height))
    report(a, d, path, tris, vol, checks)
    if not (checks['closed'] and checks['fans'] and checks['euler'] == 2):
        raise SystemExit('mesh not closed / not 2-manifold / not one genus-0 shell')
    if a.preview:
        p = os.path.join(a.out, 'preview_riser.png')
        preview(a, d, p)
        print('   preview: %s' % os.path.relpath(p))


if __name__ == '__main__':
    main()
