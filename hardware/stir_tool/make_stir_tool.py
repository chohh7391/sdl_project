#!/usr/bin/env python3
r"""Stirring-rod tool for the FR5's Magbot TCV1: a printed rod whose steel washer the master grips.

There is no tool plate (slave). The master's magnet takes a carbon-steel washer epoxied onto the
top of a short cylinder. Under the cylinder is a square plate that rests on the rack like the
AG-95 slave's plate, and under that the rod. Half section through the axis, in the tool frame:
origin at the washer's mating face, on the axis; +z down the rod, which is the flange's z when the
tool hangs from the master; mm.

          master: the washer rests on its proud outer steel rim (washer face, z = 0)
         ================
         |    washer    |                  z = 0 .. T, smooth side up, burr side down
         |     plug     |                  seat at z = T: flat, the print's first layer
         |   cylinder   |                  the washer's OD across, BOSS_H tall (author, 2026-12-03)
    _____|              |_____
   |       square plate       |           PLATE square, PLATE_T thick: its underside rests on the
   |__________________________|           rack's fork, its edge behind the fork's stops
               \    /                     45 deg from ROOT_R to ROD_R_ROOT under the plate
                |  |                      taper ROD_R_ROOT -> ROD_R_TIP
                |  |                      straight, radius ROD_R_TIP, STRAIGHT long
                \__/                      hemispherical tip, z = REACH

Why this shape (author, 2026-12-03): the author held the 10x40 and the 12x50 washer bare to the
master with the magnet ON. Both held; the 12x50, which covers the whole outer steel rim (RIM_OD
across), felt steadier, so it is the pick. The rim stands a little proud of the centre steel, so a
washer this wide rests on the rim and the centre steel sits a little behind it. The cylinder under
the washer is the washer's own OD, as in the author's sketch. The square plate gives the rack a
flat seat, like the AG-95 slave's plate in the AG-95 rack.

The STL is written in the tool frame, which is also the print orientation: its lowest point is the
washer seat, so a slicer lays the seat on the bed and the rod grows upward. The plate's top face
hangs BOSS_H over the bed, so it needs supports there (build plate only); nothing else does (the
plug hole's ceiling is a 45 deg cone, the rod narrows upward). The plug (a small separate part, also
in the tool frame, wide end down) centres the washer on the axis: its narrow end goes into the hole,
its wide end into the washer's bore. It is the only part that depends on the bore and thickness.

stir.py --rod-length is wrist3_link -> tip along the flange z. On the FR5 the flange face
(tool_tcp) is WRIST3_TO_FLANGE = 100 mm past wrist3_link (fr5_macro.xacro). So:
rod_length = WRIST3_TO_FLANGE + flange->magnet face + REACH. Measure both after assembly.

    python3 make_stir_tool.py [--od --bore --thick] [--boss-h --plate --plate-t]
        [--flange-to-face] [--vessel-h --tip-depth --camera-z] [--reach] [--preview] [--out DIR]
"""
import argparse
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# The master's face (author, 2026-12-03, by eye and calipers).
RIM_OD = 42.0        # outer steel rim, across; it stands a little proud of the centre steel
CENTRE_D = 15.0      # centre steel, across ("about")

# Washers on hand: Coupang, seller 대경볼트, "일반 대와샤 ... 스틸", yellow-zinc carbon steel. The
# M12x50's bore and thickness are the author's caliper readings (2026-12-03; the listing said 3T),
# its OD is the listing's; the M10x40 is all listing/presumed. The plug follows the bore and the
# thickness; the print takes the OD (the cylinder), the bore (the burr groove, 1.6 wide) and the
# thickness (the rod's length, REACH being measured from the washer face).
WASHERS = {
    'M12x50': dict(od=50.0, bore=13.2, thick=2.5),    # the pick (author, 2026-12-03): steadier on the master
    'M10x40': dict(od=40.0, bore=10.5, thick=2.5),    # also holds; narrower than the rim
}
PICK = 'M12x50'

# The washer seat on the cylinder's top (design choices).
EDGE_CHAMF = 0.4     # 45 deg at the seat's rim, eats the first layer's elephant foot
GROOVE_HW = 0.8      # 45 deg V-groove under the bore edge, for its punching burr (half width = depth)
HOLE_D = 7.4         # plug hole in the seat
HOLE_DEPTH = 5.0     # cylindrical part; the ceiling above it is a 45 deg cone (no bridge)

# The plug.
PLUG_CLEAR = 0.15    # radial, plug to the washer bore and to the hole
PLUG_TOP_GAP = 0.6   # the plug stops this far below the washer face: only steel meets the magnet
PLUG_CHAMF = 0.3

# The head (author's sketch, 2026-12-03). The cylinder under the washer is the washer's OD across
# unless --boss-d says otherwise.
BOSS_H = 3.0         # its height: the plate stays this + the washer's thickness below the magnet face
PLATE = 62.0         # square plate, side
PLATE_T = 6.0        # its thickness (the author: thicker is fine)
ROOT_R = 10.0        # the rod's root under the plate; the widest part below the plate (the rack's slot)
# UNMEASURED: how far the master's locating pins and contact block reach below the magnet face. The
# plate's top face is THICK + BOSS_H below it, and the pins sit over the plate.

# Flange face -> magnet face. UNMEASURED; it sets only REACH (through the camera) and
# rod_length. The lower bound 30: the master is 46 tall (catalog) less a nest of up to 18.4, plus
# the D435 ring's 4. A longer real value only lifts the camera further above the rim.
F_MIN = 30.0

# Wrist D435 (hardware/fr5_d435_mount README): the body's lowest point is 135.1 mm from the
# flange face along the tool axis, 37-82 mm off it. 0 if the camera is off the wrist.
CAMERA_Z = 135.1
CAMERA_CLEAR = 15.0  # camera kept this far above the rim while the tip is at depth

# Vessel and stirring. The 100 mL beaker is 50 across and 70 tall (pouring_controller.yaml,
# measured); stir.py's --inner-radius 22 leaves the glass to spare.
VESSEL_IR = 22.0     # --inner-radius
VESSEL_H = 70.0      # --height, bottom to rim
TIP_DEPTH = 15.0     # --depth, tip above the bottom
CIRCLE_R = 8.0       # --radius
WALL_MARGIN = 4.0    # --margin
RIM_MARGIN = 15.0    # the straight rod reaches this far above the rim at depth

# Rod.
ROD_R_TIP = 4.0      # = stir.py --rod-radius
ROD_R_ROOT = 7.0     # where the 45 deg under the plate ends and the taper starts
TAPER_MIN = 10.0     # shortest taper allowed

PRINTER_Z = 200.0    # build height, UNMEASURED

WRIST3_TO_FLANGE = 100.0   # fr5_macro.xacro wrist3_to_tool_tcp: the flange face is 0.1 m past wrist3_link
SEGMENTS = 128             # around the full circle; a multiple of 8, so the plate's corners are on it
TIP_STEPS = 12             # quarter circle of the tip


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--washer', default=PICK, choices=sorted(WASHERS))
    ap.add_argument('--od', type=float, help='washer OD, measured [mm]')
    ap.add_argument('--bore', type=float, help='washer bore, measured [mm]')
    ap.add_argument('--thick', type=float, help='washer thickness, measured [mm]')
    ap.add_argument('--boss-d', type=float, help='cylinder under the washer, across [mm]; default: the washer OD')
    ap.add_argument('--boss-h', type=float, default=BOSS_H, help='cylinder height, washer seat -> plate top [mm]')
    ap.add_argument('--plate', type=float, default=PLATE, help='square plate side [mm]')
    ap.add_argument('--plate-t', type=float, default=PLATE_T, help='square plate thickness [mm]')
    ap.add_argument('--flange-to-face', type=float,
                    help='FR5 flange face -> magnet face, measured with the D435 ring on [mm]; '
                         'default: the lower bound %g' % F_MIN)
    ap.add_argument('--camera-z', type=float, default=CAMERA_Z, help='0: no wrist camera')
    ap.add_argument('--vessel-ir', type=float, default=VESSEL_IR)
    ap.add_argument('--vessel-h', type=float, default=VESSEL_H)
    ap.add_argument('--tip-depth', type=float, default=TIP_DEPTH)
    ap.add_argument('--reach', type=float, help='washer face -> tip [mm]; default: the shortest that clears')
    ap.add_argument('--printer-z', type=float, default=PRINTER_Z)
    ap.add_argument('--preview', action='store_true', help='also write preview_<washer>.png (matplotlib)')
    ap.add_argument('--out', default=HERE)
    return ap.parse_args(argv)


def design(a, name):
    """Derived dimensions and the (r, z) profiles, or SystemExit with the reason."""
    w = dict(WASHERS[name])
    for k in ('od', 'bore', 'thick'):
        if getattr(a, k, None) is not None:
            w[k] = getattr(a, k)
    od, bore, t = w['od'], w['bore'], w['thick']
    d = dict(name=name, od=od, bore=bore, thick=t, warnings=[])
    warn = d['warnings'].append

    boss_d = a.boss_d if a.boss_d else od
    r_boss = boss_d / 2
    hole_r = HOLE_D / 2
    g = bore / 2
    if g - GROOVE_HW < hole_r + 0.25:
        raise SystemExit('%s: bore %g leaves no seat between the plug hole (d %g) and the burr groove'
                         % (name, bore, HOLE_D))
    if g + GROOVE_HW > r_boss - EDGE_CHAMF - 2.0:
        raise SystemExit('%s: bore %g leaves under 2 mm of seat on a %g cylinder' % (name, bore, boss_d))
    if t - PLUG_TOP_GAP < 1.0:
        raise SystemExit('%s: a %g thick washer leaves no plug in its bore' % (name, t))
    if od < RIM_OD:
        warn('OD %g is narrower than the master\'s %g rim: the washer covers only part of it' % (od, RIM_OD))
    if od < boss_d - 1.0:
        warn('OD %g is narrower than the %g cylinder: plastic reaches past the steel' % (od, boss_d))
    if a.boss_h < 1.0:
        raise SystemExit('a %g mm cylinder leaves the plate on the master' % a.boss_h)
    if a.plate / 2 < max(r_boss, ROOT_R) + 5.0:
        raise SystemExit('plate %g is no wider than the cylinder or the rod root' % a.plate)
    if a.plate_t < 3.0:
        raise SystemExit('plate %g thick is too thin to print flat' % a.plate_t)

    z_pt = t + a.boss_h                                 # plate top, toward the master
    z_pb = z_pt + a.plate_t                             # plate underside: rests on the rack
    z_root = z_pb + (ROOT_R - ROD_R_ROOT)               # 45 deg under the plate ends here
    if t + HOLE_DEPTH + hole_r > z_root:
        warn('the plug hole reaches past the plate into the rod root')

    straight = a.vessel_h - a.tip_depth + RIM_MARGIN
    depth_in = a.vessel_h - a.tip_depth                 # tip below the rim at depth
    f = a.flange_to_face if a.flange_to_face is not None else F_MIN
    body_need = z_root + TAPER_MIN + straight
    camera_need = (a.camera_z + CAMERA_CLEAR + depth_in - f) if a.camera_z > 0 else 0.0
    reach = a.reach if a.reach else float(math.ceil(max(body_need, camera_need)))
    if reach < body_need:
        raise SystemExit('%s: reach %g is shorter than the head, a %g taper and the %g straight need (%.1f)'
                         % (name, reach, TAPER_MIN, straight, body_need))
    if reach < camera_need:
        warn('reach %g puts the D435 %.1f mm above the rim, under the %g wanted'
             % (reach, f + reach - depth_in - a.camera_z, CAMERA_CLEAR))
    if CIRCLE_R + ROD_R_TIP > a.vessel_ir - WALL_MARGIN:
        raise SystemExit('circle %g + rod %g comes within %g of the wall (inner radius %g)'
                         % (CIRCLE_R, ROD_R_TIP, WALL_MARGIN, a.vessel_ir))
    if reach - t > a.printer_z:
        warn('print is %.0f mm tall, over the %g build height (UNMEASURED)' % (reach - t, a.printer_z))

    # The print's revolved parts. The top: from the plug hole's apex down its conical ceiling and
    # wall, out along the seat, down the cylinder's side to the plate's top. The rod: from the
    # plate's underside to the tip, on the axis. The plate's faces join the two (mesh()).
    top = [(0.0, t + HOLE_DEPTH + hole_r), (hole_r, t + HOLE_DEPTH), (hole_r, t),
           (g - GROOVE_HW, t), (g, t + GROOVE_HW), (g + GROOVE_HW, t),
           (r_boss - EDGE_CHAMF, t), (r_boss, t + EDGE_CHAMF), (r_boss, z_pt)]
    c = reach - ROD_R_TIP
    rod = [(ROOT_R, z_pb), (ROD_R_ROOT, z_root), (ROD_R_TIP, reach - straight)]
    rod += [(ROD_R_TIP * math.cos(0.5 * math.pi * i / TIP_STEPS), c + ROD_R_TIP * math.sin(0.5 * math.pi * i / TIP_STEPS))
            for i in range(TIP_STEPS)]
    rod += [(0.0, reach)]
    # Outline through the axis for drawings (the hole and the groove left out).
    outline = [(0.0, t), (r_boss, t), (r_boss, z_pt), (a.plate / 2, z_pt), (a.plate / 2, z_pb)] + rod

    # The plug: wide in the washer's bore, its step on the seat, narrow in the hole.
    r_up, r_low = g - PLUG_CLEAR, hole_r - PLUG_CLEAR
    z_top, z_low = PLUG_TOP_GAP, t + HOLE_DEPTH - 1.0
    plug = [(0.0, z_top), (r_up - PLUG_CHAMF, z_top), (r_up, z_top + PLUG_CHAMF), (r_up, t),
            (r_low, t), (r_low, z_low - PLUG_CHAMF), (r_low - PLUG_CHAMF, z_low), (0.0, z_low)]

    d.update(r_boss=r_boss, boss_h=a.boss_h, plate=a.plate, plate_t=a.plate_t, z_pt=z_pt, z_pb=z_pb,
             z_root=z_root, root_r=ROOT_R, straight=straight, reach=reach, body_need=body_need,
             camera_need=camera_need, f=f, depth_in=depth_in, top=top, rod=rod, outline=outline, plug=plug,
             plug_dims=(2 * r_up, t - z_top, 2 * r_low, z_low - t), rod_length=WRIST3_TO_FLANGE + f + reach,
             camera_above_rim=(f + reach - depth_in - a.camera_z) if a.camera_z > 0 else None)
    return d


def washer_profile(d):
    return [(d['bore'] / 2, 0.0), (d['od'] / 2, 0.0), (d['od'] / 2, d['thick']), (d['bore'] / 2, d['thick'])]


def ring(r, z, n=SEGMENTS):
    if r == 0.0:
        return [(0.0, 0.0, z)] * n
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for k in range(n)]


def square_ring(h, z, n=SEGMENTS):
    """Where each ring angle's ray meets the square of half side h; the corners are on the angles."""
    out = []
    for k in range(n):
        c, s = math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)
        if abs(abs(c) - abs(s)) < 1e-9:
            out.append((math.copysign(h, c), math.copysign(h, s), z))
        elif abs(c) > abs(s):
            out.append((math.copysign(h, c), h * s / abs(c), z))
        else:
            out.append((h * c / abs(s), math.copysign(h, s), z))
    return out


def band(A, B):
    """Triangles between two rings, A then B along a profile."""
    n = len(A)
    tris = []
    for k in range(n):
        k1 = (k + 1) % n
        for t in ((A[k], A[k1], B[k1]), (A[k], B[k1], B[k])):
            if len({t[0], t[1], t[2]}) == 3:           # drop the slivers where a ring is the axis
                tris.append(t)
    return tris


def revolve(profile, n=SEGMENTS):
    """Triangles of the solid swept by a closed (r, z) profile about the z axis, outward-facing."""
    rings = [ring(r, z, n) for r, z in profile]
    tris = []
    for i in range(len(profile)):
        if profile[i][0] == 0.0 and profile[(i + 1) % len(profile)][0] == 0.0:
            continue                                   # along the axis: no surface
        tris += band(rings[i], rings[(i + 1) % len(profile)])
    if volume(tris) < 0:
        tris = [(p, r, q) for p, q, r in tris]
    return tris


def mesh(d, n=SEGMENTS):
    """The print: the revolved top, the square plate's faces, the revolved rod; outward-facing."""
    tops = [ring(r, z, n) for r, z in d['top']]
    rods = [ring(r, z, n) for r, z in d['rod']]
    tris = []
    for i in range(len(tops) - 1):
        tris += band(tops[i], tops[i + 1])
    C, C2 = tops[-1], rods[0]
    S, S2 = square_ring(d['plate'] / 2, d['z_pt'], n), square_ring(d['plate'] / 2, d['z_pb'], n)
    for k in range(n):
        k1 = (k + 1) % n
        tris += [(C[k], C[k1], S[k1]), (C[k], S[k1], S[k])]             # plate top, round the cylinder
        tris += [(S[k], S[k1], S2[k1]), (S[k], S2[k1], S2[k])]          # plate sides
        tris += [(S2[k], S2[k1], C2[k1]), (S2[k], C2[k1], C2[k])]       # plate underside, round the rod
    for i in range(len(rods) - 1):
        tris += band(rods[i], rods[i + 1])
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
    m = math.sqrt(sum(c * c for c in n)) or 1.0
    return [c / m for c in n]


def write_stl(path, tris, label):
    with open(path, 'wb') as f:
        f.write(label.encode()[:80].ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for t in tris:
            f.write(struct.pack('<12fH', *normal(*t), *t[0], *t[1], *t[2], 0))


def report(a, d, paths, vol_print, vol_plug, vol_washer):
    pr = print
    measured = a.flange_to_face is not None
    pr('== %s: washer OD %g, bore %g, thick %g (see WASHERS for which are measured)'
       % (d['name'], d['od'], d['bore'], d['thick']))
    pr('   cylinder: d %.1f, z %.2f .. %.2f (washer seat .. plate top)' % (2 * d['r_boss'], d['thick'], d['z_pt']))
    pr('   plate: %.1f square, %.1f thick, z %.2f .. %.2f; its underside rests on the rack'
       % (d['plate'], d['plate_t'], d['z_pt'], d['z_pb']))
    pr('   rod: r %g at the plate, 45 deg to r %g at z %.2f, taper to r %g at z %.2f, straight %.1f, tip at z %.1f'
       % (d['root_r'], ROD_R_ROOT, d['z_root'], ROD_R_TIP, d['reach'] - d['straight'], d['straight'], d['reach']))
    pr('   REACH washer face -> tip      %.1f mm  (shortest for the body %.1f, for the camera %.1f)'
       % (d['reach'], d['body_need'], d['camera_need']))
    pr('   flange face -> magnet face    %.1f mm  (%s)' % (d['f'], 'measured' if measured else 'LOWER BOUND, unmeasured'))
    pr('   stir.py --rod-length          %.4f m (= %g wrist + flange->face + REACH; remeasure after assembly)'
       % (d['rod_length'] / 1000, WRIST3_TO_FLANGE))
    if d['camera_above_rim'] is not None:
        pr('   D435 above the rim at depth   %.1f mm%s' % (d['camera_above_rim'], '' if measured else ' or more'))
    pr('   master: the plate top is %.1f below the magnet face; its pins and contact block must not reach that '
       'far (UNMEASURED)' % d['z_pt'])
    pr('   plug: d %.2f x %.2f in the bore, d %.2f x %.2f in the hole' % d['plug_dims'])
    pr('   print %.1f mm tall, %.1f cm3 solid; supports under the plate only (%.1f over the bed); plug %.2f cm3; '
       'washer %.1f cm3 (%.0f g steel)' % (d['reach'] - d['thick'], vol_print / 1000, d['boss_h'], vol_plug / 1000,
                                         vol_washer / 1000, 7.85 * vol_washer / 1000))
    for w in d['warnings']:
        pr('   WARNING: ' + w)
    for p in paths:
        pr('   wrote ' + os.path.relpath(p))


def preview(a, d, tris, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def mirrored(prof):
        return ([r for r, _ in prof] + [-r for r, _ in reversed(prof)],
                [z for _, z in prof] + [z for _, z in reversed(prof)])

    def washer(ax, label):
        for s in (1, -1):
            ax.add_patch(plt.Rectangle((d['bore'] / 2 if s > 0 else -d['od'] / 2, 0), (d['od'] - d['bore']) / 2,
                                       d['thick'], color='#7f7f7f', label=label if s > 0 else None))

    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1), height_ratios=(1, 2.2))
    ax = fig.add_subplot(grid[:, 0])
    xs, zs = mirrored(d['outline'])
    ax.fill(xs, zs, color='#9cc3e6', ec='#1f4e79', lw=0.8, label='print (washer seat on the bed)')
    xs, zs = mirrored(d['plug'])
    ax.fill(xs, zs, color='#f4b183', ec='#843c0c', lw=0.8, label='plug (separate print)')
    washer(ax, 'washer')
    ax.add_patch(plt.Rectangle((-RIM_OD / 2, -14), RIM_OD, 14, fill=False, ec='#c00000', ls='--',
                               label='master steel (rim %g across, proud of the centre; pins UNMEASURED)' % RIM_OD))
    beam = d['z_pb']
    for s in (1, -1):
        x0 = ROOT_R + 1.5
        ax.add_patch(plt.Rectangle((x0 if s > 0 else -48, beam), 48 - x0, 12, color='#a9d18e', ec='#385723',
                                   label='rack fork (stir_rack column)' if s > 0 else None))
    rim = d['reach'] + a.tip_depth - a.vessel_h
    bottom = d['reach'] + a.tip_depth
    vx = -CIRCLE_R
    ax.plot([vx - a.vessel_ir, vx - a.vessel_ir, vx + a.vessel_ir, vx + a.vessel_ir], [rim, bottom, bottom, rim],
            color='#548235', lw=1.2,
            label='vessel inner wall (r %g, h %g), tip on its %g circle' % (a.vessel_ir, a.vessel_h, CIRCLE_R))
    ax.axhline(rim, color='#548235', ls=':', lw=0.8)
    ax.text(-88, rim - 1, 'rim', color='#548235', fontsize=8)
    if a.camera_z > 0:
        zc = a.camera_z - d['f']
        ax.add_patch(plt.Rectangle((37, zc - 25), 45, 25, color='#ffc000', alpha=0.5,
                                   label='D435, lowest at flange + %.1f (flange->face %.0f)' % (a.camera_z, d['f'])))
        ax.annotate('', xy=(60, rim), xytext=(60, zc), arrowprops=dict(arrowstyle='<->'))
        ax.text(62, (rim + zc) / 2, '%.0f' % d['camera_above_rim'], va='center')
    ax.text(d['plate'] / 2 + 2, (d['z_pt'] + d['z_pb']) / 2, 'plate %g sq.' % d['plate'], fontsize=8, va='center')
    ax.text(ROD_R_ROOT + 2, (d['z_root'] + d['reach'] - d['straight']) / 2,
            'taper r %g -> %g' % (ROD_R_ROOT, ROD_R_TIP), fontsize=8)
    ax.text(ROD_R_TIP + 2, d['reach'] - d['straight'] + 8, 'r %g, %g long' % (ROD_R_TIP, d['straight']), fontsize=8)
    ax.annotate('', xy=(-40, d['reach']), xytext=(-40, 0), arrowprops=dict(arrowstyle='<->'))
    ax.text(-42, d['reach'] / 2, 'REACH %.1f' % d['reach'], rotation=90, va='center', ha='right')
    ax.set_xlim(-90, 90)
    ax.set_ylim(bottom + 10, -30)
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('tool z [mm], 0 = washer face, + toward the tip')
    ax.set_title('%s: section, as it hangs' % d['name'])
    ax.legend(loc='lower left', fontsize=7)
    ax.grid(alpha=0.3)

    ins = fig.add_subplot(grid[0, 1])
    xs, zs = mirrored(d['top'] + [(d['plate'] / 2, d['z_pt']), (d['plate'] / 2, d['z_pb']), (0.0, d['z_pb'])])
    ins.fill(xs, zs, color='#9cc3e6', ec='#1f4e79', lw=0.8)
    xs, zs = mirrored(d['plug'])
    ins.fill(xs, zs, color='#f4b183', ec='#843c0c', lw=0.8)
    washer(ins, None)
    ins.add_patch(plt.Rectangle((-RIM_OD / 2, -4), RIM_OD, 4, fill=False, ec='#c00000', ls='--'))
    ins.set_xlim(-d['plate'] / 2 - 3, d['plate'] / 2 + 3)
    ins.set_ylim(d['z_pb'] + 2, -5)
    ins.set_aspect('equal')
    ins.tick_params(labelsize=7)
    ins.grid(alpha=0.3)
    ins.set_title('washer, plug, cylinder %g x %g, plate %g x %g (supports under the plate when printing)'
                  % (2 * d['r_boss'], d['boss_h'], d['plate'], d['plate_t']), fontsize=9)

    ax3 = fig.add_subplot(grid[1, 1], projection='3d')
    light = (-0.4, -0.6, 0.7)
    for part, rgb in ((tris, (0.61, 0.76, 0.90)), (revolve(washer_profile(d), 64), (0.55, 0.55, 0.55))):
        # Tip down, as it hangs: mirroring z flips the winding, so reverse it to keep normals out.
        flip = [[(x, y, -z) for x, y, z in reversed(t)] for t in part]
        shade = [0.35 + 0.65 * max(0.0, sum(n * l for n, l in zip(normal(*t), light))) for t in flip]
        ax3.add_collection3d(Poly3DCollection(flip, facecolors=[tuple(c * s for c in rgb) for s in shade],
                                              edgecolor='none'))
    lim = d['plate'] / 2 * 1.45
    ax3.set_xlim(-lim, lim)
    ax3.set_ylim(-lim, lim)
    ax3.set_zlim(-d['reach'] - 5, 5)
    ax3.set_box_aspect((2 * lim, 2 * lim, d['reach'] + 10))
    ax3.view_init(elev=22, azim=-60)
    ax3.set_title('print + washer, as it hangs from the master')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    a = parse()
    name = a.washer
    d = design(a, name)
    tris = mesh(d)
    plug = revolve(d['plug'])
    washer = revolve(washer_profile(d))
    if not (closed(tris) and closed(plug) and closed(washer)):
        raise SystemExit('mesh is not watertight')
    base = os.path.join(a.out, 'stir_tool_%s' % name)
    write_stl(base + '.stl', tris, 'stir tool %s print, tool frame mm' % name)
    write_stl(base + '_plug.stl', plug, 'stir tool %s plug, tool frame mm' % name)
    write_stl(base + '_with_washer.stl', tris + washer, 'stir tool %s with washer, tool frame mm' % name)
    paths = [base + '.stl', base + '_plug.stl', base + '_with_washer.stl']
    if a.preview:
        preview(a, d, tris, os.path.join(a.out, 'preview_%s.png' % name))
        paths.append(os.path.join(a.out, 'preview_%s.png' % name))
    report(a, d, paths, volume(tris), volume(plug), volume(washer))
    return 0


if __name__ == '__main__':
    sys.exit(main())
