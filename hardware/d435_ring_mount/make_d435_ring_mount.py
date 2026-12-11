#!/usr/bin/env python3
r"""Wrist D435 mount on a closed ring, for the FR5 with the Magbot tool changer (2026-12-04).

It replaces hardware/fr5_d435_mount (a 4 mm ring in the tool stack, a 90 mm wide arm, a 120 mm stalk and
a cradle that held the camera by its 1/4-20 tripod screw). The author's complaints: too bulky, and the one
big tripod screw. This one:

- a CLOSED ring, OD 80, ID 64.5, 6 thick (author's numbers; the bore corrected from 60 to 63, then 64.5, on
  2026-12-04/05), clamped between the FR5 flange and the Fairino adapter, where the 4 mm ring was. The
  author turns it to the azimuth they want and clamps it; nothing else holds it.
- one arm, 28 wide, then one stalk 10 x 28 down beside the stack, at the old stalk's distance from the
  axis (r 61..71: the only place known to clear the Fairino adapter and the red ring, which are not
  measured).
- the D435 held by its TWO M3 holes on the back face (45 apart, max insertion 3 mm, 0.4 N m: Intel
  D400 datasheet rev 023, Fig. 10-9 p.139), on a plate 5.5 thick: M3 x 8 leaves 2.5 mm in the camera.
- the camera tilted 15 deg AWAY from the tool axis (author's pick C, 2026-12-04), so the AG-95 hanging
  under the Magbot leaves most of the frame; its body centre 55 mm off the axis, its lowest point 137 mm
  from the flange face (the old one's 135.1, plus the 2 mm the ring grew), and the left IR imager (the
  depth origin) on the radial line through the axis, as in mount_ir.

Mount frame (= the STL frame, mm): origin on the tool axis at the ring's robot-side face (the flange
face); +z down the tool axis, away from the robot; +x toward the camera (the azimuth the author clamps
it at, camera_mount_deg); y = z x x. Side view, looking along -y:

        z=0 +---ring---+==== arm ====+        ring r 32.25..40, z 0..6; arm out to x 71
            |  (stack) |    z=6 ---+ |        thick part x 54..71 to z 16
                                   | |        stalk x 61..71
                                   | |
                     screws  \\    | |
                    plate 5.5 \\===+=+        plate on the camera's back, square to its optical axis
                          [  D435   ]         tilted 15 deg outward; lens down

The STL is in its print orientation as written: the ring's robot-side face (z = 0) on the bed, the stalk
up. Only the camera plate needs supports.

    python3 make_d435_ring_mount.py [--tilt 15 --rho 55 --low 137] [--screw 8] [--preview] [--out DIR]
"""
import argparse
import math
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))

# The ring (author, 2026-12-04; the bore was 60, then 63, until the author corrected it to 64.5 on 2026-12-05).
RING_OD, RING_ID, RING_T = 80.0, 64.5, 6.0

# Intel RealSense D400 series datasheet, rev 023 (Mar 2026), and Intel's D435 STEP for what it does not
# dimension. Body: Table 3-52 p.67. M3 pitch, depth, torque: Fig. 10-9 p.139. Left imager: Table 4-20
# p.91 ("From Centerline of 1/4-20 To Left Imager 17.5"), RGB 15 further (Fig. 4-7). Depth origin 4.2 mm
# behind the front cover glass: Table 4-17 p.89. Hole positions (+-22.5 about the body centre, at
# mid-height of the back face): Intel's STEP, not printed in the datasheet.
CAM_W, CAM_H, CAM_D = 90.0, 25.0, 25.0
HOLE_PITCH = 45.0
MAX_INSERT = 3.0
TORQUE_NM = 0.4
LEFT_IR = 17.5
RGB = 32.5
GLASS_TO_ORIGIN = 4.2
HFOV, VFOV = 87.0, 58.0          # depth / IR field of view, nominal

# Placement (author's choice C, 2026-12-04).
TILT = 15.0          # deg, optical axis leaned away from the tool axis
RHO = 55.0           # body centre from the tool axis; 50 was asked, 55 keeps the tilted body's inner top
                     # corner where the old camera was (39.7 from the axis)
LOW = 137.0          # body's lowest point below the flange face

# Structure.
WIDTH = 28.0         # arm and stalk, across (y), centred on the camera body
STALK_R = (61.0, 71.0)   # the old stalk's inner face, proven clear of the stack at 270 deg
THICK_X, THICK_Z = 54.0, 16.0    # arm deepened to z 16 from x 54 out: inside the old arm's ramp
SCREW_L = 8.0        # M3 x 8 pan head (GREATBOLT set) or socket head
ENGAGE = 2.5         # into the camera; the datasheet allows 3
HOLE_D = 3.4         # M3 clearance
EDGE = 6.0           # hole centre to plate edge (pan head 5.6 across)
RING_SEG = 180
HOLE_SEG = 32

# Where the tools really hang (2026-12-04), from the taught dock poses (FK of tool_rack.yaml) and the racks
# as designed: the stir rod's washer face (= the master's magnet face) is 100.5 below the flange face, the
# AG-95's plate underside 100.9, both with the old 4 mm ring. The robot model's 170.8 mm stack is ~60 too
# long. With this 6 mm ring:
MASTER_FACE = 102.5  # magnet face below the flange face
AG95_Z0 = 114.9      # AG-95 mesh origin: plate underside 102.9 + its 12 mm waist (hardware/ag95_rack)
FORKS = (102.9, 117.7)   # AG-95 rack fork top .. its ribs' bottom, docked; the stir fork is 114.5 .. 126.5

PETG = 1.27          # g/cm3
CAMERA_G = 75.0      # datasheet Table 3-52


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tilt', type=float, default=TILT, help='deg away from the tool axis (negative: toward it)')
    p.add_argument('--rho', type=float, default=RHO, help='camera body centre from the tool axis [mm]')
    p.add_argument('--low', type=float, default=LOW, help="camera body's lowest point below the flange face [mm]")
    p.add_argument('--screw', type=float, default=SCREW_L, help='M3 screw length under the head [mm]')
    p.add_argument('--engage', type=float, default=ENGAGE, help='thread into the camera [mm], <= 3')
    p.add_argument('--stalk-r', type=float, default=STALK_R[0], help="stalk's inner face from the axis [mm]")
    p.add_argument('--preview', action='store_true', help='write the preview PNGs (matplotlib)')
    p.add_argument('--out', default=HERE)
    return p.parse_args(argv)


# ---------------------------------------------------------------- small vector helpers
def add(*vs):
    return tuple(sum(c) for c in zip(*vs))


def mul(s, v):
    return tuple(s * c for c in v)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(v):
    m = math.sqrt(dot(v, v))
    return tuple(c / m for c in v)


# ---------------------------------------------------------------- design
def design(a):
    if not 0.0 < a.engage <= MAX_INSERT:
        raise SystemExit('engage %.2f: the D435 takes at most %g mm of screw' % (a.engage, MAX_INSERT))
    t = math.radians(a.tilt)
    D = (math.sin(t), 0.0, math.cos(t))            # optical axis (out of the lens)
    Hh = (math.cos(t), 0.0, -math.sin(t))          # across the body's 25 mm height, outward
    Y = (0.0, 1.0, 0.0)                            # along the body's 90 mm width
    yc = -LEFT_IR                                  # body centre; the left imager on y = 0, RGB toward +y
    corners0 = [add(mul(sd * CAM_D / 2, D), mul(sh * CAM_H / 2, Hh), mul(sw * CAM_W / 2, Y))
                for sd in (-1, 1) for sh in (-1, 1) for sw in (-1, 1)]
    cz = a.low - max(c[2] for c in corners0)
    C = (a.rho, yc, cz)
    body = [add(C, c) for c in corners0]
    T = a.screw - a.engage                          # plate under the screw heads
    # plate frame: P(u, v, s) = O + u Hh + v Y + s D, s = 0 its outer face, s = T on the camera's back
    O = add(C, mul(-(CAM_D / 2 + T), D))
    O = (O[0], 0.0, O[2])
    s0, s1 = a.stalk_r, STALK_R[1] if a.stalk_r < STALK_R[1] - 4 else a.stalk_r + 10.0
    u_of_x = lambda x: (x - O[0]) / math.cos(t)
    U0, U1, u61 = -EDGE, u_of_x(s1), u_of_x(s0)
    holes_v = (yc - HOLE_PITCH / 2, yc + HOLE_PITCH / 2)
    V0, V1 = holes_v[0] - EDGE, holes_v[1] + EDGE
    Y0, Y1 = yc - WIDTH / 2, yc + WIDTH / 2
    head_r = 2.8
    if not (V0 < Y0 and Y1 < V1):
        raise SystemExit('the stalk is wider than the plate')
    if min(Y0 - holes_v[0], holes_v[1] - Y1) < head_r + 1.0 and u61 < head_r + 1.0:
        raise SystemExit('a screw head is under the stalk')
    if u61 <= head_r + 1.0 and False:
        pass
    R, r = RING_OD / 2, RING_ID / 2
    if math.hypot(THICK_X, 0) <= R or THICK_X >= s0:
        raise SystemExit('the thick arm must start past the ring and before the stalk')
    d = dict(t=t, D=D, H=Hh, Y=Y, yc=yc, C=C, body=body, T=T, O=O, s0=s0, s1=s1, U0=U0, U1=U1, u61=u61,
             V0=V0, V1=V1, Y0=Y0, Y1=Y1, holes_v=holes_v, R=R, r=r, head_r=head_r)
    d['P'] = lambda u, v, s=0.0: add(O, mul(u, Hh), mul(v, Y), mul(s, D))
    d['eye'] = add(C, mul(CAM_D / 2 - GLASS_TO_ORIGIN, D), mul(-yc, Y))      # depth origin, on y = 0
    d['zb'] = (d['P'](u61, 0)[2], d['P'](U1, 0)[2])                           # stalk foot at x s0, s1
    return d


# ---------------------------------------------------------------- triangulation
def _area2(pts):
    return sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
               for i in range(len(pts)))


def _in_tri(p, a, b, c, eps=1e-9):
    def s(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return s(a, b, p) >= -eps and s(b, c, p) >= -eps and s(c, a, p) >= -eps


def ear_clip(pts):
    """Triangles (index triples) of a CCW polygon; bridged holes (duplicated vertices) allowed."""
    idx = list(range(len(pts)))
    out = []
    while len(idx) > 3:
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) <= 1e-10:
                continue
            if any(_in_tri(pts[j], a, b, c) for j in idx
                   if j not in (i0, i1, i2) and pts[j] not in (a, b, c)):
                continue
            out.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            raise RuntimeError('ear clipping stuck with %d vertices left' % n)
    out.append(tuple(idx))
    return out


class Mesh:
    def __init__(self):
        self.verts, self.index, self.tris = [], {}, []

    def vid(self, p):
        key = tuple(round(c, 7) for c in p)
        if key not in self.index:
            self.index[key] = len(self.verts)
            self.verts.append(key)
        return self.index[key]

    def face(self, pts, normal):
        """A planar polygon (3D points, any winding) facing `normal`, triangulated."""
        n = unit(normal)
        e1 = unit(cross(n, (1.0, 0.0, 0.0)) if abs(n[0]) < 0.9 else cross(n, (0.0, 1.0, 0.0)))
        e2 = cross(n, e1)
        uv = [(round(dot(p, e1), 9), round(dot(p, e2), 9)) for p in pts]
        # e1, e2, n right-handed: CCW in (e1, e2) faces n
        if _area2(uv) < 0:
            pts, uv = pts[::-1], uv[::-1]
        for i, j, k in ear_clip(uv):
            self.tris.append((self.vid(pts[i]), self.vid(pts[j]), self.vid(pts[k])))

    def closed(self):
        edges = {}
        for t in self.tris:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edges[e] = edges.get(e, 0) + 1
        return all(c == 1 and edges.get((b, a)) == 1 for (a, b), c in edges.items())

    def volume(self):
        v = 0.0
        for i, j, k in self.tris:
            a, b, c = self.verts[i], self.verts[j], self.verts[k]
            v += dot(a, cross(b, c))
        return v / 6.0

    def write_stl(self, path, label):
        with open(path, 'wb') as f:
            f.write(label.encode()[:80].ljust(80, b' '))
            f.write(struct.pack('<I', len(self.tris)))
            for i, j, k in self.tris:
                a, b, c = self.verts[i], self.verts[j], self.verts[k]
                nrm = cross(tuple(q - p for p, q in zip(a, b)), tuple(q - p for p, q in zip(a, c)))
                m = math.sqrt(dot(nrm, nrm)) or 1.0
                f.write(struct.pack('<12fH', *(x / m for x in nrm), *a, *b, *c, 0))


def build(d):
    m = Mesh()
    R, r, Y0, Y1 = d['R'], d['r'], d['Y0'], d['Y1']
    s0, s1, T, P = d['s0'], d['s1'], d['T'], d['P']
    U0, U1, u61, V0, V1 = d['U0'], d['U1'], d['u61'], d['V0'], d['V1']

    # ring samples: A1 (y = Y1) CCW round the outside to A0 (y = Y0), then A0 -> A1 under the arm
    th0, th1 = math.atan2(Y0, math.sqrt(R * R - Y0 * Y0)), math.atan2(Y1, math.sqrt(R * R - Y1 * Y1))
    span_out = 2 * math.pi - (th1 - th0)
    n_out = max(8, math.ceil(span_out / (2 * math.pi / RING_SEG)))
    n_in = max(2, math.ceil((th1 - th0) / (2 * math.pi / RING_SEG)))
    ang = [th1 + span_out * k / n_out for k in range(n_out)] + [th0 + (th1 - th0) * k / n_in for k in range(n_in)]
    n = len(ang)
    out2 = [(R * math.cos(q), R * math.sin(q)) for q in ang]
    in2 = [(r * math.cos(q), r * math.sin(q)) for q in ang]
    A1, A0 = out2[0], out2[n_out]
    up, down = (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)
    z1 = RING_T
    for i in range(n):
        j = (i + 1) % n
        m.face([(*in2[i], 0.0), (*in2[j], 0.0), (*out2[j], 0.0), (*out2[i], 0.0)], up)
        m.face([(*in2[i], z1), (*in2[j], z1), (*out2[j], z1), (*out2[i], z1)], down)
        rad = unit((out2[i][0] + out2[j][0], out2[i][1] + out2[j][1], 0.0))
        m.face([(*in2[i], 0.0), (*in2[j], 0.0), (*in2[j], z1), (*in2[i], z1)], mul(-1, rad))
        if i < n_out:
            m.face([(*out2[i], 0.0), (*out2[j], 0.0), (*out2[j], z1), (*out2[i], z1)], rad)
    arc_back = [out2[k] for k in range(n - 1, n_out, -1)]          # A1 -> A0 the short way, inside
    m.face([(*A0, 0.0), (s1, Y0, 0.0), (s1, Y1, 0.0), (*A1, 0.0)] + [(*q, 0.0) for q in arc_back], up)
    m.face([(*A0, z1), (THICK_X, Y0, z1), (THICK_X, Y1, z1), (*A1, z1)] + [(*q, z1) for q in arc_back], down)
    m.face([(THICK_X, Y0, THICK_Z), (s0, Y0, THICK_Z), (s0, Y1, THICK_Z), (THICK_X, Y1, THICK_Z)], down)

    F0, F1 = P(u61, Y0), P(U1, Y0)              # the stalk's foot on the plate
    G0, G1 = P(u61, Y1), P(U1, Y1)
    for (Ay, yy, foot0, foot1, sgn) in ((A0, Y0, F0, F1, -1.0), (A1, Y1, G0, G1, 1.0)):
        m.face([(Ay[0], yy, 0.0), (s1, yy, 0.0), foot1, foot0, (s0, yy, THICK_Z), (THICK_X, yy, THICK_Z),
                (THICK_X, yy, z1), (Ay[0], yy, z1)], (0.0, sgn, 0.0))
    m.face([(s1, Y0, 0.0), (s1, Y1, 0.0), G1, F1], (1.0, 0.0, 0.0))
    m.face([(THICK_X, Y0, z1), (THICK_X, Y1, z1), (THICK_X, Y1, THICK_Z), (THICK_X, Y0, THICK_Z)], (-1.0, 0.0, 0.0))
    m.face([(s0, Y0, THICK_Z), (s0, Y1, THICK_Z), G0, F0], (-1.0, 0.0, 0.0))

    # the plate, with its two holes bridged to the U0 edge
    hr = HOLE_D / 2
    hole_uv = []
    for v in d['holes_v']:
        hole_uv.append([(hr * math.cos(math.pi - 2 * math.pi * k / HOLE_SEG),
                         v + hr * math.sin(math.pi - 2 * math.pi * k / HOLE_SEG)) for k in range(HOLE_SEG)])

    def loop(notch, s):
        pts = [(U0, V0), (U1, V0)]
        pts += [(U1, Y0), (u61, Y0), (u61, Y1), (U1, Y1)] if notch else []
        pts += [(U1, V1), (U0, V1)]
        for v, h in sorted(zip(d['holes_v'], hole_uv), key=lambda q: -q[0]):    # down the U0 edge
            pts += [(U0, v)] + h + [h[0], (U0, v)]
        return [P(u, v, s) for u, v in pts]

    D_ = d['D']
    m.face(loop(True, 0.0), mul(-1, D_))
    m.face(loop(False, T), D_)
    vs = sorted(d['holes_v'])
    m.face([P(U0, V0, 0)] + [P(U0, v, 0) for v in vs] + [P(U0, V1, 0), P(U0, V1, T)]
           + [P(U0, v, T) for v in vs[::-1]] + [P(U0, V0, T)], mul(-1, d['H']))
    m.face([P(U1, V0, 0), F1, G1, P(U1, V1, 0), P(U1, V1, T), P(U1, V0, T)], d['H'])
    m.face([P(U0, V0, 0), P(U1, V0, 0), P(U1, V0, T), P(U0, V0, T)], (0.0, -1.0, 0.0))
    m.face([P(U0, V1, 0), P(U1, V1, 0), P(U1, V1, T), P(U0, V1, T)], (0.0, 1.0, 0.0))
    for v, h in zip(d['holes_v'], hole_uv):
        for k in range(HOLE_SEG):
            p, q = h[k], h[(k + 1) % HOLE_SEG]
            cu, cv = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - v
            inward = unit(add(mul(-cu, d['H']), mul(-cv, d['Y'])))
            m.face([P(*p, 0), P(*q, 0), P(*q, T), P(*p, T)], inward)
    return m


# ---------------------------------------------------------------- what the parent session needs
def camera_frames(d):
    """camera_link (= depth origin; x out of the lens, y toward the RGB end, z up) and the optical frame."""
    D_, H_, Y_ = d['D'], d['H'], d['Y']
    link = (D_, Y_, mul(-1, H_))                    # columns x, y, z in the mount frame
    optical = (mul(-1, Y_), H_, D_)                 # x right, y down, z forward
    return d['eye'], link, optical


def rpy(cols):
    """Roll-pitch-yaw (URDF convention) of the rotation whose columns are `cols`."""
    Rm = [[cols[j][i] for j in range(3)] for i in range(3)]
    pitch = math.asin(max(-1.0, min(1.0, -Rm[2][0])))
    roll = math.atan2(Rm[2][1], Rm[2][2])
    yaw = math.atan2(Rm[1][0], Rm[0][0])
    return roll, pitch, yaw


def boxes(d, margin=2.0):
    """Axis-aligned boxes in the mount frame [mm], `margin` larger all round: arm, stalk, camera+plate.

    The ring itself (r <= 40, z 0..6) is left out, as the old mount's was: it is inside the tool
    changer's cylinder in both robot models.
    """
    def bb(pts):
        lo = tuple(min(p[i] for p in pts) - margin for i in range(3))
        hi = tuple(max(p[i] for p in pts) + margin for i in range(3))
        return lo, hi
    Y0, Y1, s0, s1, P, T = d['Y0'], d['Y1'], d['s0'], d['s1'], d['P'], d['T']
    arm = [(d['R'], Y0, 0.0), (s1, Y1, THICK_Z)]
    stalk = [(s0, Y0, THICK_Z), (s1, Y1, max(d['zb']))]
    plate = [P(u, v, s) for u in (d['U0'], d['U1']) for v in (d['V0'], d['V1']) for s in (0.0, T)]
    heads = [P(su * d['head_r'], v + sv * d['head_r'], -2.4) for v in d['holes_v'] for su in (-1, 1) for sv in (-1, 1)]
    return [('arm', bb(arm)), ('stalk', bb(stalk)), ('camera+plate', bb(d['body'] + plate + heads))]


def report(a, d, m, path):
    pr = print
    vol = m.volume()
    eye, link, opt = camera_frames(d)
    pr('== D435 ring mount: ring OD %g / ID %g x %g; camera %g deg %s, body centre %.1f from the axis'
       % (RING_OD, RING_ID, RING_T, abs(a.tilt), 'outward' if a.tilt >= 0 else 'inward', a.rho))
    zs, xs = sorted(p[2] for p in d['body']), sorted(p[0] for p in d['body'])
    pr('   camera body z %.1f .. %.1f below the flange face, x %.1f .. %.1f from the axis, y %.1f .. %.1f'
       % (zs[0], zs[-1], xs[0], xs[-1], min(p[1] for p in d['body']), max(p[1] for p in d['body'])))
    pr('   arm x %.1f..%g (z 0..%g, to z %g from x %g); stalk x %g..%g, y %.1f..%.1f, foot z %.1f..%.1f'
       % (d['R'], d['s1'], RING_T, THICK_Z, THICK_X, d['s0'], d['s1'], d['Y0'], d['Y1'], *sorted(d['zb'])))
    pr('   plate %.1f thick; M3 x %g -> %.1f mm into the camera (max %g), %g N m; holes at y %.1f and %.1f'
       % (d['T'], a.screw, a.engage, MAX_INSERT, TORQUE_NM, *d['holes_v']))
    pin = d['P'](d['U0'], d['V0'])
    pr("   plate's inner top edge: %.1f from the axis, z %.1f" % (pin[0], d['P'](d['U0'], 0)[2]))
    pr('   material %.1f cm3 (%.0f g PETG solid); with the camera about %.0f g' %
       (vol / 1000, vol / 1000 * PETG, vol / 1000 * PETG + CAMERA_G))
    pr('   mesh closed: %s, %d triangles; %s' % (m.closed(), len(m.tris), os.path.relpath(path)))
    pr('   depth origin (left IR) in the mount frame [m]: %.4f %.4f %.4f' % tuple(c / 1000 for c in eye))
    r_, p_, y_ = rpy(link)
    pr('     camera_link   rpy %.4f %.4f %.4f   (x out of the lens, y toward RGB, z up)' % (r_, p_, y_))
    r_, p_, y_ = rpy(opt)
    pr('     optical frame rpy %.4f %.4f %.4f   (z out of the lens, x right, y down)' % (r_, p_, y_))
    pr('   boxes, mount frame [m], 2 mm all round (like CAMERA_MOUNT_BOXES):')
    for name, (lo, hi) in boxes(d):
        pr('     ((%.3f, %.3f, %.3f), (%.3f, %.3f, %.3f)),   # %s'
           % (*(c / 1000 for c in lo), *(c / 1000 for c in hi), name))
    return vol


# ---------------------------------------------------------------- previews
def preview(a, d, m, path_mount, path_view):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Polygon, Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', size=10)
    fb = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=11.5)
    ft = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=14)
    part, cam, stack = '#e8a64c', '#3d4b5c', '#9aa3ad'

    fig = plt.figure(figsize=(16, 8.6))
    fig.suptitle('손목 D435 링 마운트 (링 %g/%g × %g, 카메라 바깥 %g°, 축에서 %g)   단위 mm, 플랜지면 기준'
                 % (RING_OD, RING_ID, RING_T, a.tilt, a.rho), fontproperties=ft)
    s = fig.add_subplot(1, 3, 1)
    t = fig.add_subplot(1, 3, 2)
    v3 = fig.add_subplot(1, 3, 3, projection='3d')

    # --- side view (x, z), looking along -y
    zg = AG95_Z0
    s.add_patch(Rectangle((-31.5, -14), 63, 14, fc='#e9ecef', ec='#888'))
    s.text(0, -7, 'FR5 플랜지', ha='center', va='center', fontproperties=fp)
    s.add_patch(Rectangle((-34, RING_T), 68, MASTER_FACE - RING_T, fc='none', ec=stack, ls='--', lw=1.2))
    s.text(0, 55, 'Fairino 어댑터\n빨간 링\nMagbot\n(지름 재지 않음,\n반경 34로 그림)', ha='center',
           va='center', fontproperties=fp, color='#666')
    s.add_patch(Rectangle((-33.5, zg - 3.5), 67, 138, fc='#d0d3d6', ec='#888'))
    s.text(0, zg + 50, 'AG-95\n(티칭 자세로 계산한\n실제 높이)', ha='center', fontproperties=fp, color='#444')
    s.add_patch(Rectangle((-62, FORKS[0]), 174, FORKS[1] - FORKS[0], fc='#c00000', ec='none', alpha=0.12))
    s.text(-60, FORKS[1] + 1, '거치할 때 AG-95 포크 높이', color='#c00000', fontproperties=fp, va='top')
    sec = [(-d['R'], 0), (d['s1'], 0), (d['s1'], d['zb'][1]), (d['s0'], d['zb'][0]), (d['s0'], THICK_Z),
           (THICK_X, THICK_Z), (THICK_X, RING_T), (-d['R'], RING_T)]
    s.add_patch(Polygon(sec, closed=True, fc=part, ec='#8a5a10'))
    s.add_patch(Rectangle((-d['r'], 0), 2 * d['r'], RING_T, fc='white', ec='#8a5a10'))
    P, U0, U1, T = d['P'], d['U0'], d['U1'], d['T']
    plate = [P(U0, 0, 0), P(U1, 0, 0), P(U1, 0, T), P(U0, 0, T)]
    s.add_patch(Polygon([(p[0], p[2]) for p in plate], closed=True, fc=part, ec='#8a5a10'))
    C, D_, H_ = d['C'], d['D'], d['H']
    bodyxz = [add(C, mul(sd * 12.5, D_), mul(sh * 12.5, H_)) for sd, sh in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    s.add_patch(Polygon([(p[0], p[2]) for p in bodyxz], closed=True, fc=cam, ec='k'))
    s.text(C[0], C[2], 'D435', color='white', ha='center', va='center', fontproperties=fb, rotation=-a.tilt)
    eye = d['eye']
    for ang in (-VFOV / 2, 0, VFOV / 2):
        q = math.radians(a.tilt + ang)
        L = 170 if ang == 0 else 150
        s.plot([eye[0], eye[0] + L * math.sin(q)], [eye[2], eye[2] + L * math.cos(q)], color='#3060c0',
               lw=1.6 if ang == 0 else 0.8, ls='-' if ang == 0 else ':')
    sc = P(0, 0, -2.4)
    s.plot([sc[0], P(0, 0, T + 2.5)[0]], [sc[2], P(0, 0, T + 2.5)[2]], color='#c00000', lw=2.2)
    s.text(sc[0] - 3, sc[2] - 3, 'M3×%g' % a.screw, color='#c00000', ha='right', fontproperties=fb)
    s.axhline(a.low, color='#c00000', lw=0.8, ls='--')
    s.text(-60, a.low - 1.5, '카메라 최저점 %g' % a.low, color='#c00000', fontproperties=fp, va='bottom')
    old = [((48, -47, -2), (74, 47, 12)), ((59, -42, 8), (74, 37, 107)), ((34, -69, 103), (74, 34, 138))]
    for lo, hi in old:
        s.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fc='none', ec='#7030a0', ls=':', lw=1))
    s.text(76, 20, '보라 점선:\n예전 마운트\n충돌 상자', color='#7030a0', fontproperties=fp, va='top')
    s.set_xlim(-62, 112)
    s.set_ylim(zg + 60, -22)
    s.set_aspect('equal')
    s.set_title('옆에서 (y 방향으로 봄), 아래가 툴 쪽', fontproperties=fb)
    s.set_xlabel('x: 카메라 쪽 [mm]', fontproperties=fp)
    s.set_ylabel('z: 플랜지면에서 아래로 [mm]', fontproperties=fp)

    # --- top view (x, y), looking down the tool axis from the robot
    import numpy as np
    th = np.linspace(0, 2 * np.pi, 200)
    t.fill(d['R'] * np.cos(th), d['R'] * np.sin(th), fc=part, ec='#8a5a10')
    t.fill(d['r'] * np.cos(th), d['r'] * np.sin(th), fc='white', ec='#8a5a10')
    t.add_patch(Rectangle((d['R'] - 3, d['Y0']), d['s1'] - d['R'] + 3, d['Y1'] - d['Y0'], fc=part, ec='#8a5a10'))
    t.plot(34 * np.cos(th), 34 * np.sin(th), color=stack, ls='--')
    pl = [P(U0, d['V0']), P(U1, d['V0']), P(U1, d['V1']), P(U0, d['V1'])]
    t.add_patch(Polygon([(p[0], p[1]) for p in pl], closed=True, fc=part, ec='#8a5a10', alpha=0.8))
    for v in d['holes_v']:
        hp = P(0, v)
        t.plot([hp[0]], [hp[1]], 'o', ms=6, mfc='white', mec='#c00000', mew=1.5)
    bxy = [add(C, mul(sh * 12.5, H_), mul(sw * 45, d['Y'])) for sh, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    t.add_patch(Polygon([(p[0], p[1]) for p in bxy], closed=True, fc=cam, ec='k', alpha=0.55))
    for name, yy in (('IR 왼쪽 (depth 원점)', 0.0), ('RGB', d['yc'] + RGB), ('IR 오른쪽', d['yc'] - RGB)):
        t.plot([eye[0]], [yy], 's', color='#3060c0' if yy == 0 else '#7aa0d0', ms=7)
        t.text(eye[0] + 14, yy, name, fontproperties=fp, va='center', color='#3060c0')
    t.axhline(0, color='#3060c0', lw=0.8, ls=':')
    t.text(-58, 2, '마운트 방위선 (camera_mount_deg)', color='#3060c0', fontproperties=fp)
    t.set_xlim(-62, 125)
    t.set_ylim(-75, 50)
    t.set_aspect('equal')
    t.set_title('위에서 (로봇 쪽에서 툴 축을 따라 봄)', fontproperties=fb)
    t.set_xlabel('x [mm]', fontproperties=fp)
    t.set_ylabel('y [mm]', fontproperties=fp)

    # --- 3D
    V = m.verts
    light = unit((-0.4, -0.6, -0.7))

    def shaded(polys, rgb):
        cols = []
        for p in polys:
            nrm = cross(tuple(q - r_ for r_, q in zip(p[0], p[1])), tuple(q - r_ for r_, q in zip(p[0], p[2])))
            k = 0.45 + 0.55 * abs(dot(unit(nrm), light)) if dot(nrm, nrm) > 0 else 0.45
            cols.append(tuple(min(1.0, c * k) for c in rgb))
        return cols
    tri = [[V[i], V[j], V[k]] for i, j, k in m.tris]
    v3.add_collection3d(Poly3DCollection(tri, facecolors=shaded(tri, (0.91, 0.65, 0.30)), edgecolor='none'))
    bc = d['body']
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    quads = [[bc[i] for i in f] for f in faces]
    v3.add_collection3d(Poly3DCollection(quads, facecolors=shaded(quads, (0.30, 0.37, 0.45)), edgecolor='k',
                                         linewidths=0.4))
    v3.set_xlim(-45, 95)
    v3.set_ylim(-70, 70)
    v3.set_zlim(150, 10)
    v3.set_box_aspect((140, 140, 140))
    v3.view_init(elev=22, azim=-60)
    v3.set_title('출력물 + 카메라', fontproperties=fb)
    fig.tight_layout()
    fig.savefig(path_mount, dpi=100)
    plt.close(fig)

    view_png(a, d, path_view)


def view_png(a, d, path):
    """Predicted IR frame with the AG-95 under the Magbot (meshes from cho_description_fr5)."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    mesh_dir = os.path.expanduser('~/ros2_ws/src/cho_robot_project/cho_description/cho_description_fr5/meshes/ag95/visual/')
    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc', size=10.5)
    fb = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', size=13)

    def stl(p):
        b = open(p, 'rb').read()
        n = struct.unpack('<I', b[80:84])[0]
        arr = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
        return arr['v'].reshape(-1, 3, 3).astype(float)

    zg = AG95_Z0

    def to_mount(tris, deg):
        # AG-95 frame = tool_tcp (jaws along x); mount frame = tool_tcp turned by camera_mount_deg
        q = math.radians(deg)
        c, s_ = math.cos(q), math.sin(q)
        out = np.empty_like(tris)
        out[..., 0] = c * tris[..., 0] + s_ * tris[..., 1]
        out[..., 1] = -s_ * tris[..., 0] + c * tris[..., 1]
        out[..., 2] = tris[..., 2] + zg
        return out

    def box(lo, hi):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        Pp = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1],
                       [x1, y1, z1], [x0, y1, z1]], float)
        return [Pp[list(f)] for f in [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]]

    body = [t for t in to_mount(np.concatenate([stl(mesh_dir + 'base_link.stl'), stl(mesh_dir + 'gripper_body.stl')]), 270)]
    jaws = [to_mount(f[None], 270)[0] for f in box((-84.1, -25.4, 90.4), (84.1, 25.4, 200.8))]
    a_ = np.linspace(0, 2 * math.pi, 49)
    stackc = [np.array([[34 * math.cos(a_[i]), 34 * math.sin(a_[i]), RING_T], [34 * math.cos(a_[i + 1]), 34 * math.sin(a_[i + 1]), RING_T],
                        [34 * math.cos(a_[i + 1]), 34 * math.sin(a_[i + 1]), MASTER_FACE],
                        [34 * math.cos(a_[i]), 34 * math.sin(a_[i]), MASTER_FACE]])
              for i in range(48)]
    eye = np.array(d['eye'])
    Dd, Hh, Yy = np.array(d['D']), np.array(d['H']), np.array(d['Y'])
    right, down = -Yy, Hh                     # optical x, y

    def project(polys, near=1.0):
        res = []
        for Pp in polys:
            Q = np.asarray(Pp) - eye
            sv = Q @ Dd
            pts = []
            for i in range(len(Q)):
                A, B, sa, sb = Q[i], Q[(i + 1) % len(Q)], sv[i], sv[(i + 1) % len(Q)]
                if sa >= near:
                    pts.append(A)
                if (sa >= near) != (sb >= near):
                    pts.append(A + (near - sa) / (sb - sa) * (B - A))
            if len(pts) >= 3:
                pts = np.array(pts)
                z = pts @ Dd
                res.append(np.stack([(pts @ right) / z, (pts @ down) / z], 1))
        return res

    tu, tv = math.tan(math.radians(HFOV / 2)), math.tan(math.radians(VFOV / 2))

    def covered(polys):
        f = plt.figure(figsize=(8.48, 4.8), dpi=100)
        ax = f.add_axes([0, 0, 1, 1])
        ax.set_xlim(-tu, tu)
        ax.set_ylim(tv, -tv)
        ax.axis('off')
        ax.add_collection(PolyCollection(project(polys), facecolors='k', edgecolors='k', antialiased=False, linewidths=0))
        f.canvas.draw()
        img = np.asarray(f.canvas.buffer_rgba())[..., 0] < 128
        plt.close(f)
        return img

    cb, cj = covered(body + stackc), covered(jaws)
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.set_xlim(-tu, tu)
    ax.set_ylim(tv, -tv)
    ax.set_aspect('equal')
    ax.add_patch(Rectangle((-tu, -tv), 2 * tu, 2 * tv, fc='#eef3f8', ec='#333'))
    for polys, fc, al in ((jaws, '#e8a64c', 0.45), (stackc, '#9aa3ad', 1.0), (body, '#2b2b2b', 1.0)):
        ax.add_collection(PolyCollection(project(polys), facecolors=fc, edgecolors='none', alpha=al))
    for zt, mk in ((zg + 200.8, 'x'), (zg + 300.8, '+')):
        q = np.array([0, 0, zt]) - eye
        ax.plot([(q @ right) / (q @ Dd)], [(q @ down) / (q @ Dd)], mk, color='#c00000', ms=12, mew=2)
    ax.set_xticks([])
    ax.set_yticks([])
    off = d['eye'][0] + 300 * math.tan(math.radians(a.tilt))
    ax.set_title('예상 IR 화면 (87°×58°), AG-95를 단 상태. 가려짐: 몸통 %.0f %%, 조가 지나갈 수 있는 범위까지 %.0f %%'
                 % (100 * cb.mean(), 100 * (cb | cj).mean()), fontproperties=fb)
    ax.text(-tu + 0.03, tv - 0.04,
            '위쪽 = 툴 축 쪽. 카메라에서 300 mm 아래에서 화면 중심은 툴 축에서 %.0f mm.\n'
            '검정: AG-95 몸통 · 회색: Magbot(반경 34로 가정) · 주황: 조의 전 행정 범위 · 빨강 ×: 툴 축의 조 끝, +: 그 100 mm 아래\n'
            'AG-95는 티칭한 거치 자세로 계산한 실제 높이(메시 원점이 플랜지 아래 %.0f), 손가락 축은 카메라 방위와 수직' % (off, AG95_Z0),
            fontproperties=fp, va='bottom', bbox=dict(fc='white', ec='none', alpha=0.85))
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return cb.mean(), (cb | cj).mean()


def main():
    a = parse()
    d = design(a)
    m = build(d)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'd435_ring_mount.stl')
    if not m.closed():
        raise SystemExit('mesh not closed')
    m.write_stl(path, 'D435 ring mount, mount frame = print pose, mm')
    report(a, d, m, path)
    if a.preview:
        pm, pv = os.path.join(a.out, 'preview_ring_mount.png'), os.path.join(a.out, 'preview_view.png')
        preview(a, d, m, pm, pv)
        print('   previews: %s, %s' % (os.path.relpath(pm), os.path.relpath(pv)))


if __name__ == '__main__':
    main()
