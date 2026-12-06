#!/usr/bin/env python3
"""AG-95 rack for the Magbot TCV1: an inverted-L post on a table-edge clamp; the gripper hangs by its waist.

    python3 make_ag95_rack.py --preview                                       # placeholders
    python3 make_ag95_rack.py --waist-h 11.2 --plate 76 --plate-t 4 --preview # measured

Layout (the author's sketch, 2026-12-02), seen from the side:
- A C-clamp grips the robot's +x table edge.
- A foot runs out from the clamp beyond the edge, and a post rises from the foot's outer end.
- At the post's top, a beam comes back toward the table, i.e. toward the robot. Its end is the fork.

The gripper hangs jaws down under the fork, high enough that its closed jaw tips clear the table
top by TIP_CLEAR. The rack is printed in two parts:
- base: the clamp, the foot and the lower post;
- column: the upper post and the beam with the fork.
The two bolt together with M3 screws. The holes are on a 20 mm pitch, so the fork can be set one
or two steps higher.

The underside of the slave's square plate rests on the fork. The waist (the ~30 mm cylinder
between the plate and the AG-95's disc) sits in a U-slot: a half-circle around the waist on the
post side, with parallel walls out to the beam's end. Two low stops at the opening keep it in.

Pick up (undock):
1. The empty master comes straight down onto the slave and locks.
2. It rises by LIFT, so the plate clears the stops.
3. It slides by SLIDE toward the robot (-x), out of the slot and over the table edge.
4. It rises RISE straight up, clear of the beam, before MoveIt (which has no rack model) takes over.
Put back (dock) is the reverse. After the release pulse the empty master goes straight up.
The loaded tool can never leave vertically, because the AG-95's disc is under the fork.

Rack frame (mm):
- Origin: on the table's top edge (where the top meets the edge face), level with the gripper
  axis along the edge.
- Axes: +x points out of the table, perpendicular to the edge; +z points up; +y = z × x. On the
  robot's +x edge these are the base_link axes.
- The gripper axis is at (X_AXIS, 0); the plate's underside is at z = Z_SEAT.

The geometry is exact and needs no dependencies (matplotlib only for --preview).
- Every feature is an axis-aligned box, except the slot's half-circle (ARC_SEG chords).
- The solid is built as prisms: z-slabs over a planar subdivision of x-y. That subdivision is the
  box-face grid, refined so that each chord of the circle is the diagonal of exactly one grid cell.
- The mesh is therefore watertight by construction, and this is checked before anything is written.

Writes:
- ag95_rack_base.stl, ag95_rack_column.stl: the parts in their print orientation, bed face at
  z = 0, no supports.
- ag95_rack_assembled.stl: both parts at the nominal height, in the rack frame, for the planning
  scene.
- preview.png, with --preview.

On 2026-12-02 the author measured the waist, the plate, the disc and the table, and confirmed the space under the table edge is clear. The signal block's
underside is level with the plate's. Values marked MODEL come from the core description.

The base, 2026-12-05. On the real cell a dock came in low, the column broke and the base bent so it no
longer fit. The author asked for the C-clamp to be made like the stir rack's (hardware/stir_tool): its
two jaws were already the same length (JAW, both), so what changed is what the stir rack's clamp does
differently, plus the base's two thinnest load paths:
- no key under the top jaw (the 12-03 key, --key-depth 6.5) and a jaw gap of table + 1.0, not + 1.5:
  the clamp goes straight onto the edge, as the stir rack's does;
- the spine below the foot, the C's corner, is NECK_T thick (outward, outside the table), not SPINE;
- a block on the foot under the column (POST_BLOCK), so the post's root is the column's and the base's
  thickness together, not the base's STUB_T alone; the column at its nominal height rests on it.
The fork, the column and its bolt rows are where they were. `--slack 1.5 --key-depth 6.5 --neck 10
--no-post-block` gives the 12-03 base byte for byte.
"""
import argparse
import math
import os
import struct
import sys

# --- table (author) ------------------------------------------------------------------------
TABLE_T = 29.0        # table top thickness (author, calipers)
EDGE_X = 0.657        # the +x edge in base_link [m] (author: 780 mm table, base 123 mm from -x edge)
TABLE_Z = -0.013      # table top in base_link [m]

# --- the tool as it hangs (slave plate + waist + AG-95) ------------------------------------
PLATE = 63.0          # slave square plate, side (author, 2026-12-02)
PLATE_T = 2.0         # plate thickness (author); nothing sticks out below it (author)
WAIST_D = 30.0        # waist diameter (author)
WAIST_H = 12.0        # plate underside -> AG-95 disc top (author)
FLANGE_D = 67.0       # AG-95 top disc diameter (author)
FLANGE_T = 7.0        # that disc's thickness (author)
# AG-95 envelope from the core description (cho_description_fr5/meshes/ag95/README.md), MODEL:
# static body +-63.5 (x, the jaw axis) x +-33.5 (y); jaws sweep +-84.1 x +-25.4 down to 200.8.
BODY_NARROW = 33.5    # MODEL reach from the axis across the jaw axis
BODY_WIDE = 63.5      # MODEL reach along the jaw axis, jaws CLOSED (84.1 with the jaws open)
AG95_TIP = 200.8      # MODEL mounting face -> closed jaw tips (measured flange->tips 371.6 agrees)
# Hang the gripper with its jaw axis along the table edge (rack y): BODY_NARROW faces the post
# and the exit, BODY_WIDE runs along the edge.

# --- fork ----------------------------------------------------------------------------------
SLOT_CLEAR = 1.5      # waist -> slot wall, each side
POCKET_CLEAR = 1.0    # plate edge -> stop
STOP_H = 2.0          # stop height above the seat (kept below the plate's top face)
STOP_W = 5.0          # stop length along the exit
LIFT_CLEAR = 1.5      # plate underside over the stops while sliding
FLANGE_CLEAR = 1.5    # AG-95 disc / body under the fork while lifted
BAND_CLEAR = 2.0      # disc rim -> rib, beyond the slot's play
RIB_W = 6.0           # side ribs outside the disc's sweep
MIN_FLOOR = 3.0       # thinnest fork floor accepted
EXIT_CLEAR = 5.0      # slide past the fork end before the arm may move freely
TIP_CLEAR = 30.0      # closed jaw tips above the table top
TIP_MIN = 20.0        # lowest bolt step offered: jaw tips at least this far over the table top
FORK_EDGE = 10.0      # the beam's end stops this far outside the table edge
BODY_CLEAR = 5.0      # gripper body / disc -> post
ARC_SEG = 24          # chords on the slot's half-circle
RISE = 80.0           # last exit leg: straight up clear of the beam before MoveIt (which has no rack) takes over

# --- clamp, foot and lower post (base part) ------------------------------------------------
JAW = 40.0            # how far the jaws reach in over / under the table (author: the space is clear)
T_TOP = 8.0           # top jaw thickness; the foot's top is level with it
T_BOT = 12.0          # bottom jaw thickness
SPINE = 10.0          # wall down the table's edge face
FOOT_DOWN = 20.0      # the foot hangs this far below the table top, outside the edge (stiffness)
STUB_T = 15.0         # lower post (base): the outer layer of the post
CLAMP_SLACK = 1.0     # jaw gap = TABLE_T + this; the clamp screws take it up (the stir rack's; 1.5 until 12-05)
NECK_T = 20.0         # the spine's thickness below the foot, outward from the edge face (SPINE 10 until 12-05)
POST_BLOCK = True     # a block on the foot under the column: the post's root is COL_T + STUB_T thick (12-05)
POST_BLOCK_GAP = 0.2  # its top this far under the column's foot at the nominal height: the bolts locate
SCREW_LEN = 16.0      # M5 pan head (the author's stainless set, M5 x 8-16)
SCREW_HOLE = 5.6      # square clearance hole for M5
NUT_POCKET = 8.3      # square pocket for an M5 hex nut (8 across flats): the corners stop it turning
NUT_DEPTH = 4.4
SCREW_INSET = 12.0    # screw centre from the jaw's inner end
# Key into the groove in the table's TOP face (author, 2026-12-03, after the first print). The groove
# runs along the edge, KEY_FROM .. KEY_TO in from the edge, measured from inside the C (the spine's
# inner face, against the edge). A square rib under the top jaw, the clamp's full width, goes
# KEY_DEPTH down into it, so the clamp cannot be pulled off the edge or tilt. With the 1.5 mm jaw
# slack the clamp cannot be pushed on over the edge any more: it slides on along the groove from the
# table's end (author's choice), screws backed off.
# Dropped on 2026-12-05 (the stir rack's clamp, no key): the AG-95 rack's --key-depth is now 0. The
# numbers stay, for the stir rack's flag and for --key-depth 6.5.
KEY_FROM = 12.0       # groove's near wall, in from the table edge (author)
KEY_TO = 18.5         # groove's far wall, in from the table edge (author)
KEY_DEPTH = 6.5       # key down into the groove from the table top (author), when a key is asked for
KEY_CLEAR = 0.3       # off each groove wall: the key is 5.9 wide in the 6.5 groove

# --- upper post and its joint (column part) ------------------------------------------------
COL_T = 20.0          # upper post: the inner layer of the post, facing the gripper
PITCH = 20.0          # height step
ROW0 = 40.0           # lowest bolt row in the base, above the table top
BASE_ROWS = 4         # bolt rows in the base: 40, 60, 80, 100
COL_ROWS = 3          # bolt rows in the column, on the base's lowest three at the nominal height
BOLT_HOLE = 3.4       # square clearance hole for M3
BOLT_NUT = 5.7        # square pocket for an M3 nut (5.5 across flats)
BOLT_NUT_T = 2.4
BOLT_NUT_DEPTH = 9.0  # pocket depth from the column's inner face
BOLT_LEN = 30.0       # M3 socket head (the author's kit, 4-35 mm)
BOLT_INSET = 12.0     # bolt centre from the part's side faces

PRINTER = 250.0       # build plate side (author: ~250 x 250)
PETG = 1.27           # g/cm^3, solid volume only


# ============================================================================================
# design
# ============================================================================================

def clamp_key(a, y0, y1, err):
    """The key box under the top jaw, in the rack frame ([] with --key-depth 0). Shared with the stir rack."""
    depth = getattr(a, 'key_depth', KEY_DEPTH)
    if depth <= 0:
        return []
    near, far = getattr(a, 'key_from', KEY_FROM), getattr(a, 'key_to', KEY_TO)
    x_in, x_out = -(far - KEY_CLEAR), -(near + KEY_CLEAR)
    if not 0.0 < near < far:
        err.append('groove %g .. %g in from the edge is not a groove' % (near, far))
    elif x_out - x_in < 2.0:
        err.append('groove %g .. %g leaves a key under 2 mm wide' % (near, far))
    if far > a.jaw - 5.0:
        err.append('the groove (to %g in) is past the top jaw (%g long)' % (far, a.jaw))
    if depth > a.table_t - 5.0:
        err.append('a %g mm key is most of the %g table' % (depth, a.table_t))
    return [(x_in, x_out, y0, y1, -depth, 0.0)]


def design(a):
    """Numbers, boxes and the slot polygon. Returns (d, errors, warnings)."""
    err, warn = [], []
    stop_h = min(a.stop_h, a.plate_t - 0.8)
    if stop_h < a.stop_h:
        warn.append('stop height cut to %.1f to stay below the %.1f mm plate' % (stop_h, a.plate_t))
    lift = stop_h + LIFT_CLEAR
    floor = a.waist_h - lift - FLANGE_CLEAR              # fork floor under the plate
    deep = a.waist_h + a.flange_t - lift - FLANGE_CLEAR  # ribs below the seat, clear of the body top
    if floor < MIN_FLOOR:
        err.append('fork floor %.1f mm < %.1f: waist %.1f too short for lift %.1f + clearance %.1f '
                   '(a metal fork plate would be needed)' % (floor, MIN_FLOOR, a.waist_h, lift, FLANGE_CLEAR))
    elif floor < 4.0:
        warn.append('fork floor only %.1f mm' % floor)
    slot_r = a.waist_d / 2 + SLOT_CLEAR
    rib_in = a.flange_d / 2 + SLOT_CLEAR + BAND_CLEAR
    u_end = a.plate / 2 + POCKET_CLEAR + STOP_W          # axis -> beam end, toward the robot
    x_axis = a.axis_out if a.axis_out is not None else u_end + FORK_EDGE
    if x_axis - u_end < 0:
        warn.append('the beam end reaches %.1f mm over the table' % (u_end - x_axis))
    x_pi = x_axis + max(a.body_narrow + BODY_CLEAR, a.flange_d / 2 + BODY_CLEAR, rib_in)   # post, inner face
    x_pm = x_pi + COL_T                                  # column | base joint
    x_po = x_pm + STUB_T                                 # post, outer face
    z_seat = a.hang + a.tip_clear
    v_half = max(a.plate / 2, rib_in + RIB_W)
    ay0, ay1 = -v_half, v_half
    gap = a.table_t + a.slack
    if a.slack <= 0.0:
        err.append('jaw slack %g: the clamp would not go on a %g table' % (a.slack, a.table_t))
    z_bot = -gap - T_BOT
    slide = u_end + max(a.flange_d / 2, a.body_narrow) + EXIT_CLEAR
    if SCREW_LEN - T_BOT < a.slack + 1.0:
        warn.append('M5x%.0f reaches only %.1f into a %.1f slack' % (SCREW_LEN, SCREW_LEN - T_BOT, a.slack))
    if a.neck < SPINE:
        err.append('neck %g is thinner than the spine (%g)' % (a.neck, SPINE))
    need = STUB_T + COL_T - BOLT_NUT_DEPTH + BOLT_NUT_T + 0.5
    if BOLT_LEN < need:
        err.append('M3x%.0f too short for the joint (needs %.1f)' % (BOLT_LEN, need))
    key = clamp_key(a, ay0, ay1, err)
    big = 1.0

    def fork(u0, u1, v0, v1, z0, z1):    # u toward the robot (-x), v along y
        return (x_axis - u1, x_axis - u0, v0, v1, z0, z1)

    # height joint: base rows fixed above the table, column rows on the base's lowest COL_ROWS
    base_rows = [ROW0 + PITCH * k for k in range(BASE_ROWS)]
    col_rows = base_rows[:COL_ROWS]
    col_bot = col_rows[0] - 10.0
    stub_top = base_rows[-1] + 12.0
    block_top = col_bot - POST_BLOCK_GAP if a.post_block else None
    floor_z = block_top if a.post_block else T_TOP + 2.0       # the column's foot may not come below this
    bolt_ys = (ay0 + BOLT_INSET, ay1 - BOLT_INSET)
    steps = []
    for m in range(-COL_ROWS, BASE_ROWS + 1):
        n = len({round(r + PITCH * m, 6) for r in col_rows} & {round(r, 6) for r in base_rows})
        if n >= 2 and col_bot + PITCH * m >= floor_z - 1e-6 and z_seat + PITCH * m - a.hang >= TIP_MIN:
            steps.append((m, z_seat + PITCH * m, n))

    def hole_x(x0, x1, z, y, w):
        h = w / 2
        return (x0, x1, y - h, y + h, z - h, z + h)

    base_add = [
        (-a.jaw, SPINE, ay0, ay1, 0.0, T_TOP),                     # top jaw, on the table
        (0.0, SPINE, ay0, ay1, z_bot, T_TOP),                      # spine, down the edge face
        (-a.jaw, SPINE, ay0, ay1, z_bot, -gap),                    # bottom jaw, under the table
        (0.0, x_po, ay0, ay1, -FOOT_DOWN, T_TOP),                  # foot, out past the edge
        (x_pm, x_po, ay0, ay1, 0.0, stub_top),                     # lower post
    ] + key                                                        # key into the table top's groove
    if a.neck > SPINE:
        base_add.append((0.0, a.neck, ay0, ay1, z_bot, -FOOT_DOWN))   # spine below the foot, thickened outward
    if a.post_block:
        base_add.append((x_pi, x_pm, ay0, ay1, T_TOP, block_top))     # on the foot, under the column's foot
    base_cut = []
    xs_ = -a.jaw + SCREW_INSET
    for ys_ in (ay0 + 14.0, ay1 - 14.0):
        h, n = SCREW_HOLE / 2, NUT_POCKET / 2
        base_cut.append((xs_ - h, xs_ + h, ys_ - h, ys_ + h, z_bot - big, -gap + big))
        base_cut.append((xs_ - n, xs_ + n, ys_ - n, ys_ + n, -gap - NUT_DEPTH, -gap + big))
    for z in base_rows:
        for y in bolt_ys:
            base_cut.append(hole_x(x_pm - big, x_po + big, z, y, BOLT_HOLE))

    col_add = [
        (x_pi, x_pm, ay0, ay1, col_bot, z_seat),                   # upper post
        (x_axis - u_end, x_pm, ay0, ay1, z_seat - deep, z_seat),   # beam: floor + ribs
    ]
    if stop_h > 0:
        v0, v1 = slot_r + 1.0, a.plate / 2 - 2.0
        for vv in ((v0, v1), (-v1, -v0)):
            col_add.append(fork(u_end - STOP_W, u_end, vv[0], vv[1], z_seat - 0.5, z_seat + stop_h))
    col_cut = [fork(-rib_in, u_end + big, -rib_in, rib_in, z_seat - deep - big, z_seat - floor)]  # disc sweep
    for z in col_rows:
        for y in bolt_ys:
            col_cut.append(hole_x(x_pi - big, x_pm + big, z, y, BOLT_HOLE))
            col_cut.append(hole_x(x_pi - big, x_pi + BOLT_NUT_DEPTH, z, y, BOLT_NUT))

    # the U-slot: half-circle around the waist on the post side, parallel walls to the beam's end
    pts = []
    for k in range(ARC_SEG + 1):                         # from -y round through +x to +y
        t = math.radians(-90.0 + 180.0 * k / ARC_SEG)
        pts.append((x_axis + slot_r * math.cos(t), slot_r * math.sin(t)))
    far = x_axis - u_end - 2 * big
    pts += [(far, slot_r), (far, -slot_r)]
    slot = ([(round(x, 6), round(y, 6)) for x, y in pts], z_seat - deep - big, z_seat + stop_h + big)

    d = dict(x_axis=x_axis, z_seat=z_seat, lift=lift, slide=slide, floor=floor, deep=deep, stop_h=stop_h,
             slot_r=slot_r, rib_in=rib_in, u_end=u_end, gap=gap, z_bot=z_bot, x_pi=x_pi, x_pm=x_pm,
             x_po=x_po, v_half=v_half, steps=steps, base_rows=base_rows, col_rows=col_rows,
             col_bot=col_bot, stub_top=stub_top, key=key, block_top=block_top,
             parts={'base': (base_add, base_cut, []), 'column': (col_add, col_cut, [slot])})
    return d, err, warn


# ============================================================================================
# exact prism mesher: z-slabs over a planar subdivision of x-y
# ============================================================================================

def _between(v, a, b):
    lo, hi = min(a, b), max(a, b)
    return lo + 1e-7 < v < hi - 1e-7


def refine(xs, ys, polys):
    """Split every slanted polygon edge until it is the diagonal of one grid cell.
    New vertices lie on the edges (the polygons do not change) and add their grid lines."""
    xs, ys = set(xs), set(ys)
    out = [list(p) for p in polys]
    for _ in range(50):
        changed = False
        for pi, poly in enumerate(out):
            new = []
            n = len(poly)
            for i in range(n):
                p, q = poly[i], poly[(i + 1) % n]
                new.append(p)
                if abs(p[0] - q[0]) < 1e-7 or abs(p[1] - q[1]) < 1e-7:
                    continue
                ts = []
                for x in xs:
                    if _between(x, p[0], q[0]):
                        ts.append((x - p[0]) / (q[0] - p[0]))
                for y in ys:
                    if _between(y, p[1], q[1]):
                        ts.append((y - p[1]) / (q[1] - p[1]))
                for t in sorted(set(round(t, 12) for t in ts)):
                    r = (round(p[0] + t * (q[0] - p[0]), 6), round(p[1] + t * (q[1] - p[1]), 6))
                    if r not in new and r != q:
                        new.append(r)
                        changed = True
            out[pi] = new
            for v in new:
                if v[0] not in xs or v[1] not in ys:
                    changed = True
                xs.add(v[0])
                ys.add(v[1])
        if not changed:
            return sorted(xs), sorted(ys), out
    raise RuntimeError('grid refinement did not settle')


def inside_convex(pt, poly):
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        if (q[0] - p[0]) * (pt[1] - p[1]) - (q[1] - p[1]) * (pt[0] - p[0]) < -1e-9:
            return False
    return True


def build(add, cut, slots):
    """union(add) - union(cut) - slots, exactly. Returns (polygons in mm, index rings, volume, sub)."""
    xs = {round(b[i], 6) for b in add + cut for i in (0, 1)}
    ys = {round(b[i], 6) for b in add + cut for i in (2, 3)}
    zs = sorted({round(b[i], 6) for b in add + cut for i in (4, 5)}
                | {round(s[i], 6) for s in slots for i in (1, 2)})
    for s in slots:
        xs |= {p[0] for p in s[0]}
        ys |= {p[1] for p in s[0]}
    gx, gy, polys = refine(xs, ys, [s[0] for s in slots])
    ix = {v: i for i, v in enumerate(gx)}
    iy = {v: i for i, v in enumerate(gy)}
    nx, ny, nz = len(gx) - 1, len(gy) - 1, len(zs) - 1

    def rng(g, lo, hi):
        i0 = next(i for i in range(len(g)) if g[i] >= lo - 1e-7)
        i1 = next(i for i in range(len(g)) if g[i] >= hi - 1e-7)
        return range(i0, i1)

    # cell states by index ranges (box faces lie on grid lines)
    state = [[[False] * nz for _ in range(ny)] for _ in range(nx)]
    for boxes, val in ((add, True), (cut, False)):
        for b in boxes:
            for i in rng(gx, b[0], b[1]):
                for j in rng(gy, b[2], b[3]):
                    col = state[i][j]
                    for k in rng(zs, b[4], b[5]):
                        col[k] = val

    # planar faces: grid cells, split along the slanted slot edges
    split = {}
    for poly in polys:
        n = len(poly)
        for t in range(n):
            p, q = poly[t], poly[(t + 1) % n]
            if abs(p[0] - q[0]) < 1e-7 or abs(p[1] - q[1]) < 1e-7:
                continue
            assert abs(ix[p[0]] - ix[q[0]]) == 1 and abs(iy[p[1]] - iy[q[1]]) == 1
            i, j = min(ix[p[0]], ix[q[0]]), min(iy[p[1]], iy[q[1]])
            split[(i, j)] = 'main' if (p[0] - q[0]) * (p[1] - q[1]) > 0 else 'anti'
    faces = []          # (CCW corner indices, cell i, j)
    for i in range(nx):
        for j in range(ny):
            a_, b_, c_, d_ = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            s = split.get((i, j))
            if s is None:
                faces.append(([a_, b_, c_, d_], i, j))
            elif s == 'main':
                faces.append(([a_, b_, c_], i, j))
                faces.append(([a_, c_, d_], i, j))
            else:
                faces.append(([a_, b_, d_], i, j))
                faces.append(([b_, c_, d_], i, j))

    fstate = []
    for corners, i, j in faces:
        cx = sum(gx[p[0]] for p in corners) / len(corners)
        cy = sum(gy[p[1]] for p in corners) / len(corners)
        col = list(state[i][j])
        for poly, (_, z0, z1) in zip(polys, slots):
            if inside_convex((cx, cy), poly):
                for k in range(nz):
                    if z0 - 1e-7 <= (zs[k] + zs[k + 1]) / 2 <= z1 + 1e-7:
                        col[k] = False
        fstate.append(col)

    edges = {}
    for f, (corners, _, _) in enumerate(faces):
        n = len(corners)
        for t in range(n):
            p, q = corners[t], corners[(t + 1) % n]
            edges.setdefault((min(p, q), max(p, q)), []).append(f)

    rings, vol = [], 0.0
    for f, (corners, _, _) in enumerate(faces):
        st = fstate[f]
        if not any(st):
            continue
        pts = [(gx[p[0]], gy[p[1]]) for p in corners]
        n = len(pts)
        area = sum(pts[t][0] * pts[(t + 1) % n][1] - pts[(t + 1) % n][0] * pts[t][1] for t in range(n)) / 2
        for k in range(nz + 1):
            lo = st[k - 1] if k > 0 else False
            hi = st[k] if k < nz else False
            if hi and k < nz:
                vol += area * (zs[k + 1] - zs[k])
            if lo != hi:
                ring = [(p[0], p[1], k) for p in corners]
                rings.append(ring if lo else list(reversed(ring)))   # facing up if the slab below is solid
        for t in range(n):
            p, q = corners[t], corners[(t + 1) % n]
            nb = [g for g in edges[(min(p, q), max(p, q))] if g != f]
            other = fstate[nb[0]] if nb else None
            for k in range(nz):
                if st[k] and not (other[k] if other else False):
                    rings.append([(p[0], p[1], k), (q[0], q[1], k), (q[0], q[1], k + 1), (p[0], p[1], k + 1)])
    polys3 = [[(gx[v[0]], gy[v[1]], zs[v[2]]) for v in r] for r in rings]
    return polys3, rings, vol, (faces, gx, gy, zs, fstate)


def closed(rings):
    """Every directed edge used once and its reverse once: closed, oriented, 2-manifold."""
    e = {}
    for r in rings:
        for t in range(len(r)):
            k = (r[t], r[(t + 1) % len(r)])
            e[k] = e.get(k, 0) + 1
    return all(c == 1 and e.get((k[1], k[0]), 0) == 1 for k, c in e.items())


# ============================================================================================
# output
# ============================================================================================

# Print orientations, both proper rotations:
# base:   lies on its side face (print z = rack y); the clamp's C and the L of foot and post
#         are flat on the bed.
# column: lies on the post's outer face (print z = -rack x); the beam stands up from it, and the
#         slot opens upward with its half-circle at the bottom.
POSES = {'base': lambda p: (p[2], p[0], p[1]),
         'column': lambda p: (-p[1], p[2], -p[0])}


def print_pose(name, polys):
    f = POSES[name]
    out = [[f(p) for p in q] for q in polys]
    pts = [p for q in out for p in q]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    c = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
    return [[(p[0] - c[0], p[1] - c[1], p[2] - c[2]) for p in q] for q in out], [h - l for h, l in zip(hi, lo)]


def normal(a, b, c):
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    m = math.sqrt(sum(x * x for x in n)) or 1.0
    return [x / m for x in n]


def triangles(polys):
    return [(q[0], q[t], q[t + 1]) for q in polys for t in range(1, len(q) - 1)]


def write_stl(path, polys, name):
    tris = triangles(polys)
    with open(path, 'wb') as f:
        f.write(name.encode()[:80].ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for t in tris:
            f.write(struct.pack('<12fH', *normal(*t), *t[0], *t[1], *t[2], 0))
    return len(tris)


def report(a, d, info):
    slide = math.ceil(d['slide'])
    print('gripper axis %.1f mm past the table edge (base x %.3f); beam end %.1f past the edge; post %.1f..%.1f'
          % (d['x_axis'], EDGE_X + d['x_axis'] / 1000, d['x_axis'] - d['u_end'], d['x_pi'], d['x_po']))
    print('plate underside %.1f above the table top (base z %.4f); closed jaw tips %.1f above the top'
          % (d['z_seat'], TABLE_Z + d['z_seat'] / 1000, d['z_seat'] - a.hang))
    print('heights by bolt row (shift: seat above the table top, rows engaged): '
          + ', '.join('%+d: %.1f (%d)' % s for s in d['steps']))
    print('pick up: lock, up %.1f, then %.0f mm toward the robot (-x); put back: the reverse, then straight up empty'
          % (d['lift'], slide))
    print('  tool_change.py teach ag95 --approach 0,0,0.08 --exit 0,0,%.4f --exit %g,0,0 --exit 0,0,%g'
          % (d['lift'] / 1000, -slide / 1000, RISE / 1000))
    print('U-slot: half-circle r %.1f around the waist (Ø%.1f) on the post side, parallel walls %.1f apart to the '
          'beam end; stops %.1f high' % (d['slot_r'], a.waist_d, 2 * d['slot_r'], d['stop_h']))
    print('fork floor %.1f; ribs %.1f below the seat; disc %.1f under the fork and body %.1f under the ribs '
          'when lifted; body %.1f off the post' % (d['floor'], d['deep'], a.waist_h - d['floor'] - d['lift'],
                                                   a.waist_h + a.flange_t - d['deep'] - d['lift'],
                                                   d['x_pi'] - d['x_axis'] - a.body_narrow))
    print('clamp: %.1f gap on a %.1f table, jaws %g in over and under, 2 x M5x%.0f from below + nuts; joint: '
          '%d x M3x%.0f + nuts (%d rows x 2 of %d base rows)' % (d['gap'], a.table_t, a.jaw, SCREW_LEN,
                                                               2 * COL_ROWS, BOLT_LEN, COL_ROWS, BASE_ROWS))
    print('clamp section: top jaw %g, bottom jaw %g, spine %g (%g below the foot), foot %g deep'
          % (T_TOP, T_BOT, SPINE, max(a.neck, SPINE), FOOT_DOWN + T_TOP))
    if d['block_top'] is not None:
        print('post root: block on the foot x %.0f..%.0f up to %.1f, %.1f under the column\'s foot: root %.0f thick '
              '(was %.0f)' % (d['x_pi'], d['x_pm'], d['block_top'], POST_BLOCK_GAP, d['x_po'] - d['x_pi'], STUB_T))
    print(key_line(d['key']))
    for name, (vol, size, ntri) in info.items():
        fit = 'fits' if max(size[0], size[1]) <= PRINTER and size[2] <= PRINTER else 'DOES NOT FIT'
        print('  %-6s %.1f cm^3 (%.0f g PETG solid), print box %.0f x %.0f x %.0f mm (%s %.0f), %d triangles'
              % (name, vol / 1000, vol / 1000 * PETG, *size, fit, PRINTER, ntri))


def key_line(key):
    if not key:
        return 'top key: none'
    x0, x1, y0, y1, z0, z1 = key[0]
    return ('top key: %.1f wide (%.1f .. %.1f in from the edge), %.1f down into the top groove, %.0f long '
            '(full clamp); slide the clamp on along the groove' % (x1 - x0, -x1, -x0, z1 - z0, y1 - y0))


def key_preview(a, d, built, path, title):
    """The clamp's section with the key, the table and its top groove as the author described it, dimensioned."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch

    near = getattr(a, 'key_from', KEY_FROM)
    far = getattr(a, 'key_to', KEY_TO)
    depth = getattr(a, 'key_depth', KEY_DEPTH)
    faces, gx, gy, gz, fstate = built['base'][3]
    y_cut = 0.5
    fig = plt.figure(figsize=(14, 6.5))
    fig.suptitle(title, fontsize=11)
    ax = fig.add_subplot(1, 2, 1)
    # The table and its top groove (author's numbers); the groove below DEPTH is not known, drawn open.
    open_d = depth + 5
    ax.add_patch(Polygon([(-75, 0), (-far, 0), (-far, -open_d), (-near, -open_d), (-near, 0), (0, 0),
                          (0, -a.table_t), (-75, -a.table_t)], closed=True, fc='#d9d9d9', ec='#808080', lw=0.8))
    ax.text(-72, -a.table_t + 3, 'table %g (groove drawn open below %g)' % (a.table_t, depth), fontsize=8)
    for (corners, _, _), st in zip(faces, fstate):
        if not any(st):
            continue
        pts = [(gx[p[0]], gy[p[1]]) for p in corners]
        hits = []
        for t in range(len(pts)):
            p, q = pts[t], pts[(t + 1) % len(pts)]
            if (p[1] - y_cut) * (q[1] - y_cut) < 0:
                s_ = (y_cut - p[1]) / (q[1] - p[1])
                hits.append(p[0] + s_ * (q[0] - p[0]))
        if len(hits) < 2:
            continue
        lo, hi = min(hits), max(hits)
        for k in range(len(gz) - 1):
            if st[k]:
                ax.add_patch(Rectangle((lo, gz[k]), hi - lo, gz[k + 1] - gz[k], fc='#5b8f5b', ec='#5b8f5b',
                                       lw=0.3, alpha=0.85))

    def dim_h(z, x0, x1, text):
        ax.annotate('', xy=(x0, z), xytext=(x1, z), arrowprops=dict(arrowstyle='<->', lw=0.8))
        ax.text((x0 + x1) / 2, z + 1.2, text, ha='center', va='bottom', fontsize=8)

    if d['key']:
        x0, x1, y0, y1, z0, z1 = d['key'][0]
        dim_h(T_TOP + 4, -near, 0, '%g' % near)
        dim_h(T_TOP + 10, -far, 0, '%g (groove, from inside the C)' % far)
        ax.annotate('', xy=(-far - 4, 0), xytext=(-far - 4, -depth), arrowprops=dict(arrowstyle='<->', lw=0.8))
        ax.text(-far - 5, -depth / 2, 'key %g deep' % depth, ha='right', va='center', fontsize=8)
        ax.text(-72, -d['gap'] - 17, 'groove %g .. %g in from the edge (author); key %.1f wide (%.1f .. %.1f), '
                '%.1f clear of each wall' % (near, far, x1 - x0, -x1, -x0, KEY_CLEAR), fontsize=8, color='#2e5e2e')
    ax.axvline(0, color='k', lw=0.4, ls=':')
    ax.text(-72, T_TOP + 15, 'dotted: table edge = inside of the C', fontsize=8)
    ax.set_xlim(-75, 45)
    ax.set_ylim(-d['gap'] - 20, T_TOP + 20)
    ax.set_aspect('equal')
    ax.set_xlabel('x: out of the table [mm] (robot to the left)')
    ax.set_ylabel('z: up from the table top [mm]')
    ax.set_title('clamp section y = %.1f: the key under the top jaw goes into the top groove' % y_cut, fontsize=10)

    # Top view: how it goes on. The top jaw is drawn see-through, the key under it dashed.
    ax = fig.add_subplot(1, 2, 2)
    y0, y1 = (d['key'][0][2], d['key'][0][3]) if d['key'] else (-40.0, 40.0)
    ax.add_patch(Rectangle((-75, y0 - 120), 75, (y1 - y0) + 240, fc='#d9d9d9', ec='none'))
    ax.add_patch(Rectangle((-far, y0 - 120), far - near, (y1 - y0) + 240, fc='#a6a6a6', ec='none'))
    ax.text(-(near + far) / 2, y1 + 95, 'groove', rotation=90, ha='center', va='center', fontsize=8)
    ax.add_patch(Rectangle((-a.jaw, y0), a.jaw + SPINE, y1 - y0, fc='#5b8f5b', ec='#2e5e2e', alpha=0.45, lw=0.8))
    ax.add_patch(Rectangle((0, y0), d['x_po'], y1 - y0, fc='#5b8f5b', ec='#2e5e2e', alpha=0.25, lw=0.8))
    for b in d['key']:
        ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec='k', ls='--', lw=1.0))
    ax.add_patch(FancyArrowPatch((-(near + far) / 2 + 20, y1 + 80), (-(near + far) / 2 + 20, y1 + 10),
                                 arrowstyle='->', mutation_scale=18, color='k'))
    ax.text(-(near + far) / 2 + 23, y1 + 50, 'slide on along the groove\nfrom the table end\n(M5 screws backed off)',
            fontsize=8, va='center')
    ax.text(-72, y0 - 110, 'table', fontsize=8)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlim(-75, d['x_po'] + 10)
    ax.set_ylim(y0 - 120, y1 + 120)
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y: along the edge [mm]')
    ax.set_title('top view: clamp (green, see-through), key under the top jaw (dashed)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def preview(a, d, built, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, Polygon, FancyArrowPatch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    x_axis, zs_ = d['x_axis'], d['z_seat']
    cols = {'base': '#5b8f5b', 'column': '#3b6ea8'}
    tool_c, ghost_c, table_c = '#d08a2e', '#7a7a7a', '#c9c9c9'

    def section(ax, plane, val):
        k_ = 1 if plane == 'y' else 0          # cutting y = val gives intervals in x, and vice versa
        o_ = 1 - k_
        for name, (_, _, _, sub) in built.items():
            faces, gx, gy, gz, fstate = sub
            for (corners, _, _), st in zip(faces, fstate):
                if not any(st):
                    continue
                pts = [(gx[p[0]], gy[p[1]]) for p in corners]
                hits = []
                for t in range(len(pts)):
                    p, q = pts[t], pts[(t + 1) % len(pts)]
                    if (p[k_] - val) * (q[k_] - val) < 0:
                        s = (val - p[k_]) / (q[k_] - p[k_])
                        hits.append(p[o_] + s * (q[o_] - p[o_]))
                if len(hits) < 2:
                    continue
                lo, hi = min(hits), max(hits)
                for k in range(len(gz) - 1):
                    if st[k]:
                        ax.add_patch(Rectangle((lo, gz[k]), hi - lo, gz[k + 1] - gz[k], fc=cols[name],
                                               ec=cols[name], lw=0.3))

    def tool(ax, c, dz, half_body, style, col, alpha):
        kw = dict(fill=style == '-', fc=col, ec=col, alpha=alpha, lw=1.2, ls=style)
        top = zs_ + dz
        ax.add_patch(Rectangle((c - a.plate / 2, top), a.plate, a.plate_t, **kw))
        ax.add_patch(Rectangle((c - a.plate / 2, top + a.plate_t), a.plate, 18, **dict(kw, alpha=alpha * 0.5)))
        ax.add_patch(Rectangle((c - a.waist_d / 2, top - a.waist_h), a.waist_d, a.waist_h, **kw))
        ft = top - a.waist_h
        ax.add_patch(Rectangle((c - a.flange_d / 2, ft - a.flange_t), a.flange_d, a.flange_t, **kw))
        bt = ft - a.flange_t
        tip = top - a.hang
        ax.add_patch(Rectangle((c - half_body, tip), 2 * half_body, bt - tip, **dict(kw, alpha=alpha * 0.6)))

    fig = plt.figure(figsize=(15, 11.5))
    fig.suptitle('AG-95 rack (author sketch): base (green) + column (blue) at the nominal height, '
                 'dimensions measured by the author 2026-12-02\nbase 12-05: clamp gap %.1f, %s, neck %g%s'
                 % (d['gap'], 'key' if d['key'] else 'no key', max(a.neck, SPINE),
                    ', block under the column' if d['block_top'] is not None else ''), fontsize=11)

    ax = fig.add_subplot(2, 2, 1)
    ax.add_patch(Rectangle((-120, -a.table_t), 120, a.table_t, fc=table_c, ec='none'))
    ax.text(-115, -a.table_t / 2, 'table %.0f' % a.table_t, va='center', fontsize=8)
    tine = (d['slot_r'] + d['rib_in']) / 2
    section(ax, 'y', tine)
    tool(ax, x_axis, 0, a.body_narrow, '-', tool_c, 0.55)
    tool(ax, x_axis - d['slide'], d['lift'], a.body_narrow, '--', ghost_c, 0.9)
    ax.annotate('', xy=(x_axis - d['slide'], zs_ + 32), xytext=(x_axis, zs_ + 32),
                arrowprops=dict(arrowstyle='->', color='k'))
    ax.text(x_axis - d['slide'] / 2, zs_ + 35, 'up %.1f, toward the robot %.0f' % (d['lift'], math.ceil(d['slide'])),
            ha='center', fontsize=8)
    ax.axvline(x_axis, color='k', lw=0.5, ls=':')
    ax.set_title('section y = %.0f (through a fork tine), tool outline; robot to the left' % tine, fontsize=10)
    ax.set_xlim(-110, d['x_po'] + 20)
    ax.set_ylim(-55, zs_ + 45)
    ax.set_aspect('equal')
    ax.set_xlabel('x: out of the table [mm]')
    ax.set_ylabel('z: up from the table top [mm]')
    ax.text(x_axis, zs_ - a.hang - 14, 'jaw tips %.0f above the table' % (zs_ - a.hang), ha='center', fontsize=8)

    ax = fig.add_subplot(2, 2, 2)
    section(ax, 'x', x_axis + 1e-3)
    tool(ax, 0, 0, a.body_wide, '-', tool_c, 0.55)
    ax.set_title('section x = %.0f (through the gripper axis), tool outline' % x_axis, fontsize=10)
    ax.set_xlim(-100, 100)
    ax.set_ylim(zs_ - 70, zs_ + 40)
    ax.set_aspect('equal')
    ax.set_xlabel('y: along the edge [mm]')
    ax.set_ylabel('z [mm]')

    ax = fig.add_subplot(2, 2, 3)
    ax.add_patch(Rectangle((-120, -150), 120, 300, fc=table_c, ec='none'))
    for name in ('base', 'column'):
        faces, gx, gy, gz, fstate = built[name][3]
        for (corners, _, _), st in zip(faces, fstate):
            ks = [k for k in range(len(gz) - 1) if st[k]]
            if not ks:
                continue
            top = gz[ks[-1] + 1]
            if name == 'column':
                col = '#1f4e85' if top > zs_ + 0.1 else ('#3b6ea8' if top > zs_ - 0.1 else '#8fb3dc')
            else:
                col = cols['base'] if top > T_TOP + 0.1 else '#9cc29c'
            ax.add_patch(Polygon([(gx[p[0]], gy[p[1]]) for p in corners], closed=True, fc=col, ec=col, lw=0.2))
    ax.add_patch(Rectangle((x_axis - a.plate / 2, -a.plate / 2), a.plate, a.plate, fill=False, ec=tool_c, lw=1.5))
    ax.add_patch(Circle((x_axis, 0), a.waist_d / 2, fill=False, ec=tool_c, lw=1.5))
    ax.add_patch(Circle((x_axis, 0), a.flange_d / 2, fill=False, ec=tool_c, lw=1, ls='--'))
    ax.add_patch(FancyArrowPatch((x_axis, 0), (x_axis - d['slide'], 0), arrowstyle='->', mutation_scale=15,
                                 color='k'))
    ax.text(-115, 120, 'table (robot this way)', fontsize=8)
    ax.set_title('top view: dark = stops, blue = seat, green = base (light: foot / jaw)', fontsize=10)
    ax.set_xlim(-120, d['x_po'] + 30)
    ax.set_ylim(-110, 110)
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')

    ax = fig.add_subplot(2, 2, 4, projection='3d')
    light = [-0.4, -0.5, 0.75]
    m = math.sqrt(sum(c * c for c in light))
    light = [c / m for c in light]
    allp = []
    for name, (polys, _, _, _) in built.items():
        rgb = (0.30, 0.55, 0.30) if name == 'base' else (0.23, 0.43, 0.66)
        fc = []
        for q in polys:
            n = normal(q[0], q[1], q[2])
            s = 0.35 + 0.65 * max(0.0, sum(n[i] * light[i] for i in range(3)))
            fc.append(tuple(min(1.0, c * s + 0.1) for c in rgb))
        ax.add_collection3d(Poly3DCollection(polys, facecolors=fc, edgecolors='none'))
        allp += [p for q in polys for p in q]
    lo = [min(p[i] for p in allp) for i in range(3)]
    hi = [max(p[i] for p in allp) for i in range(3)]
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect([hi[i] - lo[i] for i in range(3)])
    ax.view_init(elev=22, azim=-60)
    ax.set_title('rack frame, assembled (robot toward -x)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--table-t', type=float, default=TABLE_T)
    ap.add_argument('--plate', type=float, default=PLATE, help='slave square plate side')
    ap.add_argument('--plate-t', type=float, default=PLATE_T)
    ap.add_argument('--waist-d', type=float, default=WAIST_D)
    ap.add_argument('--waist-h', type=float, default=WAIST_H, help='plate underside -> AG-95 disc top')
    ap.add_argument('--flange-d', type=float, default=FLANGE_D)
    ap.add_argument('--flange-t', type=float, default=FLANGE_T)
    ap.add_argument('--body-narrow', type=float, default=BODY_NARROW, help='gripper reach across the jaw axis')
    ap.add_argument('--body-wide', type=float, default=BODY_WIDE, help='gripper reach along the jaw axis')
    ap.add_argument('--hang', type=float, default=None,
                    help='plate underside -> closed jaw tips (default waist-h + %.1f)' % AG95_TIP)
    ap.add_argument('--tip-clear', type=float, default=TIP_CLEAR, help='closed jaw tips above the table top')
    ap.add_argument('--jaw', type=float, default=JAW)
    ap.add_argument('--key-from', type=float, default=KEY_FROM, help='top groove, near wall in from the edge [mm]')
    ap.add_argument('--key-to', type=float, default=KEY_TO, help='top groove, far wall in from the edge [mm]')
    ap.add_argument('--key-depth', type=float, default=0.0,
                    help='key down into the groove [mm]; 0 = no key (12-05); %g = the 12-03 key' % KEY_DEPTH)
    ap.add_argument('--slack', type=float, default=CLAMP_SLACK, help='jaw gap minus the table thickness [mm]')
    ap.add_argument('--neck', type=float, default=NECK_T,
                    help='spine thickness below the foot [mm]; %g = the 12-03 base' % SPINE)
    ap.add_argument('--post-block', action=argparse.BooleanOptionalAction, default=POST_BLOCK,
                    help='block on the foot under the column (12-05)')
    ap.add_argument('--stop-h', type=float, default=STOP_H, help='stop height; 0 = no stops (friction only)')
    ap.add_argument('--axis-out', type=float, default=None,
                    help='table edge -> gripper axis (default: beam end %.0f mm past the edge)' % FORK_EDGE)
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    if a.hang is None:
        a.hang = a.waist_h + AG95_TIP

    d, err, warn = design(a)
    for w in warn:
        print('warning: %s' % w)
    if err:
        for m in err:
            print('ERROR: %s' % m)
        sys.exit(1)
    built, info, rack = {}, {}, []
    for name, (add, cut, slots) in d['parts'].items():
        polys, rings, vol, sub = build(add, cut, slots)
        if not closed(rings):
            sys.exit('ERROR: %s mesh is not closed' % name)
        built[name] = (polys, rings, vol, sub)
        printed, size = print_pose(name, polys)
        ntri = write_stl(os.path.join(a.out, 'ag95_rack_%s.stl' % name), printed, 'ag95_rack %s print' % name)
        info[name] = (vol, size, ntri)
        rack += polys
    write_stl(os.path.join(a.out, 'ag95_rack_assembled.stl'), rack, 'ag95_rack assembled, rack frame mm')
    report(a, d, info)
    if a.preview:
        preview(a, d, built, os.path.join(a.out, 'preview.png'))
        if d['key']:
            key_preview(a, d, built, os.path.join(a.out, 'clamp_key.png'),
                        'AG-95 rack base: key under the top jaw, into the groove in the table top (author, 2026-12-03)')


if __name__ == '__main__':
    main()
