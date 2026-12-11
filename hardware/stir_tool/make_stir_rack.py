#!/usr/bin/env python3
"""Rack for the stir-rod tool: a table-edge clamp and post, like the AG-95 rack, with its fork.

    python3 make_stir_rack.py --preview
    python3 make_stir_rack.py --tip-clear 30 --preview

It is the AG-95 rack's family (hardware/ag95_rack), and uses that generator's clamp numbers,
prism mesher and STL writer:
- base: the C-clamp on the robot's +x table edge, a foot out past the edge, and the lower post;
- column: the upper post, and at its top a beam that reaches back toward the robot and ends in a fork;
- the two bolt together with M3 screws on a 20 mm pitch, so the fork can be set one or two steps higher.

The seat (author, 2026-12-03; keyhole 2026-12-04). The rod tool (make_stir_tool.py) has a square
plate under the cylinder that carries its washer, like the AG-95 slave's plate, and under the plate
its root narrows at 45 deg from r ROOT_R to r ROD_R_ROOT. The first fork, the AG-95 rack's U-slot
(OLD_SLOT_CLEAR round the root, the plate flat on the fork's top), let the docked tool move 1.5 mm each
way (author, 2026-12-04). Now the fork's top has a keyhole:
- a round hole, narrower than the root by SEAT_FLOAT down its 45 deg: the root rests on the hole's
  top edge and the plate stays SEAT_FLOAT over the fork top. The edge wraps more than half round the
  root, so it holds x as well as y, and after the release the tool settles down the 45 deg into the
  middle under its own weight;
- an entry slot from the beam's end into the hole, ENTRY_CLEAR wider each side than the rod just
  under the root: lifted by LIFT, that part of the rod is all that passes the fork while sliding.
Two low stops at the beam's end stand STOP_H over the fork top, POCKET_CLEAR past the plate's edge,
so the tool cannot slide out without being lifted first (the AG-95 rack's stops). The fork top is
SEAT_FLOAT lower than the U-slot's was, so the washer face, docked, is where it was.

For a column already printed with the U-slot, stir_rack_seat_insert.stl is the same keyhole as a
horseshoe that is glued into that slot, flush with its fork top (the plate then floats SEAT_FLOAT
over the old fork top, and the washer face docks that much higher).

Pick up (undock):
1. The empty master comes straight down onto the washer and locks.
2. It rises by LIFT, so the plate clears the stops.
3. It slides by SLIDE toward the robot (-x), out of the slot.
4. It rises RISE straight up, to where MoveIt takes over.
Put back (dock) is the reverse, and after the release pulse the empty master goes straight up by
APPROACH, the same height.

How high that is: MoveIt plans every move as if the AG-95 hung under the changer, whatever is
really on the flange (scripts/real_cell/TOOL_CHANGE.md 5), over a floor whose top is base z 0.
That model reaches MOVEIT_LOW below the flange face, far below this short rod. So the approach's
top and the exit's end, where MoveIt starts or ends a move, are put high enough for the model to
clear its floor by MOVEIT_MARGIN, with the flange at its lowest (flange->face F_MIN).

The wrist D435, if fitted, hangs 37-82 mm off the tool axis, down to well below the fork. Dock
with it toward the robot (-x): that is the AG-95 rack's docked attitude too (flange +y = base -x,
j6 = j1, near 0), so going from one rack to the other turns no wrist. The post is on the other
side, at +x, where the printed base already puts it (X_PI), so the axis sits over the table.

Rack frame (mm), as for the AG-95 rack:
- Origin: on the table's top edge (where the top meets the edge face), level with the rod axis
  along the edge.
- Axes: +x out of the table, perpendicular to the edge; +z up; +y = z × x. On the robot's +x edge
  these are the base_link axes.
- The rod axis is at (x_a, 0). The fork's top (the tool plate's underside) is at z = z_top.

Writes:
- stir_rack_base.stl, stir_rack_column.stl: the print parts, in their print orientation, bed face
  at z = 0, no supports.
- stir_rack_assembled.stl: both parts at the nominal height, in the rack frame, for the planning
  scene.
- stir_rack_seat_insert.stl: the keyhole for a column printed with the U-slot, flat on the bed.
- preview_rack.png and preview_seat.png, with --preview.
"""
import argparse
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ag = _load('make_ag95_rack', os.path.join(HERE, '..', 'ag95_rack', 'make_ag95_rack.py'))
st = _load('make_stir_tool', os.path.join(HERE, 'make_stir_tool.py'))

# --- the fork: a keyhole for the rod's root, and the AG-95 rack's stops -----------------------
SEAT_FLOAT = 0.5              # plate underside over the fork top, the root's 45 deg on the hole's edge
ENTRY_CLEAR = 1.0             # rod just under the root -> entry slot wall, each side, while sliding
SEAT_SEG = 96                 # chords on the seat hole, vertices on the circle (0.005 short at r 9.5)
POCKET_CLEAR = ag.POCKET_CLEAR  # plate edge -> stop
STOP_H = ag.STOP_H            # stop height above the seat (kept below the plate's top face)
STOP_W = ag.STOP_W            # stop length along the exit
LIFT_CLEAR = ag.LIFT_CLEAR    # plate underside over the stops while sliding
BEAM_T = 12.0                 # the beam's thickness under the seat
POST_GAP = 4.0                # tool plate's edge -> post's inner face, at +x
EXIT_CLEAR = 5.0              # rod past the beam's end before the next leg
LEG_ROUND = 5.0               # approach and rise are rounded up to this [mm]
ARC_SEG = 48                  # chords on the insert's half-circle

# --- the insert, for a column printed with the first fork's U-slot ---------------------------
OLD_SLOT_CLEAR = ag.SLOT_CLEAR  # that U-slot: half-circle r = root r + this, parallel walls to the beam end
INSERT_CLEAR = 0.2            # insert's outside -> that slot's wall, each side; the glue fills it

# --- placement -----------------------------------------------------------------------------
X_PI = 29.0          # post's inner face, out from the table edge: where the printed base puts the post
HALF_W = 30.0        # rack half width along the edge
TIP_CLEAR = 30.0     # rod tip above the table top, docked: it slides out over the table
TIP_MIN = ag.TIP_MIN # lowest bolt step offered: the tip this far over the table top (the foot is 8)

# --- clamp: the AG-95 rack's, but no key and a tighter jaw gap (author, 2026-12-03) -----------
CLAMP_SLACK = 1.0    # jaw gap = table + this: 0.5 tighter than the AG-95 rack's 1.5, in place of its key
KEY_DEPTH = 0.0      # no key under the top jaw; --key-depth 6.5 gives the AG-95 rack's

# --- MoveIt's handover height (see the docstring) ------------------------------------------
# The jaw sweep of its AG-95 model with the changer (fr5_stage1.config.yaml tool_changer length
# 0.1708) and the D435 ring (camera_mount_deg set) is 0.4756 m below wrist3_link, which is 0.100
# above the flange face: measured on the xacro description with pinocchio, 2026-12-03.
MOVEIT_LOW = 375.6   # MoveIt's gripper model, lowest point below the flange face [mm]
MOVEIT_FLOOR_Z = 0.0 # top of MoveIt's floor box, base z [m] (cho_moveit_fr5 planning_scene.yaml)
MOVEIT_MARGIN = 20.0 # [mm]

# --- the wrist D435 ------------------------------------------------------------------------
# Boxes in the flange-face frame (mm; z along the tool, away from the flange) with the mount's arm
# at azimuth 0: arm, stalk, camera (hardware/fr5_d435_mount, as the cuTAMP flange patch models it).
CAM_BOXES = (((48, -47, -2), (74, 47, 12)), ((59, -42, 8), (74, 37, 107)), ((34, -69, 103), (74, 34, 138)))
CAMERA_DEG = 90.0    # fr5_stage1.config.yaml tool_changer.camera_mount_deg: the arm toward flange +y


def tool_numbers(reach):
    """The rod tool, from make_stir_tool's own design, in tool z (mm, down from the washer face)."""
    ns = st.parse([])
    ns.reach = reach
    return st.design(ns, st.PICK)


def camera_boxes(x_a, flange_z):
    """The D435 boxes in the rack frame, docked: flange face at (x_a, 0, flange_z), flange +y = -x, +x = -y."""
    c, s = math.cos(math.radians(CAMERA_DEG)), math.sin(math.radians(CAMERA_DEG))
    out = []
    for lo, hi in CAM_BOXES:
        pts = []
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    fx, fy = c * x - s * y, s * x + c * y          # turned to the mount's azimuth
                    pts.append((x_a - fy, -fx, flange_z - z))
        out.append(tuple(f(p[i] for p in pts) for i in range(3) for f in (min, max)))
    return out


def box_gap(a, b):
    """Distance between two boxes (x0, x1, y0, y1, z0, z1); 0 if they touch or overlap."""
    return math.sqrt(sum(max(0.0, b[2 * i] - a[2 * i + 1], a[2 * i] - b[2 * i + 1]) ** 2 for i in range(3)))


def design(a):
    """Numbers and the boxes and hole of each part. Returns (d, errors, warnings)."""
    err, warn = [], []
    t = tool_numbers(a.reach)
    seat_z = t['z_pb'] + SEAT_FLOAT                # the fork's top, below the washer face
    reach = t['reach']
    plate = t['plate']
    cone_h = t['z_root'] - t['z_pb']               # the root's 45 deg, its height under the plate
    seat_r = t['root_r'] - SEAT_FLOAT * (t['root_r'] - st.ROD_R_ROOT) / cone_h   # the hole the root rests on
    entry = st.ROD_R_ROOT + ENTRY_CLEAR            # entry slot, half width
    stop_h = min(STOP_H, t['plate_t'] - 0.8)
    lift = stop_h + LIFT_CLEAR
    if st.ROD_R_TIP > st.ROD_R_ROOT:
        err.append('the rod widens below its root (r %g -> %g): the entry slot is sized for r %g'
                   % (st.ROD_R_ROOT, st.ROD_R_TIP, st.ROD_R_ROOT))
    if entry > seat_r - 0.5:
        err.append('entry slot half width %.1f leaves the seat hole (r %.2f) no edge beside it' % (entry, seat_r))
    wrap = 360.0 - 2.0 * math.degrees(math.asin(min(1.0, entry / seat_r)))   # the hole's edge round the root
    slide_gap = SEAT_FLOAT + lift - cone_h         # the root's 45 deg over the fork top while sliding
    if slide_gap < 0.5:
        err.append('lifted %.1f, the root\'s 45 deg comes %.1f over the fork top: it would hit the entry slot'
                   % (lift, slide_gap))
    u_end = plate / 2 + POCKET_CLEAR + STOP_W      # axis -> beam end, toward the robot
    if a.axis_out is None:
        x_pi = X_PI
        x_a = x_pi - plate / 2 - POST_GAP
    else:
        x_a = a.axis_out
        x_pi = x_a + plate / 2 + POST_GAP          # post, inner face
    x_pm = x_pi + ag.COL_T                         # column | base joint
    x_po = x_pm + ag.STUB_T                        # post, outer face
    if x_pi < ag.SPINE + 2.0:
        err.append('the post (inner face %.1f) runs into the clamp spine (%g)' % (x_pi, ag.SPINE))
    if entry + 1.0 > plate / 2 - 2.0 - 3.0:
        err.append('entry slot half width %.1f leaves no stops beside it under a %g plate' % (entry, plate))
    z_top = a.tip_clear + reach - seat_z           # fork top above the table top
    hang = reach - seat_z                          # fork top -> rod tip
    slide = u_end + t['root_r'] + EXIT_CLEAR
    flange_z = z_top + seat_z + st.F_MIN           # flange face, docked, at its lowest (rack z, mm)
    need = MOVEIT_FLOOR_Z * 1000.0 + MOVEIT_LOW + MOVEIT_MARGIN - (ag.TABLE_Z * 1000.0 + flange_z)
    approach = max(80.0, LEG_ROUND * math.ceil(need / LEG_ROUND))
    rise = approach - lift
    ay0, ay1 = -a.half_w, a.half_w
    gap = a.table_t + a.slack
    if a.slack <= 0.0:
        err.append('jaw slack %g: the clamp would not go on a %g table' % (a.slack, a.table_t))
    if ag.SCREW_LEN - ag.T_BOT < a.slack + 1.0:
        warn.append('M5x%.0f reaches only %.1f into a %.1f slack' % (ag.SCREW_LEN, ag.SCREW_LEN - ag.T_BOT, a.slack))
    z_bot = -gap - ag.T_BOT
    if a.tip_clear < ag.T_TOP + 10.0:
        warn.append('rod tip only %.0f over the table top, %.0f over the clamp jaw' % (a.tip_clear, a.tip_clear - ag.T_TOP))
    if a.half_w - 14.0 - ag.NUT_POCKET / 2 < 2.0 or 14.0 - ag.NUT_POCKET / 2 < 2.0:
        err.append('half width %g leaves no room for the clamp screws' % a.half_w)
    big = 1.0

    base_rows = [ag.ROW0 + ag.PITCH * k for k in range(ag.BASE_ROWS)]
    col_rows = base_rows[:ag.COL_ROWS]
    col_bot = col_rows[0] - 10.0
    stub_top = base_rows[-1] + 12.0
    if stub_top > z_top - BEAM_T - 5.0:
        err.append('the base post (to %.0f) reaches the beam (from %.0f)' % (stub_top, z_top - BEAM_T))
    bolt_ys = (ay0 + ag.BOLT_INSET, ay1 - ag.BOLT_INSET)
    steps = []
    for m in range(-ag.COL_ROWS, ag.BASE_ROWS + 1):
        n = len({round(r + ag.PITCH * m, 6) for r in col_rows} & {round(r, 6) for r in base_rows})
        if n >= 2 and col_bot + ag.PITCH * m >= ag.T_TOP + 2.0 and a.tip_clear + ag.PITCH * m >= TIP_MIN:
            steps.append((m, z_top + ag.PITCH * m, a.tip_clear + ag.PITCH * m, n))

    def hole_x(x0, x1, z, y, w):
        h = w / 2
        return (x0, x1, y - h, y + h, z - h, z + h)

    base_add = [
        (-a.jaw, ag.SPINE, ay0, ay1, 0.0, ag.T_TOP),               # top jaw, on the table
        (0.0, ag.SPINE, ay0, ay1, z_bot, ag.T_TOP),                # spine, down the edge face
        (-a.jaw, ag.SPINE, ay0, ay1, z_bot, -gap),                 # bottom jaw, under the table
        (0.0, x_po, ay0, ay1, -ag.FOOT_DOWN, ag.T_TOP),            # foot, out past the edge
        (x_pm, x_po, ay0, ay1, 0.0, stub_top),                     # lower post
    ] + ag.clamp_key(a, ay0, ay1, err)                             # key into the table top's groove
    base_cut = []
    xs_ = -a.jaw + ag.SCREW_INSET
    for ys_ in (ay0 + 14.0, ay1 - 14.0):
        h, n = ag.SCREW_HOLE / 2, ag.NUT_POCKET / 2
        base_cut.append((xs_ - h, xs_ + h, ys_ - h, ys_ + h, z_bot - big, -gap + big))
        base_cut.append((xs_ - n, xs_ + n, ys_ - n, ys_ + n, -gap - ag.NUT_DEPTH, -gap + big))
    for z in base_rows:
        for y in bolt_ys:
            base_cut.append(hole_x(x_pm - big, x_po + big, z, y, ag.BOLT_HOLE))

    def fork(u0, u1, v0, v1, z0, z1):              # u toward the robot (-x) from the axis, v along y
        return (x_a - u1, x_a - u0, v0, v1, z0, z1)

    col_add = [
        (x_pi, x_pm, ay0, ay1, col_bot, z_top),                    # upper post
        (x_a - u_end, x_pi, ay0, ay1, z_top - BEAM_T, z_top),      # beam, its top the seat
    ]
    if stop_h > 0:
        v0, v1 = entry + 1.0, min(plate / 2 - 2.0, a.half_w - 1.0)
        for vv in ((v0, v1), (-v1, -v0)):
            col_add.append(fork(u_end - STOP_W, u_end, vv[0], vv[1], z_top - 0.5, z_top + stop_h))
    col_cut = []
    for z in col_rows:
        for y in bolt_ys:
            col_cut.append(hole_x(x_pi - big, x_pm + big, z, y, ag.BOLT_HOLE))
            col_cut.append(hole_x(x_pi - big, x_pi + ag.BOLT_NUT_DEPTH, z, y, ag.BOLT_NUT))

    rack_boxes = base_add + col_add
    cams = camera_boxes(x_a, flange_z)
    cam_gap = min(box_gap(c, r) for c in cams for r in rack_boxes)
    if cam_gap < 10.0:
        err.append('the D435 comes within %.1f mm of the rack, docked' % cam_gap)

    # the keyhole: the entry slot from the beam's end to the axis, and the round seat hole
    z_lo, z_hi = z_top - BEAM_T - big, z_top + stop_h + big
    col_cut.append((x_a - u_end - 2 * big, x_a, -entry, entry, z_lo, z_hi))
    hole = [(round(x_a + seat_r * math.cos(2 * math.pi * k / SEAT_SEG), 6),
             round(seat_r * math.sin(2 * math.pi * k / SEAT_SEG), 6)) for k in range(SEAT_SEG)]
    slot = (hole, z_lo, z_hi)

    # the insert: that keyhole as a horseshoe, for the first fork's U-slot (insert frame: axis at x 0,
    # +x toward the post, z 0..BEAM_T with z BEAM_T flush with the fork top)
    old_r = t['root_r'] + OLD_SLOT_CLEAR
    ins_r = old_r - INSERT_CLEAR
    if ins_r - seat_r < 1.2:
        err.append('the insert is only %.2f thick round the seat hole' % (ins_r - seat_r))
    phi = math.asin(entry / seat_r)                # where the entry slot's walls meet the hole
    outline = [(-u_end, -ins_r)]
    outline += [(ins_r * math.cos(th), ins_r * math.sin(th))
                for th in (math.radians(-90.0 + 180.0 * k / ARC_SEG) for k in range(ARC_SEG + 1))]
    outline += [(-u_end, ins_r), (-u_end, entry)]
    n_in = max(8, int(round(SEAT_SEG * (2 * math.pi - 2 * phi) / (2 * math.pi))))
    outline += [(seat_r * math.cos(th), seat_r * math.sin(th))
                for th in (math.pi - phi - (2 * math.pi - 2 * phi) * k / n_in for k in range(n_in + 1))]
    outline += [(-u_end, -entry)]
    insert = [(round(x, 6), round(y, 6)) for x, y in outline]

    d = dict(tool=t, seat_z=seat_z, reach=reach, hang=hang, x_a=x_a, u_end=u_end, seat_r=seat_r, entry=entry,
             wrap=wrap, slide_gap=slide_gap, cone_h=cone_h, old_r=old_r, ins_r=ins_r, insert=insert, stop_h=stop_h,
             lift=lift, x_pi=x_pi, x_pm=x_pm, x_po=x_po, z_top=z_top, slide=slide, gap=gap, z_bot=z_bot,
             steps=steps, flange_z=flange_z, approach=approach, rise=rise, cams=cams, cam_gap=cam_gap,
             base_rows=base_rows, col_rows=col_rows, col_bot=col_bot, stub_top=stub_top,
             parts={'base': (base_add, base_cut, []), 'column': (col_add, col_cut, [slot])})
    return d, err, warn


def ear_clip(poly):
    """Triangles of a simple CCW polygon."""
    idx = list(range(len(poly)))
    tris = []

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    while len(idx) > 3:
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a_, b_, c_ = poly[i0], poly[i1], poly[i2]
            if cross(a_, b_, c_) <= 1e-12:
                continue
            if any(cross(a_, b_, poly[j]) >= -1e-12 and cross(b_, c_, poly[j]) >= -1e-12
                   and cross(c_, a_, poly[j]) >= -1e-12 for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            del idx[k]
            break
        else:
            raise RuntimeError('ear clipping found no ear')
    tris.append(tuple(idx))
    return tris


def extrude(poly, h):
    """A CCW polygon extruded from z 0 to h: outward-facing triangles, and whether the mesh is closed."""
    tris = ear_clip(poly)
    lo = [(x, y, 0.0) for x, y in poly]
    hi = [(x, y, h) for x, y in poly]
    out = [(hi[i], hi[j], hi[k]) for i, j, k in tris] + [(lo[i], lo[k], lo[j]) for i, j, k in tris]
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        out += [(lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i])]
    e = {}
    for t in out:
        for m in range(3):
            k = (t[m], t[(m + 1) % 3])
            e[k] = e.get(k, 0) + 1
    ok = all(c == 1 and e.get((k[1], k[0]), 0) == 1 for k, c in e.items())
    area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n)) / 2
    return out, ok, area * h


def report(a, d, info):
    slide = math.ceil(d['slide'])
    print('rod axis %.1f mm past the table edge (base x %.4f); beam end %.1f past the edge; post %.1f..%.1f'
          % (d['x_a'], ag.EDGE_X + d['x_a'] / 1000, d['x_a'] - d['u_end'], d['x_pi'], d['x_po']))
    print('fork top %.1f above the table top (base z %.4f), %.1f below the washer face (the plate %.1f over it); '
          'rod tip %.1f above the top' % (d['z_top'], ag.TABLE_Z + d['z_top'] / 1000, d['seat_z'], SEAT_FLOAT,
                                          a.tip_clear))
    print('washer face, docked: base z %.4f; flange face = that + flange->face (>= %g mm)'
          % (ag.TABLE_Z + (d['z_top'] + d['seat_z']) / 1000, st.F_MIN))
    print('seat: hole r %.2f in the fork top; the root\'s 45 deg (r %g -> %g) rests on its edge %.1f under the plate, '
          'the %g plate %.1f over the fork top; the edge wraps %.0f deg round the root'
          % (d['seat_r'], d['tool']['root_r'], st.ROD_R_ROOT, SEAT_FLOAT, d['tool']['plate'], SEAT_FLOAT, d['wrap']))
    print('entry slot %.1f wide from the beam end (rod r %g under the root, %.1f each side; lifted %.1f the root\'s '
          '45 deg is %.1f over the fork top); stops %.1f high, %g past the plate\'s edge'
          % (2 * d['entry'], st.ROD_R_ROOT, ENTRY_CLEAR, d['lift'], d['slide_gap'], d['stop_h'], POCKET_CLEAR))
    print('insert for a column with the U-slot (r %.1f, %.1f wide): horseshoe %.1f wide, r %.1f round the post side, '
          '%.1f long, %g thick; %.1f round the seat hole; glued in flush with the fork top, it docks the washer face '
          '%.1f higher' % (d['old_r'], 2 * d['old_r'], 2 * d['ins_r'], d['ins_r'], d['u_end'] + d['ins_r'], BEAM_T,
                           d['ins_r'] - d['seat_r'], SEAT_FLOAT))
    print('heights by bolt row (shift: fork top / rod tip above the table top, rows engaged): '
          + ', '.join('%+d: %.1f / %.1f (%d)' % s for s in d['steps']))
    print('pick up: lock, up %.1f (the plate over the stops), then %.0f mm toward the robot (-x), then up %.0f'
          % (d['lift'], slide, d['rise']))
    print('handover: flange face docked at base z %.4f or higher (flange->face >= %g); approach %.0f and exit end '
          '%.0f mm over it put MoveIt\'s AG-95 model (%.1f below the flange) %.1f over its floor'
          % (ag.TABLE_Z + d['flange_z'] / 1000, st.F_MIN, d['approach'], d['approach'], MOVEIT_LOW,
             ag.TABLE_Z * 1000 + d['flange_z'] + d['approach'] - MOVEIT_LOW - MOVEIT_FLOOR_Z * 1000))
    print('  tool_change.py teach stir_rod --approach 0,0,%g --exit 0,0,%g --exit %g,0,0 --exit 0,0,%g'
          % (d['approach'] / 1000, d['lift'] / 1000, -slide / 1000, d['rise'] / 1000))
    print('D435 (azimuth %g, toward the robot) docked: %.1f mm from the rack at the closest; its lowest point %.1f '
          'over the table top' % (CAMERA_DEG, d['cam_gap'], min(c[4] for c in d['cams'])))
    print('clamp: %.1f gap on a %.1f table, 2 x M5x%.0f from below + nuts; joint: %d x M3x%.0f + nuts'
          % (d['gap'], a.table_t, ag.SCREW_LEN, 2 * ag.COL_ROWS, ag.BOLT_LEN))
    print(ag.key_line(ag.clamp_key(a, -a.half_w, a.half_w, [])))
    for name, (vol, size, ntri) in info.items():
        fit = 'fits' if max(size[0], size[1]) <= ag.PRINTER and size[2] <= ag.PRINTER else 'DOES NOT FIT'
        print('  %-6s %.1f cm^3 (%.0f g PETG solid), print box %.0f x %.0f x %.0f mm (%s %.0f), %d triangles'
              % (name, vol / 1000, vol / 1000 * ag.PETG, *size, fit, ag.PRINTER, ntri))


def preview(a, d, built, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    cols = {'base': '#5b8f5b', 'column': '#3b6ea8'}
    tool_c, ghost_c, table_c, cam_c = '#d08a2e', '#7a7a7a', '#c9c9c9', '#ffc000'
    face = d['z_top'] + d['seat_z']                # washer face, docked, rack z

    def section(ax, plane, val):
        k_ = 1 if plane == 'y' else 0
        o_ = 1 - k_
        for name, (_, _, _, sub) in built.items():
            faces, gx, gy, gz, fstate = sub
            for (corners, _, _), stt in zip(faces, fstate):
                if not any(stt):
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
                    if stt[k]:
                        ax.add_patch(Rectangle((lo, gz[k]), hi - lo, gz[k + 1] - gz[k], fc=cols[name],
                                               ec=cols[name], lw=0.3))

    def rod(ax, c, dz, style, col, alpha, camera):
        prof = d['tool']['outline']
        xs = [c + r for r, _ in prof] + [c - r for r, _ in reversed(prof)]
        zs = [face + dz - z for _, z in prof] + [face + dz - z for _, z in reversed(prof)]
        ax.add_patch(Polygon(list(zip(xs, zs)), closed=True, fill=style == '-', fc=col, ec=col, alpha=alpha,
                             ls=style, lw=1.0))
        od = d['tool']['od']
        ax.add_patch(Rectangle((c - od / 2, face + dz - d['tool']['thick']), od,
                               d['tool']['thick'], fill=style == '-', fc='#7f7f7f', ec='#7f7f7f',
                               alpha=alpha, ls=style))
        ax.add_patch(Rectangle((c - st.RIM_OD / 2, face + dz), st.RIM_OD, st.F_MIN, fill=False, ec='#c00000', ls='--',
                               lw=1.0, alpha=alpha))
        if camera:
            fl = face + dz + st.F_MIN
            ax.add_patch(Rectangle((c - 74, fl - 138), 40, 35, fc=cam_c, ec='#b08000', alpha=0.5 * alpha, ls=style))

    fig = plt.figure(figsize=(15, 11))
    fig.suptitle('Stir-rod rack: base (green) + column (blue) at the nominal height, rod tool %s docked '
                 '(D435 toward the robot, flange->face %g)' % (st.PICK, st.F_MIN), fontsize=11)

    ax = fig.add_subplot(2, 2, 1)
    ax.add_patch(Rectangle((-140, -a.table_t), 140, a.table_t, fc=table_c, ec='none'))
    ax.text(-135, -a.table_t / 2, 'table %.0f' % a.table_t, va='center', fontsize=8)
    section(ax, 'y', d['entry'] + 3.0)
    rod(ax, d['x_a'], 0, '-', tool_c, 0.7, True)
    rod(ax, d['x_a'] - d['slide'], d['lift'], '--', ghost_c, 0.9, False)
    ax.annotate('', xy=(d['x_a'] - d['slide'], face + 45), xytext=(d['x_a'], face + 45),
                arrowprops=dict(arrowstyle='->', color='k'))
    ax.text(d['x_a'] - d['slide'] / 2, face + 49, 'up %.0f, toward the robot %.0f, up %.0f'
            % (d['lift'], math.ceil(d['slide']), d['rise']), ha='center', fontsize=8)
    ax.axvline(d['x_a'], color='k', lw=0.5, ls=':')
    ax.text(d['x_a'] + 3, a.tip_clear - 8, 'rod tip %.0f above the table' % a.tip_clear, fontsize=8)
    ax.set_title('section y = %.1f (through a stop); robot to the left; red dashes: master'
                 % (d['entry'] + 3.0), fontsize=10)
    ax.set_xlim(-140, d['x_po'] + 25)
    ax.set_ylim(-55, face + 60)
    ax.set_aspect('equal')
    ax.set_xlabel('x: out of the table [mm]')
    ax.set_ylabel('z: up from the table top [mm]')

    ax = fig.add_subplot(2, 2, 2)
    section(ax, 'y', 0.01)
    rod(ax, d['x_a'], 0, '-', tool_c, 0.7, False)
    ax.set_title('the seat, section y = 0 (through the slot): the root\'s 45 deg on the hole\'s edge, the plate '
                 '%.1f over the fork top' % SEAT_FLOAT, fontsize=10)
    ax.set_xlim(d['x_a'] - 60, d['x_po'] + 5)
    ax.set_ylim(d['z_top'] - 30, face + 15)
    ax.set_aspect('equal')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('z [mm]')

    ax = fig.add_subplot(2, 2, 3)
    ax.add_patch(Rectangle((-140, -150), 140, 300, fc=table_c, ec='none'))
    for name in ('base', 'column'):
        faces, gx, gy, gz, fstate = built[name][3]
        for (corners, _, _), stt in zip(faces, fstate):
            ks = [k for k in range(len(gz) - 1) if stt[k]]
            if not ks:
                continue
            top = gz[ks[-1] + 1]
            col = cols[name] if (name == 'column' or top > ag.T_TOP + 0.1) else '#9cc29c'
            ax.add_patch(Polygon([(gx[p[0]], gy[p[1]]) for p in corners], closed=True, fc=col, ec=col, lw=0.2))
    hp = d['tool']['plate'] / 2
    ax.add_patch(Rectangle((d['x_a'] - hp, -hp), 2 * hp, 2 * hp, fill=False, ec=tool_c, lw=1.2, ls='--'))
    ax.add_patch(Circle((d['x_a'], 0), d['tool']['root_r'], fill=False, ec=tool_c, lw=1.5))
    ax.add_patch(Circle((d['x_a'], 0), d['tool']['od'] / 2, fill=False, ec='#7f7f7f', lw=1, ls='--'))
    ax.add_patch(Circle((d['x_a'], 0), st.RIM_OD / 2, fill=False, ec='#c00000', lw=1, ls='--'))
    ax.add_patch(Rectangle((d['x_a'] - 74, -69), 40, 103, fc=cam_c, ec='#b08000', alpha=0.5))
    ax.text(d['x_a'] - 72, 38, 'D435 (camera_mount_deg 90,\nflange +y toward -x)', fontsize=7)
    ax.add_patch(FancyArrowPatch((d['x_a'], 0), (d['x_a'] - d['slide'], 0), arrowstyle='->', mutation_scale=15,
                                 color='k'))
    ax.text(-135, 125, 'table (robot this way)', fontsize=8)
    ax.set_title('top view: tool plate (orange dashes), washer (grey), master rim (red), D435 (yellow)', fontsize=10)
    ax.set_xlim(-140, d['x_po'] + 25)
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
            n = ag.normal(q[0], q[1], q[2])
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
    ax.view_init(elev=28, azim=-130)
    ax.set_title('rack frame, assembled (robot toward -x)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def preview_seat(a, d, path):
    """The keyhole close up: top view, a section across the slot, and the insert in the old U-slot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon, Circle, Arc

    t = d['tool']
    beam_c, tool_c, plate_c = '#3b6ea8', '#d08a2e', '#e6b36a'
    rr, r7, sr, en, ue = t['root_r'], st.ROD_R_ROOT, d['seat_r'], d['entry'], d['u_end']
    hp = t['plate'] / 2
    wrap_deg = d['wrap'] / 2
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.2))
    fig.suptitle('Stir-rod fork, keyhole seat: the root\'s 45 deg rests on the hole\'s edge, the plate %.1f over the '
                 'fork top' % SEAT_FLOAT, fontsize=12)

    # top view of the new fork's end (axis at 0, robot toward -x)
    ax = axs[0]
    ax.add_patch(Rectangle((-ue, -a.half_w), ue + hp + POST_GAP, 2 * a.half_w, fc=beam_c, ec='none', alpha=0.85))
    ax.add_patch(Rectangle((-ue - 1, -en), ue + 1, 2 * en, fc='white', ec='none'))
    ax.add_patch(Circle((0, 0), sr, fc='white', ec='none'))
    for v in (1, -1):
        y0, y1 = sorted((v * (en + 1.0), v * min(hp - 2.0, a.half_w - 1.0)))
        ax.add_patch(Rectangle((-ue, y0), STOP_W, y1 - y0, fc='#1f3f66', ec='none'))
    ax.add_patch(Arc((0, 0), 2 * sr, 2 * sr, theta1=-wrap_deg, theta2=wrap_deg, ec='#c00000', lw=2.5))
    ax.add_patch(Circle((0, 0), rr, fill=False, ec=tool_c, lw=1.2, ls='--'))
    ax.add_patch(Circle((0, 0), r7, fill=False, ec=tool_c, lw=1.2))
    ax.add_patch(Rectangle((-hp, -hp), 2 * hp, 2 * hp, fill=False, ec=tool_c, lw=1.0, ls=':'))
    ax.text(0, -sr - 4.5, 'red: the hole\'s edge the root rests on (r %.2f), %.0f deg round it' % (sr, d['wrap']),
            ha='center', fontsize=8, color='#c00000')
    ax.text(-ue + 1, en + 1.5, 'entry slot %.0f wide' % (2 * en), fontsize=8)
    ax.text(-ue + 0.5, -a.half_w + 1.5, 'stops', fontsize=8, color='white')
    ax.text(rr + 1, rr - 2, 'root r %g at the plate (dashes)\nrod r %g under the 45 deg' % (rr, r7), fontsize=8,
            color='#8a5a10')
    ax.set_title('top view of the fork top (robot toward -x)', fontsize=10)
    ax.set_xlim(-ue - 3, hp + POST_GAP + 2)
    ax.set_ylim(-a.half_w - 9, a.half_w + 3)
    ax.set_aspect('equal')
    ax.set_xlabel('x from the rod axis [mm]')
    ax.set_ylabel('y [mm]')

    # section across the slot through the axis (plane x = axis): both edges hold the root
    ax = axs[1]
    for v in (1, -1):
        x0, x1 = sorted((v * sr, v * a.half_w))
        ax.add_patch(Rectangle((x0, -BEAM_T), x1 - x0, BEAM_T, fc=beam_c, ec='none'))
    fl = SEAT_FLOAT
    prof = [(hp, fl + t['plate_t']), (hp, fl), (rr, fl), (r7, fl - d['cone_h']), (r7, -BEAM_T - 4)]
    pts = prof + [(-x, z) for x, z in reversed(prof)]
    ax.add_patch(Polygon(pts, closed=True, fc=plate_c, ec='#8a5a10', lw=1.0, alpha=0.9))
    for v in (1, -1):
        ax.plot([v * sr], [0], 'o', color='#c00000', ms=6)
    ax.annotate('', xy=(hp - 6, 0), xytext=(hp - 6, fl), arrowprops=dict(arrowstyle='<->', lw=1.0))
    ax.text(hp - 5, fl / 2 - 1.2, '%.1f' % fl, fontsize=9)
    ax.text(0, -BEAM_T - 7, 'below the edge the rod clears the hole; sliding in or out, only r %g passes the '
            'entry slot (%.1f each side)' % (r7, ENTRY_CLEAR), ha='center', fontsize=8)
    ax.text(0, fl + t['plate_t'] + 1.5, 'plate', ha='center', fontsize=9)
    ax.set_title('section across the slot, through the axis: red = contact', fontsize=10)
    ax.set_xlim(-a.half_w - 2, a.half_w + 2)
    ax.set_ylim(-BEAM_T - 10, fl + t['plate_t'] + 5)
    ax.set_aspect('equal')
    ax.set_xlabel('y [mm]')
    ax.set_ylabel('z from the fork top [mm]')

    # the insert in the old U-slot
    ax = axs[2]
    ax.add_patch(Rectangle((-ue, -a.half_w), ue + hp + POST_GAP, 2 * a.half_w, fc=beam_c, ec='none', alpha=0.35))
    old = [(-ue - 1, -d['old_r'])] + [(d['old_r'] * math.cos(math.radians(th)), d['old_r'] * math.sin(math.radians(th)))
                                      for th in range(-90, 91, 5)] + [(-ue - 1, d['old_r'])]
    ax.add_patch(Polygon(old, closed=True, fc='white', ec='k', lw=0.8, ls='--'))
    ax.add_patch(Polygon(d['insert'], closed=True, fc='#7aa86a', ec='#2f5a24', lw=1.0))
    ax.add_patch(Arc((0, 0), 2 * sr, 2 * sr, theta1=-wrap_deg, theta2=wrap_deg, ec='#c00000', lw=2.0))
    ax.text(0, d['old_r'] + 2, 'old U-slot r %.1f (dashes); insert %.1f wide, %.1f long, %g thick'
            % (d['old_r'], 2 * d['ins_r'], ue + d['ins_r'], BEAM_T), ha='center', fontsize=8)
    ax.text(0, -d['old_r'] - 4, 'glued in flush with the fork top; %.1f round the hole' % (d['ins_r'] - sr),
            ha='center', fontsize=8)
    ax.set_title('stir_rack_seat_insert.stl (green) in a column already printed', fontsize=10)
    ax.set_xlim(-ue - 3, hp + POST_GAP + 2)
    ax.set_ylim(-a.half_w - 9, a.half_w + 3)
    ax.set_aspect('equal')
    ax.set_xlabel('x from the rod axis [mm]')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--table-t', type=float, default=ag.TABLE_T)
    ap.add_argument('--jaw', type=float, default=ag.JAW)
    ap.add_argument('--key-from', type=float, default=ag.KEY_FROM, help='top groove, near wall in from the edge')
    ap.add_argument('--key-to', type=float, default=ag.KEY_TO, help='top groove, far wall in from the edge')
    ap.add_argument('--key-depth', type=float, default=KEY_DEPTH, help='key down into the groove; 0 = no key')
    ap.add_argument('--slack', type=float, default=CLAMP_SLACK, help='jaw gap minus the table thickness [mm]')
    ap.add_argument('--axis-out', type=float, default=None,
                    help='table edge -> rod axis [mm]; default: the post where the printed base puts it')
    ap.add_argument('--half-w', type=float, default=HALF_W, help='rack half width along the edge [mm]')
    ap.add_argument('--tip-clear', type=float, default=TIP_CLEAR, help='rod tip above the table top [mm]')
    ap.add_argument('--reach', type=float, default=None, help='the rod tool as printed, if not the default')
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--out', default=HERE)
    a = ap.parse_args()

    d, err, warn = design(a)
    for w in warn:
        print('warning: %s' % w)
    if err:
        for m in err:
            print('ERROR: %s' % m)
        sys.exit(1)
    built, info, rack = {}, {}, []
    for name, (add, cut, slots) in d['parts'].items():
        polys, rings, vol, sub = ag.build(add, cut, slots)
        if not ag.closed(rings):
            sys.exit('ERROR: %s mesh is not closed' % name)
        built[name] = (polys, rings, vol, sub)
        printed, size = ag.print_pose(name, polys)
        ntri = ag.write_stl(os.path.join(a.out, 'stir_rack_%s.stl' % name), printed, 'stir_rack %s print' % name)
        info[name] = (vol, size, ntri)
        rack += polys
    ag.write_stl(os.path.join(a.out, 'stir_rack_assembled.stl'), rack, 'stir_rack assembled, rack frame mm')
    ins, ok, vol = extrude(d['insert'], BEAM_T)
    if not ok:
        sys.exit('ERROR: the insert mesh is not closed')
    xs_ = [p[0] for t_ in ins for p in t_]
    ys_ = [p[1] for t_ in ins for p in t_]
    c_ = ((min(xs_) + max(xs_)) / 2, (min(ys_) + max(ys_)) / 2)
    ins = [[(p[0] - c_[0], p[1] - c_[1], p[2]) for p in t_] for t_ in ins]
    ntri = ag.write_stl(os.path.join(a.out, 'stir_rack_seat_insert.stl'), ins, 'stir_rack seat insert print')
    info['insert'] = (vol, (max(xs_) - min(xs_), max(ys_) - min(ys_), BEAM_T), ntri)
    report(a, d, info)
    if a.preview:
        preview(a, d, built, os.path.join(a.out, 'preview_rack.png'))
        preview_seat(a, d, os.path.join(a.out, 'preview_seat.png'))


if __name__ == '__main__':
    main()
