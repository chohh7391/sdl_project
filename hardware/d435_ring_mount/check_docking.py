#!/usr/bin/env python3
"""Clearance from the ring mount (+ D435) to both tool racks along the taught dock paths.

For each slot in scripts/real_cell/tool_rack.yaml, the wrist is put at the slot's docked joints (FR5 FK
from cho_description_fr5) and carried along the approach / exit / entry legs as straight lines with the
attitude held, as tool_change.py does. At every 2 mm the mount (this folder's STL and the camera body
from make_d435_ring_mount.py) is placed at camera_mount_deg about the flange axis, and the nearest rack
surface (hardware/ag95_rack, hardware/stir_tool assembled STLs, placed from the docked tool axis) is
measured. Both surfaces are sampled every 2 mm, so a distance is good to about 1.5 mm.

The MoveIt moves before and after the legs are not checked here: they are planned with the robot model.

    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash
    PYTHONNOUSERSITE=1 python3 check_docking.py [--deg 90 270]
"""
import argparse
import math
import os
import struct
import sys

import numpy as np
import yaml
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'real_cell'))
sys.path.insert(0, HERE)
import flange_path  # noqa: E402
import make_d435_ring_mount as mk  # noqa: E402

TABLE_Z = -0.013
# rack frame -> base: origin on the table's top edge, level with the docked axis (both racks on the +x edge)
AG95_AXIS_OUT = 0.0475      # ag95_rack: gripper axis 47.5 mm outside the edge
AG95_PLATE_Z = 0.2428       # its plate underside over the table top
STIR_AXIS_IN = 0.006        # stir rack: rod axis 6 mm inside the edge
STIR_FACE_Z = 0.193         # docked washer face, base z


def stl(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    return a['v'].reshape(-1, 3, 3).astype(float)


def sample(tris, step=2.0):
    """Points on the triangles, no two neighbours more than `step` apart (same units as tris)."""
    tris = np.asarray(tris, float)
    e = np.stack([np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1), np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1),
                  np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)], 1).max(1)
    ks = np.maximum(1, np.ceil(e / step)).astype(int)
    out = []
    for k in np.unique(ks):
        T = tris[ks == k]
        ij = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)], float) / k
        out.append((T[:, None, 0] + ij[None, :, 0, None] * (T[:, None, 1] - T[:, None, 0])
                    + ij[None, :, 1, None] * (T[:, None, 2] - T[:, None, 0])).reshape(-1, 3))
    return np.concatenate(out)


def box_tris(c):
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    out = []
    for q in f:
        out.append([c[q[0]], c[q[1]], c[q[2]]])
        out.append([c[q[0]], c[q[2]], c[q[3]]])
    return np.array(out, float)


def legs_path(T0, legs, step=0.002):
    """Wrist3 positions from T0 along consecutive base-frame legs, every `step`."""
    p = np.array(T0.translation, float)
    pts = [p.copy()]
    for leg in legs:
        leg = np.asarray(leg, float)
        n = max(1, int(math.ceil(np.linalg.norm(leg) / step)))
        for k in range(1, n + 1):
            pts.append(p + leg * k / n)
        p = p + leg
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--deg', type=float, nargs='+', default=[90.0, 270.0], help='camera_mount_deg to try')
    ap.add_argument('--rack', default=os.path.join(ROOT, 'scripts', 'real_cell', 'tool_rack.yaml'))
    ap.add_argument('--mount-args', default='', help='passed to make_d435_ring_mount (e.g. "--rho 61 --low 137")')
    ap.add_argument('--scan', type=float, default=0.0, help='instead of --deg: every SCAN degrees, worst leg only')
    a = ap.parse_args()
    if a.scan:
        a.deg = [k * a.scan for k in range(int(round(360 / a.scan)))]

    d = mk.design(mk.parse(a.mount_args.split()))
    m = mk.build(d)
    mount = np.array([[m.verts[i] for i in t] for t in m.tris], float)
    pts_mount = np.concatenate([sample(mount), sample(box_tris(d['body']))]) / 1000.0   # m, mount frame

    rack = yaml.safe_load(open(a.rack))
    model, data, fid = flange_path.model_from_urdf(flange_path.urdf_from_xacro())

    def axis_at(T, z):
        """Where the tool axis (wrist3 z) crosses base height z."""
        o, zz = np.array(T.translation), np.array(T.rotation)[:, 2]
        return o + zz * (z - o[2]) / zz[2]

    _, Tag = flange_path.fk(model, data, fid, rack['slots']['ag95']['docked'])
    _, Tst = flange_path.fk(model, data, fid, rack['slots']['stir_rod']['docked'])
    ga = axis_at(Tag, TABLE_Z + AG95_PLATE_Z)
    sa = axis_at(Tst, STIR_FACE_Z)
    racks = {
        'ag95_rack': (os.path.join(ROOT, 'hardware', 'ag95_rack', 'ag95_rack_assembled.stl'),
                      np.array([ga[0] - AG95_AXIS_OUT, ga[1], TABLE_Z])),
        'stir_rack': (os.path.join(ROOT, 'hardware', 'stir_tool', 'stir_rack_assembled.stl'),
                      np.array([sa[0] + STIR_AXIS_IN, sa[1], TABLE_Z])),
    }
    trees = {}
    for name, (path, origin) in racks.items():
        pts = sample(stl(path)) / 1000.0 + origin
        trees[name] = cKDTree(pts)
        print('%s at base (%.3f, %.3f, %.3f)' % (name, *origin))

    print('\nnearest rack surface to the mount or the camera [mm] (min over each leg set)')
    print('%-9s %-9s %6s  %s' % ('slot', 'legs', 'deg', '  '.join('%10s' % n for n in racks)))
    worst = {}
    for slot, s in rack['slots'].items():
        _, T0 = flange_path.fk(model, data, fid, s['docked'])
        R0 = np.array(T0.rotation)
        for legs in ('approach', 'exit', 'entry'):
            if legs not in s:
                continue
            path = legs_path(T0, s[legs])
            for deg in a.deg:
                q = math.radians(deg)
                Rz = np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1]])
                local = pts_mount @ Rz.T + np.array([0, 0, 0.100])         # wrist3 frame
                row = []
                base0 = local @ R0.T
                for name, tree in trees.items():
                    best = 0.05
                    for p in path:
                        dist = tree.query(base0 + p, distance_upper_bound=best)[0]
                        best = min(best, float(dist.min()))
                    row.append(best * 1000)
                    worst[(name, deg)] = min(worst.get((name, deg), 1e9), best * 1000)
                if not a.scan:
                    print('%-9s %-9s %6g  %s' % (slot, legs, deg, '  '.join('%10.1f' % v for v in row)))
    print('\nworst over every slot and leg [mm], by camera_mount_deg:')
    print('%6s  %s' % ('deg', '  '.join('%10s' % n for n in racks)))
    for deg in a.deg:
        print('%6g  %s' % (deg, '  '.join('%10.1f' % worst[(n, deg)] for n in racks)))


if __name__ == '__main__':
    main()
