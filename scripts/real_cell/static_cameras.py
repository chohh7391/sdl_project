#!/usr/bin/env python3
"""Where each STANDING camera is, from one look at the tag board at a known spot.

    PYTHONNOUSERSITE=1 python3 static_cameras.py \\
        --camera side_1=/side_1/detections=/side_1/left/camera_info \\
        --camera side_2=/side_2/detections=/side_2/side_2/infra1/camera_info
    options: --center X,Y  --yaw DEG  --table-z M  --seconds S  --extrinsics FILE

The full procedure (cho_camera_calibration README: record_board_views.py +
solve_hand_eye.py) solves the board's pose and the wrist camera together, from
ten arm poses, because a hand-taped board was found 48 mm from where it was
believed to be. This is the shortcut for when the wrist camera is off the arm:
the board is put down by board_place.py, the robot pointing at its corner
crosses, at the spot every hand-eye solve from 2026-09-22 to 10-03 found it
(base (0.349, -0.005), yaw 0, on the bench at z -0.013). That makes the board
pose an input, good to about a millimetre and a few tenths of a degree, and
each camera is then one PnP over every board corner it sees:

    base -> optical  =  base -> board  *  (optical -> board)^-1

Both outputs are printed: the OPTICAL frame (camera_info's frame_id) and the
driver's ROOT frame that camera_extrinsics.yaml names (side_1_mount,
side_2_link), composed through the driver's own static TF chain. With the old
extrinsic still published, the change from it is printed too. Nothing is
written: paste the root pose into ros2_cell_ws sdl_cell_bringup
config/real/camera_extrinsics.yaml after reading the checks.

The detectors have to be looking for the board, not for the vessels: start them
against cho_camera_calibration's config/board_detect.yaml (its README says why).
Board geometry, corner conventions and PnP are solve_hand_eye.py's own, loaded
from the installed package so the two cannot drift apart.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml

DEFAULT_CENTER = (0.349, -0.005)     # board_place.py BOARD_CENTER
DEFAULT_TABLE_Z = -0.013             # board_place.py TABLE_Z
CELL_EXTRINSICS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ros2_cell_ws', 'src',
                               'sdl_cell_bringup', 'config', 'real', 'camera_extrinsics.yaml')


# The bench's board since 2026-12-10 (a 1.05x reprint, 73.5 mm tags; cho_camera_calibration's
# tag_board_70mm.yaml describes the sheet it replaced).
BOARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'board_73p5mm.yaml')

def load_solver():
    """solve_hand_eye.py's functions, without running its main()."""
    from ament_index_python.packages import get_package_share_directory, get_package_prefix
    candidates = [os.path.join(get_package_share_directory('cho_camera_calibration'), 'scripts', 'solve_hand_eye.py'),
                  os.path.join(get_package_prefix('cho_camera_calibration'), 'lib', 'cho_camera_calibration',
                               'solve_hand_eye.py')]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        sys.exit('solve_hand_eye.py not found under %s' % candidates)
    src = open(path, encoding='utf-8').read()
    head, sep, tail = src.rpartition('\nmain()')
    if not sep or tail.strip():
        sys.exit('%s no longer ends in a bare main() call: update load_solver()' % path)
    ns = {'__name__': 'solve_hand_eye_lib'}
    exec(compile(head, path, 'exec'), ns)
    return ns


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def tf_matrix(t):
    from_q = t.transform.rotation
    q = np.array([from_q.x, from_q.y, from_q.z, from_q.w])
    x, y, z, w = q / np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    p = t.transform.translation
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--camera', action='append', required=True, metavar='NAME=DETECTIONS=CAMERA_INFO',
                    help='one standing camera; repeat for each')
    ap.add_argument('--center', default='%r,%r' % DEFAULT_CENTER, help='board origin in base_link, X,Y [m]')
    ap.add_argument('--yaw', type=float, default=0.0, help='board x from base x [deg], as board_place.py placed it')
    ap.add_argument('--table-z', type=float, default=DEFAULT_TABLE_Z, help='the paper surface in base_link [m]')
    ap.add_argument('--seconds', type=float, default=5.0, help='how long to collect corners')
    ap.add_argument('--extrinsics', default=CELL_EXTRINSICS, help='to name each camera\'s root frame')
    ap.add_argument('--board', default=BOARD,
                    help='the board geometry, measured (tag_board_70mm.yaml\'s schema); default the 2026-12-10 '
                         'reprint, 73.5 mm tags. The beaker tags are a different size and do not enter here')
    a = ap.parse_args()

    cams = []
    for item in a.camera:
        parts = item.split('=')
        if len(parts) != 3 or not all(parts):
            sys.exit('--camera wants NAME=DETECTIONS_TOPIC=CAMERA_INFO_TOPIC, got %r' % item)
        cams.append(parts)
    cx, cy = (float(v) for v in a.center.split(','))
    Z = np.eye(4)
    Z[:3, :3], Z[:3, 3] = rz(math.radians(a.yaw)), [cx, cy, a.table_z]
    roots = {t['name']: t for t in (yaml.safe_load(open(a.extrinsics)) or {}).get('transforms', [])}

    lib = load_solver()
    spec = yaml.safe_load(open(a.board))
    centres = lib['board_points'](spec)
    orders = lib['corner_orders'](spec['tag_size_m'] / 2.0)

    import rclpy
    from apriltag_msgs.msg import AprilTagDetectionArray
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo
    from tf2_ros import Buffer, TransformListener
    rclpy.init()
    node = rclpy.create_node('static_cameras')
    buffer = Buffer()
    TransformListener(buffer, node)
    info, rows = {}, {name: {} for name, _, _ in cams}

    def on_det(name, msg):
        for det in msg.detections:
            if int(det.id) in centres:
                rows[name].setdefault(str(det.id), []).append([[c.x, c.y] for c in det.corners])

    for name, det_topic, info_topic in cams:
        node.create_subscription(AprilTagDetectionArray, det_topic, lambda m, n=name: on_det(n, m),
                                 qos_profile_sensor_data)
        node.create_subscription(CameraInfo, info_topic, lambda m, n=name: info.setdefault(n, m),
                                 qos_profile_sensor_data)
    end = time.time() + a.seconds
    while rclpy.ok() and (time.time() < end or len(info) < len(cams)) and time.time() < end + 10.0:
        rclpy.spin_once(node, timeout_sec=0.1)

    corners, K = {}, {}
    for name, det_topic, info_topic in cams:
        if name not in info:
            print('%s: no camera_info on %s' % (name, info_topic))
            continue
        k = info[name].k
        K[name] = np.array([[k[0], 0.0, k[2]], [0.0, k[4], k[5]], [0.0, 0.0, 1.0]])
        corners[name] = {t: np.median(np.array(v), axis=0).tolist() for t, v in rows[name].items() if len(v) > 3}
        print('%s: board tags seen %s over %.0f s (%s)' % (
            name, sorted(int(t) for t in corners[name]) or 'NONE', a.seconds, det_topic))
    usable = [n for n in corners if len(corners[n]) >= 2]
    if not usable:
        sys.exit('no camera saw at least two board tags: are the detectors running on board_detect.yaml?')

    # The corner order the detector uses, settled on the data as solve_hand_eye.py does.
    scores = []
    for index, order in enumerate(orders):
        errs = [lib['board_pnp'](corners[n], K[n], order, centres)[1] for n in usable]
        errs = [e for e in errs if e is not None]
        scores.append((float(np.mean(errs)) if errs else 1e9, index))
    scores.sort()
    order = orders[scores[0][1]]
    print('corner order %d reprojects at %.3f px, next best %.1f px\n' % (scores[0][1], scores[0][0], scores[1][0]))

    print('board (input): base (%.4f, %.4f, %.4f), yaw %+.2f deg; %s: tags %.1f mm on a %.2f mm pitch'
          % (cx, cy, a.table_z, a.yaw, os.path.basename(a.board), 1000 * spec['tag_size_m'], 1000 * spec['pitch_m']))
    for name in usable:
        T, err = lib['board_pnp'](corners[name], K[name], order, centres)
        if T is None:
            print('\n%s: PnP failed' % name)
            continue
        optical = info[name].header.frame_id
        base_opt = Z @ np.linalg.inv(T)
        q = lib['R_to_quat'](base_opt[:3, :3])
        print('\n%s: %d tags, reprojection %.3f px, %.3f m from the board centre' % (
            name, len(corners[name]), err, np.linalg.norm(T[:3, 3])))
        print('  base_link -> %s (optical):' % optical)
        print('    xyz: [%.5f, %.5f, %.5f]  quaternion: [%.6f, %.6f, %.6f, %.6f]' % (*base_opt[:3, 3], *q))
        entry = roots.get(name)
        if entry is None:
            print('  (%s is not in %s: no root frame to compose to)' % (name, a.extrinsics))
            continue
        root = entry['child_frame']
        try:
            root_opt = tf_matrix(buffer.lookup_transform(root, optical, rclpy.time.Time()))
        except Exception as e:
            print('  %s -> %s not on TF (%s): is the driver publishing its static frames?' % (root, optical, e))
            continue
        base_root = base_opt @ np.linalg.inv(root_opt)
        q = lib['R_to_quat'](base_root[:3, :3])
        print('  for camera_extrinsics.yaml, %s -> %s:' % (entry['parent_frame'], root))
        print('    xyz: [%.5f, %.5f, %.5f]' % tuple(base_root[:3, 3]))
        print('    quaternion: [%.6f, %.6f, %.6f, %.6f]' % tuple(q))
        old = np.eye(4)
        old[:3, :3] = lib['quat_to_R'](np.array(entry['quaternion'], float))
        old[:3, 3] = entry['xyz']
        print('    change from the file: %.1f mm, %.2f deg' % (
            1000 * np.linalg.norm(base_root[:3, 3] - old[:3, 3]), angle_deg(old[:3, :3].T @ base_root[:3, :3])))
    node.destroy_node()
    rclpy.shutdown()
    print('\nChecks before pasting: reprojection under ~1 px; every camera sees 3+ tags; and with two cameras,'
          '\nput a tagged beaker down and compare the two cameras\' poses of it (measure_vessels.py).')


if __name__ == '__main__':
    main()
