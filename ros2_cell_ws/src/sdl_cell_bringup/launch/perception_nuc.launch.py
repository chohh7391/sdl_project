"""The cell's perception on its own machine (the NUC): cameras, their poses, tags, object poses.

    ros2 launch sdl_cell_bringup perception_nuc.launch.py
    ros2 launch sdl_cell_bringup perception_nuc.launch.py objects_config:=<table.yaml> wrist:=false
    # round two (2026-12-06): side_2 at 1280x720 to read E's tag, the wrist at 848x480
    export FASTRTPS_DEFAULT_PROFILES_FILE=$(ros2 pkg prefix --share sdl_cell_bringup)/config/real/fastdds_large_images.xml
    ros2 launch sdl_cell_bringup perception_nuc.launch.py side_2_profile:=1280x720x30 wrist_profile:=848x480x30

The same stack scripts/real_cell/README.md ("2. 로컬 bringup") starts by hand, in one
launch, for a second PC that carries the three cameras so the control PC keeps
its USB for the robot, the scale and the gripper:

  side_1  OAK-D Pro W            cho_oak oak.launch.py
  side_2  D435 (serial side_2)   this package's d435.launch.py, infra1 for tags + colour to look at
  wrist   D435 (serial wrist)    the same, on the arm
  camera poses                   cho_bringup_fr5 camera_extrinsics.launch.py with this cell's
                                 config/real/camera_extrinsics.yaml (static TF, base_link -> cameras)
  tags + object poses            cho_object_pose detectors.launch.py + object_pose.launch.py

What crosses to the control PC is poses, visibility and TF, not images: DDS sends
a topic only to a machine that subscribes to it, so keep image views (RViz camera
panels) on this machine. The object pose node needs the ARM's TF from the control
PC (robot_state_publisher there), at the image's time, to place what the wrist
camera sees: both clocks must agree, which is chrony's job (PERCEPTION_NUC.md).
Nothing here publishes the arm's TF; never start a robot bringup on this machine.

The D435s need a USB 3 link (d435_profile 848x480x30, d435_stream both, the two-beaker
cell's settings). Measured on the PN64 2026-12-01: both D435s enumerated at USB 2.1 on
USB 3 ports, listed infra1 848x480 at up to 10 Hz, and delivered NO frames in any mode
(848x480x10, 640x480x15, 480x270x30, one camera alone, and librealsense's own
rs-hello-realsense / rs-record without ROS): "Frames didn't arrive within 5 seconds".
d435_profile / d435_stream stay as arguments for a camera that does stream on USB 2.

Everything started here gets config/real/fastdds_large_images.xml as its Fast DDS
profile (fastdds_profile:='' to leave the environment alone). Fast DDS's default
512 KB shared-memory segment drops most of the OAK's 0.92 MB left frames between
processes on this machine: /side_1/detections ran at 2.7 Hz with that default and
29.2 Hz with the 16 MB segment the file sets (PN64, 2026-12-05).

That does NOT reach the D435 nodes: the core's cho_realsense d435.launch.py starts its camera
node inside GroupAction(scoped=True, forwarding=False), which resets the environment to what
`ros2 launch` started with. A D435 at 848x480 (0.41 MB Y8 frames) fits the default segment;
at 1280x720 (0.92 MB) side_2 fell to 1.8 Hz with "not synchronized" warnings from its tag
detector, and ran at 30.0 Hz once the variable was exported in the shell (PN64, 2026-12-06).
So a D435 profile over 512 KB a frame is refused here unless FASTRTPS_DEFAULT_PROFILES_FILE
was already in the environment `ros2 launch` was started with.

side_2_profile and wrist_profile set each D435 on its own (both default to d435_profile).
Round two runs side_2 at 1280x720x30, where E's tag on the balance reads 29 px (19 px at
848x480, under the detector's 25 px floor), and the wrist at 848x480x30: with all three
cameras at 1280x720 the PN64's tag detectors each ran at ~100% of a core and the pose node
saw detections ~1 s late and called every camera stale (2026-12-06).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable)
from launch.conditions import IfCondition, LaunchConfigurationNotEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _include(package, launch_file, arguments, condition=None):
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items(), condition=condition)


#: Fast DDS's default shared-memory segment: a larger frame does not fit and is mostly dropped.
DEFAULT_SHM_BYTES = 512 * 1024


def _check_d435_profiles(shell_profile):
    """Refuse a D435 profile whose infra1 frame would not fit the default shared memory.

    The D435 node cannot be given the profile from here (see the module docstring), so it
    has to come from the shell; *shell_profile* is FASTRTPS_DEFAULT_PROFILES_FILE as
    `ros2 launch` was started, read before any action of this launch ran.
    """
    def check(context, *args, **kwargs):
        if shell_profile:
            return []
        for camera in ('side_2', 'wrist'):
            if LaunchConfiguration(camera).perform(context).lower() not in ('true', '1'):
                continue
            profile = LaunchConfiguration(camera + '_profile').perform(context)
            try:
                width, height, _ = (int(v) for v in profile.lower().split('x'))
            except ValueError:
                raise RuntimeError('%s_profile must be WIDTHxHEIGHTxFPS, got %r' % (camera, profile))
            if width * height > DEFAULT_SHM_BYTES:
                raise RuntimeError(
                    '%s_profile %s: a %dx%d Y8 frame is %.0f KB, over Fast DDS\'s default %d KB '
                    'shared-memory segment, and the D435 node does not get this launch\'s '
                    'fastdds_profile (the core d435.launch.py resets the environment). Export it first:\n'
                    '  export FASTRTPS_DEFAULT_PROFILES_FILE=$(ros2 pkg prefix --share sdl_cell_bringup)'
                    '/config/real/fastdds_large_images.xml'
                    % (camera, profile, width, height, width * height / 1024, DEFAULT_SHM_BYTES // 1024))
        return []
    return OpaqueFunction(function=check)


def generate_launch_description():
    shell_profile = os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE', '').strip()
    cell = get_package_share_directory('sdl_cell_bringup')
    tasks = get_package_share_directory('sdl_cell_tasks')
    fr5_real = os.path.join(get_package_share_directory('cho_bringup_fr5'), 'config', 'real')
    pose = get_package_share_directory('cho_object_pose')
    table = LaunchConfiguration('objects_config')
    cameras = LaunchConfiguration('cameras_config')
    return LaunchDescription([
        DeclareLaunchArgument(
            'objects_config', default_value=os.path.join(tasks, 'config', 'perception', 'three_beakers.yaml'),
            description='The objects table: three_beakers.yaml (beaker1/2/3, round two), '
                        'pour_beakers.yaml (the two-beaker cell).'),
        DeclareLaunchArgument('cameras_config', default_value=os.path.join(pose, 'config', 'cameras.yaml')),
        DeclareLaunchArgument('extrinsics_config',
                              default_value=os.path.join(cell, 'config', 'real', 'camera_extrinsics.yaml')),
        DeclareLaunchArgument('side_2_serial', default_value='_332322072253'),
        DeclareLaunchArgument('wrist_serial', default_value='_844212070094'),
        DeclareLaunchArgument('side_1', default_value='true', description='Start the OAK (side_1).'),
        DeclareLaunchArgument('side_2', default_value='true', description='Start the side D435 (side_2).'),
        DeclareLaunchArgument('wrist', default_value='true', description='Start the wrist D435.'),
        DeclareLaunchArgument('d435_profile', default_value='848x480x30',
                              description="The D435s' infra1 WIDTHxHEIGHTxFPS (needs USB 3)."),
        DeclareLaunchArgument('side_2_profile', default_value=LaunchConfiguration('d435_profile'),
                              description="side_2's own infra1 profile (default: d435_profile); round "
                                          "two: 1280x720x30."),
        DeclareLaunchArgument('wrist_profile', default_value=LaunchConfiguration('d435_profile'),
                              description="The wrist D435's own infra1 profile (default: d435_profile); "
                                          "round two: 848x480x30."),
        DeclareLaunchArgument('d435_stream', default_value='both',
                              description='both: infra1 plus colour to look at; infra1: tags only.'),
        DeclareLaunchArgument('min_cameras', default_value='1',
                              description='Cameras that must agree before a pose is published.'),
        DeclareLaunchArgument('fastdds_profile',
                              default_value=os.path.join(cell, 'config', 'real', 'fastdds_large_images.xml'),
                              description="Fast DDS profile for every node started here (16 MB shared-memory "
                                          "segment, for the OAK's 0.92 MB frames); empty leaves the environment."),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', LaunchConfiguration('fastdds_profile'),
                               condition=LaunchConfigurationNotEquals('fastdds_profile', '')),
        _check_d435_profiles(shell_profile),

        _include('cho_oak', 'oak.launch.py', {'name': 'side_1'},
                 IfCondition(LaunchConfiguration('side_1'))),
        _include('sdl_cell_bringup', 'd435.launch.py', {
            'camera_namespace': 'side_2', 'camera_name': 'side_2',
            'serial_no': LaunchConfiguration('side_2_serial'),
            'profile': LaunchConfiguration('side_2_profile'), 'stream': LaunchConfiguration('d435_stream'),
            'camera_config': os.path.join(fr5_real, 'd435_side.yaml'),
        }, IfCondition(LaunchConfiguration('side_2'))),
        _include('sdl_cell_bringup', 'd435.launch.py', {
            'camera_namespace': 'wrist', 'camera_name': 'wrist',
            'serial_no': LaunchConfiguration('wrist_serial'),
            'profile': LaunchConfiguration('wrist_profile'), 'stream': LaunchConfiguration('d435_stream'),
            'camera_config': os.path.join(fr5_real, 'd435_wrist.yaml'),
        }, IfCondition(LaunchConfiguration('wrist'))),
        _include('cho_bringup_fr5', 'camera_extrinsics.launch.py', {
            'extrinsics_config': LaunchConfiguration('extrinsics_config'),
        }),
        _include('cho_object_pose', 'detectors.launch.py', {
            'objects_config': table, 'cameras_config': cameras,
        }),
        _include('cho_object_pose', 'object_pose.launch.py', {
            'robot_type': 'fr5', 'objects_config': table, 'cameras_config': cameras,
            'min_cameras': LaunchConfiguration('min_cameras'),
        }),
    ])
