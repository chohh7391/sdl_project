"""The cell's perception on its own machine (the NUC): cameras, their poses, tags, object poses.

    ros2 launch sdl_cell_bringup perception_nuc.launch.py
    ros2 launch sdl_cell_bringup perception_nuc.launch.py objects_config:=<table.yaml> wrist:=false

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
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition, LaunchConfigurationNotEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _include(package, launch_file, arguments, condition=None):
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=arguments.items(), condition=condition)


def generate_launch_description():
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

        _include('cho_oak', 'oak.launch.py', {'name': 'side_1'},
                 IfCondition(LaunchConfiguration('side_1'))),
        _include('sdl_cell_bringup', 'd435.launch.py', {
            'camera_namespace': 'side_2', 'camera_name': 'side_2',
            'serial_no': LaunchConfiguration('side_2_serial'),
            'profile': LaunchConfiguration('d435_profile'), 'stream': LaunchConfiguration('d435_stream'),
            'camera_config': os.path.join(fr5_real, 'd435_side.yaml'),
        }, IfCondition(LaunchConfiguration('side_2'))),
        _include('sdl_cell_bringup', 'd435.launch.py', {
            'camera_namespace': 'wrist', 'camera_name': 'wrist',
            'serial_no': LaunchConfiguration('wrist_serial'),
            'profile': LaunchConfiguration('d435_profile'), 'stream': LaunchConfiguration('d435_stream'),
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
