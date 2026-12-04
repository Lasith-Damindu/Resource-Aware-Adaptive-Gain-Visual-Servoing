# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
UR5e + Gazebo + MoveIt Servo, the moving tag and the RA-AVS servo node.

    ros2 launch ra_avs main.launch.py                         # balanced policy, circle
    ros2 launch ra_avs main.launch.py policy:=accuracy scenario:=3
    ros2 launch ra_avs main.launch.py controller:=fixed       # A/B baseline
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

ARGS = {
    'controller': ('ra_avs', 'ra_avs | fixed'),
    'policy': ('balanced', 'balanced | accuracy | /path/to/policy.npz'),
    'scenario': ('1', '1 circle, 2 perturbed circle, 3 ship-like motion'),
    'params_file': (PathJoinSubstitution([FindPackageShare('ra_avs'), 'config',
                                          'params.yaml']), 'node parameters'),
}


def generate_launch_description():
    lc = LaunchConfiguration
    sim = IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution(
        [FindPackageShare('ur_simulation_gz'), 'launch', 'ur_sim_moveit.launch.py'])))
    mover = Node(package='ra_avs', executable='target_mover', name='target_mover',
                 output='screen', parameters=[lc('params_file'), {
                     'scenario': ParameterValue(lc('scenario'), value_type=int)}])
    servo = Node(package='ra_avs', executable='ra_avs_servo', name='ra_avs_servo',
                 output='screen', parameters=[lc('params_file'), {
                     'controller': lc('controller'), 'policy': lc('policy')}])
    decl = [DeclareLaunchArgument(k, default_value=v, description=d)
            for k, (v, d) in ARGS.items()]
    return LaunchDescription(decl + [sim, mover, servo])
