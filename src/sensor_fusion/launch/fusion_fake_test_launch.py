"""Run fusion_node against fake_data_node. No sim, no other nodes needed."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('sensor_fusion')
    return LaunchDescription([
        Node(package='sensor_fusion', executable='fake_data_node',
             name='fake_data_node', output='screen'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(share, 'launch', 'fusion_launch.py')),
            launch_arguments={'use_sim_time': 'false'}.items()),
    ])
