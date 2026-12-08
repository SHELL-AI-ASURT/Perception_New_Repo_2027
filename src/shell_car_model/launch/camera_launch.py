import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('shell_car_model')
    model_file = os.path.join(pkg_share, 'models', 'best.pt')

    return LaunchDescription([
        Node(
            package='shell_car_model',
            executable='processing',
            name='processing',
            output='screen',
        ),
        Node(
            package='shell_car_model',
            executable='yolo_node',
            name='yolo_node',
            output='screen',
            parameters=[{
                'model_path': model_file,
                'image_topic': '/camera/processed/image',
                'confidence': 0.25,
            }],
        ),
        Node(
            package='shell_car_model',
            executable='projection',
            name='projection',
            output='screen',
        ),
        Node(
            package='shell_car_model',
            executable='lane_detection',
            name='lane_detection_node',
            output='screen',
        ),
    ])
