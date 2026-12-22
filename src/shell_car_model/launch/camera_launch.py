from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Configurable launch arguments for your ZED 2i setup
    camera_height_arg = DeclareLaunchArgument(
        'camera_height_m',
        default_value='0.50',
        description='Height of ZED 2i lens above ground in meters',
    )
    desk_test_arg = DeclareLaunchArgument(
        'desk_test_mode',
        default_value='False',
        description='Set True when testing with small bottles on a desk',
    )

    return LaunchDescription([
        camera_height_arg,
        desk_test_arg,

                # 1. Translates ZED 2i topics -> /camera/... (matching Gazebo's exact names)
        Node(
            package='shell_car_model',
            executable='zed_adapter',
            name='zed_adapter',
            output='screen',
            remappings=[
                ('/camera/rgb/camera_info', '/camera/camera_info'),
            ],
        ),

        # 2. Image pre-processing node
        Node(
            package='shell_car_model',
            executable='processing',
            name='processing',
            output='screen',
        ),

        # 3. Hybrid Blue-Pin Obstacles Detector
        Node(
            package='shell_car_model',
            executable='obstacles',
            name='obstacles',
            output='screen',
            remappings=[
                ('/camera/rgb/camera_info', '/camera/camera_info'),
            ],
            parameters=[{
                'camera_height_m': LaunchConfiguration('camera_height_m'),
                'desk_test_mode': LaunchConfiguration('desk_test_mode'),
            }],
        ),

        # 4. 3D Back-Projection Node
        Node(
            package='shell_car_model',
            executable='projection',
            name='projection',
            output='screen',
            remappings=[
                ('/camera/rgb/camera_info', '/camera/camera_info'),
            ],
        ),
    ])
