from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Headless launch file starting the 4 LiDAR nodes (no RViz/GUI)."""
    use_hardware_lidar = LaunchConfiguration('use_hardware_lidar')

    declare_use_hardware_lidar_cmd = DeclareLaunchArgument(
        'use_hardware_lidar',
        default_value='True',
        description=(
            'True: start hardware Velodyne UDP driver (/lidar/points). '
            'False: subscribe to Gazebo simulation (/scan/points).'
        ),
    )

    use_sim_time_param = ParameterValue(
        PythonExpression([
            "'false' if '", use_hardware_lidar, "'.lower() == 'true' else 'true'"
        ]),
        value_type=bool,
    )
    lidar_input_topic = PythonExpression([
        "'/lidar/points' if '", use_hardware_lidar,
        "'.lower() == 'true' else '/scan/points'"
    ])

    lidar_driver_cmd = Node(
        condition=IfCondition(use_hardware_lidar),
        package='shell_car_model',
        executable='lidar_driver_node',
        name='lidar_driver',
        output='screen',
        parameters=[{
            'output_topic': '/lidar/points',
            'frame_id': 'velodyne_link',
        }],
    )

    lidar_processing_cmd = Node(
        package='shell_car_model',
        executable='lidar_processing_node',
        name='lidar_processing',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time_param,
            'input_topic': lidar_input_topic,
            'output_topic': '/filtered_lidar_point_cloud',
            'car_x_min': -1.5,
            'car_x_max': 1.6,
            'car_y_min': -0.85,
            'car_y_max': 0.85,
            'car_z_min': -1.5,
            'car_z_max': 0.3,
        }],
    )

    ground_removal_cmd = Node(
        package='shell_car_model',
        executable='ground_removal_node',
        name='ground_removal',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time_param,
            'input_topic': '/filtered_lidar_point_cloud',
            'output_topic': '/ground_removed_point_cloud',
            'ground_threshold': 0.02,
            'ransac_iterations': 100,
            'ground_z': -1.274019,
        }],
    )

    lidar_detection_cmd = Node(
        package='shell_car_model',
        executable='lidar_detection',
        name='lidar_detection',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time_param,
            'input_topic': '/ground_removed_point_cloud',
            'boundary_min_length': 4.0,
            'boundary_min_points': 20,
        }],
    )

    ld = LaunchDescription()
    ld.add_action(declare_use_hardware_lidar_cmd)
    ld.add_action(lidar_driver_cmd)
    ld.add_action(lidar_processing_cmd)
    ld.add_action(ground_removal_cmd)
    ld.add_action(lidar_detection_cmd)
    return ld
