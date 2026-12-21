import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # Get the launch directory
    bringup_dir = get_package_share_directory('shell_car_model')
    launch_dir = os.path.join(bringup_dir, 'launch')

    # Launch configuration variables specific to simulation
    rviz_config_file = LaunchConfiguration('rviz_config_file')
    use_robot_state_pub = LaunchConfiguration('use_robot_state_pub')
    use_joint_state_pub = LaunchConfiguration('use_joint_state_pub')
    use_rviz = LaunchConfiguration('use_rviz')
    urdf_file= LaunchConfiguration('urdf_file')
    use_hardware_lidar = LaunchConfiguration('use_hardware_lidar')
    
    declare_rviz_config_file_cmd = DeclareLaunchArgument(
        'rviz_config_file',
        default_value=os.path.join(bringup_dir, 'config', 'simulator.rviz'),
        description='Full path to the RVIZ config file to use')  
    
    declare_use_robot_state_pub_cmd = DeclareLaunchArgument(
        'use_robot_state_pub',
        default_value='True',
        description='Whether to start the robot state publisher')
    
    declare_use_joint_state_pub_cmd = DeclareLaunchArgument(
        'use_joint_state_pub',
        default_value='True',
        description='Whether to start the joint state publisher')
    
    declare_use_rviz_cmd = DeclareLaunchArgument(
        'use_rviz',
        default_value='True',
        description='Whether to start RVIZ')

    declare_urdf_cmd = DeclareLaunchArgument(
        'urdf_file',
        default_value=os.path.join(bringup_dir, 'urdf', 'Shell_car_assembly_red7.urdf'),
        description='Whether to start RVIZ')

    declare_use_hardware_lidar_cmd = DeclareLaunchArgument(
        'use_hardware_lidar',
        default_value='False',
        description='Start hardware Velodyne UDP driver (/lidar/points) instead of Gazebo /scan/points')
 

    start_robot_state_publisher_cmd = Node(
        condition=IfCondition(use_robot_state_pub),
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        #parameters=[{'use_sim_time': use_sim_time}],
        arguments=[urdf_file])
    
    start_joint_state_publisher_cmd = Node(
        condition=IfCondition(use_joint_state_pub),
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        output='screen',
        arguments=[urdf_file])
    
    rviz_cmd = Node(
        condition=IfCondition(use_rviz),
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen')
        
    tf_map= Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments= ["0", "0", "0", "0", "0", "0", "map", "odom"])

    use_sim_time_param = ParameterValue(
        PythonExpression([
            "'false' if '", use_hardware_lidar, "'.lower() == 'true' else 'true'"
        ]),
        value_type=bool,
    )
    lidar_input_topic = PythonExpression([
        "'/lidar/points' if '", use_hardware_lidar, "'.lower() == 'true' else '/scan/points'"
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
        }])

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
        }])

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
        }])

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
        }])
    
    # Create the launch description and populate
    ld = LaunchDescription()

    # Declare the launch options
    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_urdf_cmd)
    ld.add_action(declare_use_robot_state_pub_cmd)
    ld.add_action(declare_use_joint_state_pub_cmd)
    ld.add_action(declare_use_rviz_cmd)
    ld.add_action(declare_use_hardware_lidar_cmd)


    # Add any conditioned actions
    ld.add_action(start_joint_state_publisher_cmd)
    ld.add_action(start_robot_state_publisher_cmd)
    ld.add_action(rviz_cmd)
    ld.add_action(tf_map)
    ld.add_action(lidar_driver_cmd)
    ld.add_action(lidar_processing_cmd)
    ld.add_action(ground_removal_cmd)
    ld.add_action(lidar_detection_cmd)
    

    return ld   
    
