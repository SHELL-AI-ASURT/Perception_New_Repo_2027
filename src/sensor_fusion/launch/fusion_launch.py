from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = {
        'camera_optical': ('auto', 'auto | true | false: is the camera frame optical?'),
        'lidar_frame': ('velodyne_link', 'frame of /lidar_detection/objects'),
        'output_frame': ('base_link', 'frame of /fusion/objects'),
        'max_lidar_age': ('0.3', 'max age (s) of lidar objects to fuse'),
        'use_sim_time': ('true', 'true with the simulator, false with fake data'),
        'box_margin': ('0.15', 'grow YOLO boxes by this fraction'),
        'center_weight': ('2.0', 'metres of depth one box half-size is worth'),
    }
    decls = [DeclareLaunchArgument(k, default_value=v, description=d)
             for k, (v, d) in args.items()]

    def cfg(name, typ):
        # value_type=str keeps 'true'/'false' as strings (node declares a string)
        return ParameterValue(LaunchConfiguration(name), value_type=typ)

    return LaunchDescription(decls + [
        Node(
            package='sensor_fusion',
            executable='fusion_node',
            name='fusion_node',
            output='screen',
            parameters=[{
                'use_sim_time': cfg('use_sim_time', bool),
                'objects_topic': '/lidar_detection/objects',
                'detections_topic': '/perception/detections_2d',
                'camera_info_topic': '/camera/camera_info',
                'camera_optical': cfg('camera_optical', str),
                'lidar_frame': cfg('lidar_frame', str),
                'output_frame': cfg('output_frame', str),
                'max_lidar_age': cfg('max_lidar_age', float),
                'box_margin': cfg('box_margin', float),
                'center_weight': cfg('center_weight', float),
            }],
        ),
    ])
