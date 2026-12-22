from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config_file = PathJoinSubstitution([
        FindPackageShare("yolopv2_ros"),
        "config",
        "params.yaml",
    ])

    return LaunchDescription([
        DeclareLaunchArgument(
            "image_topic",
            default_value="/camera/rgb/image",
        ),
        DeclareLaunchArgument(
            "mask_topic",
            default_value="/yolopv2/drivable_area",
        ),
        DeclareLaunchArgument(
            "weights_path",
            default_value="",
        ),
        DeclareLaunchArgument(
            "yolopv2_repo",
            default_value="",
        ),
        DeclareLaunchArgument(
            "device",
            default_value="cpu",
        ),

        Node(
            package="yolopv2_ros",
            executable="yolopv2_node",
            name="yolopv2_node",
            output="screen",
            parameters=[
                config_file,
                {
                    "image_topic": LaunchConfiguration("image_topic"),
                    "mask_topic": LaunchConfiguration("mask_topic"),
                    "weights_path": LaunchConfiguration("weights_path"),
                    "yolopv2_repo": LaunchConfiguration("yolopv2_repo"),
                    "device": LaunchConfiguration("device"),
                },
            ],
        ),
    ])
