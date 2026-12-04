import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

import numpy as np


class LidarProcessingNode(Node):

    def __init__(self):
        super().__init__('lidar_processing_node')

        # Topic parameters
        self.declare_parameter('input_topic', '/scan/points')
        self.declare_parameter('output_topic', '/filtered_lidar_point_cloud')

        # ROI boundaries (meters)
        self.declare_parameter('x_min', -10.0)
        self.declare_parameter('x_max', 10.0)

        self.declare_parameter('y_min', -10.0)
        self.declare_parameter('y_max', 10.0)

        self.declare_parameter('z_min', -3.0)
        self.declare_parameter('z_max', 2.0)

        # Ego-vehicle (car) exclusion box in LiDAR frame (meters)
        # Points inside this box belong to the car itself and are removed
        self.declare_parameter('car_x_min', -1.5)
        self.declare_parameter('car_x_max', 1.6)
        self.declare_parameter('car_y_min', -0.85)
        self.declare_parameter('car_y_max', 0.85)
        self.declare_parameter('car_z_min', -1.5)
        self.declare_parameter('car_z_max', 0.3)

        # Voxel Grid parameter (meters)
        self.declare_parameter('voxel_size', 0.05)

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value

        # Subscriber
        self.subscription = self.create_subscription(
            PointCloud2,
            input_topic,
            self.pointcloud_callback,
            10
        )

        # Publisher
        self.publisher = self.create_publisher(
            PointCloud2,
            output_topic,
            10
        )

        self.get_logger().info(
            f'LiDAR Processing Node started: {input_topic} -> {output_topic}'
        )

    def pointcloud_callback(self, msg):

        # Read XYZ points
        points = point_cloud2.read_points(
            msg,
            field_names=('x', 'y', 'z'),
            skip_nans=True  #nans yaany el values el gher sale7a
        )

        points = np.array(
            [(p[0], p[1], p[2]) for p in points],
            dtype=np.float32
        )

        if points.size == 0:
            return

        points = points[np.isfinite(points).all(axis=1)]

        if points.size == 0:
            return

        # Get ROI parameters
        x_min = self.get_parameter('x_min').value
        x_max = self.get_parameter('x_max').value

        y_min = self.get_parameter('y_min').value
        y_max = self.get_parameter('y_max').value

        z_min = self.get_parameter('z_min').value
        z_max = self.get_parameter('z_max').value

        # Get ego-vehicle exclusion box parameters
        car_x_min = self.get_parameter('car_x_min').value
        car_x_max = self.get_parameter('car_x_max').value

        car_y_min = self.get_parameter('car_y_min').value
        car_y_max = self.get_parameter('car_y_max').value

        car_z_min = self.get_parameter('car_z_min').value
        car_z_max = self.get_parameter('car_z_max').value

        # ROI Filtering
        roi_mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )

        # Ego-vehicle (car self-hit) Filtering
        car_mask = (
            (points[:, 0] >= car_x_min) & (points[:, 0] <= car_x_max) &
            (points[:, 1] >= car_y_min) & (points[:, 1] <= car_y_max) &
            (points[:, 2] >= car_z_min) & (points[:, 2] <= car_z_max)
        )

        filtered_points = points[roi_mask & ~car_mask]

        # Voxel Grid Filtering
        voxel_size = self.get_parameter('voxel_size').value

        if voxel_size > 0 and filtered_points.size > 0:
            # Calculate voxel index for each point
            voxel_indices = np.floor(filtered_points / voxel_size).astype(np.int32)
            
            # Find unique voxels
            unique_voxels, inverse_indices = np.unique(
                voxel_indices,
                axis=0,
                return_inverse=True
            ) 
            
            # Calculate centroid of each voxel
            voxel_points = np.zeros(
                (len(unique_voxels), 3),
                dtype=np.float32
            )
            np.add.at(voxel_points, inverse_indices, filtered_points)

            counts = np.bincount(inverse_indices)

            filtered_points = voxel_points / counts[:, np.newaxis]

        # Convert filtered points back to PointCloud2
        filtered_msg = point_cloud2.create_cloud_xyz32(
            msg.header,
            filtered_points.tolist()
        )

        self.publisher.publish(filtered_msg)


def main(args=None):

    rclpy.init(args=args)

    node = LidarProcessingNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("Stopping LiDAR Processing Node...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()