#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2

import numpy as np


class GroundRemovalNode(Node):

    def __init__(self):
        super().__init__('ground_removal')

        # Topic parameters
        self.declare_parameter('input_topic', '/filtered_lidar_point_cloud')
        self.declare_parameter('output_topic', '/ground_removed_point_cloud')

        # ROI boundaries (meters)
        self.declare_parameter('x_min', -10.0)
        self.declare_parameter('x_max', 10.0)

        self.declare_parameter('y_min', -10.0)
        self.declare_parameter('y_max', 10.0)

        self.declare_parameter('z_min', -3.0)
        self.declare_parameter('z_max', 2.0)

        # Voxel Grid parameter (meters)
        self.declare_parameter('voxel_size', 0.03)

        # Ground Removal parameters
        self.declare_parameter('ground_threshold', 0.02)
        self.declare_parameter('ransac_iterations', 100)
        self.declare_parameter('ground_z', -1.274019)

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value
        self.ground_z = float(self.get_parameter('ground_z').value)

        # Counter: print only once
        self.counter_printed = False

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

        self.get_logger().info(f'Ground Removal Node started: {input_topic} -> {output_topic}')

    def ground_segmentation(self, points):

        threshold = self.get_parameter('ground_threshold').value
        iterations = self.get_parameter('ransac_iterations').value

        if len(points) < 3:
            return points, points[:0]

        # Extract XYZ coordinates
        xyz = np.column_stack((
            points['x'],
            points['y'],
            points['z']
        )).astype(np.float32)

        # Ground candidate points near the measured ground height
        candidate_mask = (
            (xyz[:, 2] >= self.ground_z - 0.05) &
            (xyz[:, 2] <= self.ground_z + 0.05)
        )

        candidates = xyz[candidate_mask]

        if len(candidates) < 3:
            return points, points[:0]

        best_inliers = None
        best_count = 0

        # RANSAC Plane Fitting
        for _ in range(iterations):

            sample_indices = np.random.choice(
                len(candidates),
                3,
                replace=False
            )

            sample = candidates[sample_indices]

            # Fit plane: z = ax + by + c
            A = np.column_stack((
                sample[:, 0],
                sample[:, 1],
                np.ones(3)
            ))

            try:
                a, b, c = np.linalg.solve(A, sample[:, 2])
            except np.linalg.LinAlgError:
                continue

            # Reject planes with excessive slope
            if abs(a) > 0.02 or abs(b) > 0.02:
                continue

            # Reject planes far from expected ground height
            if abs(c - self.ground_z) > 0.05:
                continue

            predicted_z = (
                a * candidates[:, 0] +
                b * candidates[:, 1] +
                c
            )

            distances = np.abs(
                candidates[:, 2] - predicted_z
            )

            inliers = distances <= threshold
            inlier_count = np.count_nonzero(inliers)

            if inlier_count > best_count:
                best_count = inlier_count
                best_inliers = inliers

        if best_inliers is None or best_count < 3:
            self.get_logger().warning(
                'RANSAC could not find a ground plane. '
                'Skipping ground removal.'
            )
            return points, points[:0]

        # Refine plane using all RANSAC inliers
        ground_candidates = candidates[best_inliers]

        A = np.column_stack((
            ground_candidates[:, 0],
            ground_candidates[:, 1],
            np.ones(len(ground_candidates))
        ))

        a, b, c = np.linalg.lstsq(
            A,
            ground_candidates[:, 2],
            rcond=None
        )[0]

        # Calculate distance of every ROI point from the plane
        predicted_z = (
            a * xyz[:, 0] +
            b * xyz[:, 1] +
            c
        )

        distances = np.abs(
            xyz[:, 2] - predicted_z
        )

        ground_mask = distances <= threshold

        ground_points = points[ground_mask]
        non_ground_points = points[~ground_mask]

        return non_ground_points, ground_points

    def pointcloud_callback(self, msg):

        # Read all point fields (XYZ, intensity, ring)
        points = point_cloud2.read_points(
            msg,
            field_names=None,
            skip_nans=True
        )

        if len(points) == 0:
            return

        # Original points counter
        original_count = len(points)

        # Get ROI parameters
        x_min = self.get_parameter('x_min').value
        x_max = self.get_parameter('x_max').value

        y_min = self.get_parameter('y_min').value
        y_max = self.get_parameter('y_max').value

        z_min = self.get_parameter('z_min').value
        z_max = self.get_parameter('z_max').value

        # ROI Filtering
        roi_mask = (
            (points['x'] >= x_min) & (points['x'] <= x_max) &
            (points['y'] >= y_min) & (points['y'] <= y_max) &
            (points['z'] >= z_min) & (points['z'] <= z_max)
        )

        roi_points = points[roi_mask].copy()

        roi_count = len(roi_points)

        # Ground Segmentation using RANSAC
        non_ground_points, ground_points = self.ground_segmentation(
            roi_points
        )

        ground_count = len(ground_points)
        non_ground_count = len(non_ground_points)

        # Voxel Grid Filtering on Non-Ground Points only
        voxel_size = self.get_parameter('voxel_size').value

        filtered_points = non_ground_points

        if voxel_size > 0 and len(filtered_points) > 0:

            xyz = np.column_stack((
                filtered_points['x'],
                filtered_points['y'],
                filtered_points['z']
            )).astype(np.float32)

            # Calculate voxel indices
            voxel_indices = np.floor(
                xyz / voxel_size
            ).astype(np.int32)

            # Find first point in each unique voxel
            unique_voxels, first_indices = np.unique(
                voxel_indices,
                axis=0,
                return_index=True
            )

            # Keep the first point from each voxel
            filtered_points = filtered_points[first_indices].copy()

        voxel_count = len(filtered_points)

        # Print counters only once
        if not self.counter_printed:

            self.get_logger().info(
                f'Original: {original_count} | '
                f'After ROI: {roi_count} | '
                f'Ground Points: {ground_count} | '
                f'Non-Ground Points: {non_ground_count} | '
                f'After Voxel: {voxel_count}'
            )

            self.counter_printed = True

        # Convert filtered points back to PointCloud2
        field_names = [field.name for field in msg.fields]

        output_points = [
            tuple(point[name].item() for name in field_names)
            for point in filtered_points
        ]

        filtered_msg = point_cloud2.create_cloud(
            msg.header,
            msg.fields,
            output_points
        )

        self.publisher.publish(filtered_msg)


def main(args=None):

    rclpy.init(args=args)

    node = GroundRemovalNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        print("Stopping Ground Removal Node...")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
