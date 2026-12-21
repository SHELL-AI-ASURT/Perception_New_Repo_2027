#!/usr/bin/env python3
"""Fake inputs for fusion_node, so it can be tested with no other nodes.

Publishes, with the same geometry as the sim car (robot.sdf):
    /tf_static                 base_link -> velodyne_link, base_link -> zed_link
    /camera/camera_info        2560x720, HFOV 1.91986 rad (sim ZED)
    /lidar_detection/objects   Float32MultiArray [id, cx, cy, cz, radius] * N
    /perception/detections_2d  Detection2DArray (frame zed_link), built by
                               projecting the 'true' cones into the image

Scene (lidar frame, metres):
    id 0  cone  ( 8.0,  1.5)  -> YOLO sees it          expect: matched
    id 1  cone  ( 6.0, -2.0)  -> YOLO sees it          expect: matched
    id 2  cone  (12.0,  1.6)  -> hidden behind id 0?   expect: unknown
    id 3  box   (-5.0,  0.0)  -> behind the car        expect: unknown
    id 4  cone  (10.0, -1.0)  -> YOLO missed it        expect: unknown
The cones slowly slide toward the car so the output changes over time.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float32MultiArray
from tf2_ros import StaticTransformBroadcaster
from vision_msgs.msg import (Detection2D, Detection2DArray,
                             ObjectHypothesisWithPose)

LIDAR_IN_BASE = (-0.207889, 0.0, 0.924414)
CAM_IN_BASE = (0.846756, -0.008969, 0.400393)
W, H, HFOV = 2560, 720, 1.91986
GROUND_Z = -1.27   # ground height in lidar frame (approx)

R_BODY_TO_OPTICAL = np.array([[0.0, -1.0, 0.0],
                              [0.0, 0.0, -1.0],
                              [1.0, 0.0, 0.0]])

# id, x, y, radius, yolo_sees_it, class
SCENE = [
    (0, 8.0, 1.5, 0.15, True, 'blue_cone'),
    (1, 6.0, -2.0, 0.15, True, 'yellow_cone'),
    (2, 12.0, 1.6, 0.15, False, 'blue_cone'),
    (3, -5.0, 0.0, 0.40, False, 'box'),
    (4, 10.0, -1.0, 0.15, False, 'yellow_cone'),
]
CONE_H = 0.5


class FakeData(Node):
    def __init__(self):
        super().__init__('fake_data_node')
        self.fx = W / 2.0 / math.tan(HFOV / 2.0)
        self.K = np.array([[self.fx, 0, W / 2.0], [0, self.fx, H / 2.0],
                           [0, 0, 1]])
        self.offset = np.array(LIDAR_IN_BASE) - np.array(CAM_IN_BASE)

        self.tf_pub = StaticTransformBroadcaster(self)
        self.tf_pub.sendTransform([self.tf('velodyne_link', LIDAR_IN_BASE),
                                   self.tf('zed_link', CAM_IN_BASE)])

        self.info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', 10)
        self.obj_pub = self.create_publisher(
            Float32MultiArray, '/lidar_detection/objects', 10)
        self.det_pub = self.create_publisher(
            Detection2DArray, '/perception/detections_2d', 10)
        self.t0 = self.get_clock().now()
        self.create_timer(0.1, self.lidar_tick)   # 10 Hz like the sim lidar
        self.create_timer(1 / 15, self.cam_tick)  # ~15 Hz YOLO
        self.get_logger().info('fake_data_node publishing test scene')

    def tf(self, child, xyz):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'base_link'
        t.child_frame_id = child
        t.transform.translation.x, t.transform.translation.y, \
            t.transform.translation.z = xyz
        t.transform.rotation.w = 1.0
        return t

    def scene_now(self):
        s = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        shift = (s * 0.5) % 4.0          # slide 0..4 m toward the car, repeat
        out = []
        for oid, x, y, r, seen, cls in SCENE:
            xx = x - shift if x > 0 else x
            out.append((oid, xx, y, r, seen, cls))
        return out

    def lidar_tick(self):
        msg = Float32MultiArray()
        for oid, x, y, r, _, _ in self.scene_now():
            msg.data.extend([float(oid), x, y, GROUND_Z + CONE_H / 2, r])
        self.obj_pub.publish(msg)

    def project(self, p_lidar):
        p = (np.asarray(p_lidar) + self.offset) @ R_BODY_TO_OPTICAL.T
        if p[2] <= 0:
            return None
        uv = self.K @ (p / p[2])
        return uv[0], uv[1]

    def cam_tick(self):
        stamp = self.get_clock().now().to_msg()
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = stamp, 'zed_link'
        info.width, info.height = W, H
        info.k = self.K.flatten().tolist()
        self.info_pub.publish(info)

        arr = Detection2DArray()
        arr.header.stamp, arr.header.frame_id = stamp, 'zed_link'
        for _, x, y, r, seen, cls in self.scene_now():
            if not seen:
                continue
            top = self.project((x, y, GROUND_Z + CONE_H))
            bot = self.project((x, y, GROUND_Z))
            left = self.project((x, y + r, GROUND_Z))
            right = self.project((x, y - r, GROUND_Z))
            if None in (top, bot, left, right):
                continue
            d = Detection2D()
            d.header = arr.header
            d.bbox.center.position.x = (left[0] + right[0]) / 2 + 3.0  # noise
            d.bbox.center.position.y = (top[1] + bot[1]) / 2
            d.bbox.size_x = max(abs(right[0] - left[0]), 4.0)
            d.bbox.size_y = abs(bot[1] - top[1])
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = cls, 0.9
            d.results.append(h)
            arr.detections.append(d)
        self.det_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = FakeData()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
