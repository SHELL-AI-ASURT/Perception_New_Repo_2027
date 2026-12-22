import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Pose, PoseArray
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2DArray


class BackProjectionNode(Node):
    def __init__(self):
        super().__init__('back_projection_node')

        self.declare_parameter('depth_topic', '/camera/depth/image')
        self.declare_parameter('info_topic', '/camera/camera_info')
        self.declare_parameter('detections_topic', '/perception/detections_2d')

        depth_topic = self.get_parameter('depth_topic').value
        info_topic = self.get_parameter('info_topic').value
        detections_topic = self.get_parameter('detections_topic').value

        self.camera_info = None
        self.latest_depth = None
        self.latest_depth_msg = None

        self.depth_sub = self.create_subscription(
            Image, depth_topic, self.depth_callback, 10
        )
        self.info_sub = self.create_subscription(
            CameraInfo, info_topic, self.camera_info_callback, 10
        )
        self.det_sub = self.create_subscription(
            Detection2DArray, detections_topic, self.detections_callback, 10
        )

        # Publishes ALL detected cones' 3D (X, Y, Z) coordinates in every frame
        self.cones_pub = self.create_publisher(
            PoseArray, '/perception/cones_3d', 10
        )

        # Keeps publishing the closest single cone on /back_projection/point
        self.point_pub = self.create_publisher(
            PointStamped, '/back_projection/point', 10
        )

        self.get_logger().info(
            'Back-Projection Node Started! Publishing all 3D cones per frame on /perception/cones_3d'
        )

    def camera_info_callback(self, msg: CameraInfo):
        self.camera_info = msg

    def depth_callback(self, msg: Image):
        if msg.encoding == '32FC1':
            self.latest_depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
            self.latest_depth_msg = msg
        elif msg.encoding == '16UC1':
            self.latest_depth = (
                np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) / 1000.0
            )
            self.latest_depth_msg = msg
        else:
            self.get_logger().error(f'Unsupported depth encoding: {msg.encoding}')

    def detections_callback(self, msg: Detection2DArray):
        if self.camera_info is None or self.latest_depth is None:
            return

        K = self.camera_info.k
        fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        if fx == 0.0 or fy == 0.0:
            return

        h, w = self.latest_depth.shape
        header = self.latest_depth_msg.header

        pose_array = PoseArray()
        pose_array.header = header

        closest_point = None
        closest_dist = float('inf')
        cone_summaries = []

        for idx, det in enumerate(msg.detections):
            # Sample slightly below box center (lower body of cone) for clean depth
            u = int(round(det.bbox.center.position.x))
            v = int(round(det.bbox.center.position.y + det.bbox.size_y * 0.2))

            if not (0 <= u < w and 0 <= v < h):
                continue

            # Median of 5x5 patch around (u, v) to filter single-pixel depth noise
            u_min, u_max = max(0, u - 2), min(w, u + 3)
            v_min, v_max = max(0, v - 2), min(h, v + 3)
            patch = self.latest_depth[v_min:v_max, u_min:u_max]
            valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 50.0)]

            if valid.size == 0:
                continue

            Z = float(np.median(valid))
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy

            cls_name = det.results[0].hypothesis.class_id if det.results else 'cone'
            cone_summaries.append(f'#{idx + 1} {cls_name}: (X={X:.2f}m, Y={Y:.2f}m, Z={Z:.2f}m)')

            # Add cone to PoseArray (all cones in this frame)
            pose = Pose()
            pose.position.x = float(X)
            pose.position.y = float(Y)
            pose.position.z = float(Z)
            pose.orientation.w = 1.0
            pose_array.poses.append(pose)

            if Z < closest_dist:
                closest_dist = Z
                closest_point = (X, Y, Z)

        # Publish all cones for this frame
        self.cones_pub.publish(pose_array)

        if cone_summaries:
            self.get_logger().info(
                f'Frame Cones ({len(cone_summaries)}): {" | ".join(cone_summaries)}'
            )

        if closest_point is not None:
            point_msg = PointStamped()
            point_msg.header = header
            point_msg.point.x = float(closest_point[0])
            point_msg.point.y = float(closest_point[1])
            point_msg.point.z = float(closest_point[2])
            self.point_pub.publish(point_msg)


def main(args=None):
    rclpy.init(args=args)
    node = BackProjectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
