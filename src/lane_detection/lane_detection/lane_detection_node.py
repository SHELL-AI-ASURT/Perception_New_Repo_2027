import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, Bool

from cv_bridge import CvBridge
import numpy as np

from lane_detection.lane_logic import process, draw_overlay


class LaneDetectionNode(Node):

    def __init__(self):
        super().__init__('lane_detection_node')

        self.bridge = CvBridge()

        # Parameters
        self.declare_parameter('image_topic', '/camera/rgb/image')
        self.declare_parameter('s_max', 80)
        self.declare_parameter('v_min', 150)
        self.declare_parameter('roi_top', 0.35)

        image_topic = self.get_parameter('image_topic').value
        self.s_max = self.get_parameter('s_max').value
        self.v_min = self.get_parameter('v_min').value
        self.roi_top = self.get_parameter('roi_top').value

        # Subscribe to camera
        self.image_sub = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        # Publishers
        self.overlay_pub = self.create_publisher(
            Image, '/lane_detection/overlay', 10
        )

        self.mask_pub = self.create_publisher(
            Image, '/lane_detection/white_mask', 10
        )

        self.left_pub = self.create_publisher(
            Float32MultiArray,
            '/lane_detection/left_lane_pixels',
            10
        )

        self.right_pub = self.create_publisher(
            Float32MultiArray,
            '/lane_detection/right_lane_pixels',
            10
        )

        self.start_end_pub = self.create_publisher(
            Bool, '/lane_detection/start_end_detected', 10
        )

        self.get_logger().info(
            f'Lane detection started. Subscribing to: {image_topic}'
        )

    def image_callback(self, msg):

        try:
            # Convert ROS image to OpenCV BGR
            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8'
            )

            # Run your existing lane detector
            result = process(
                frame,
                s_max=self.s_max,
                v_min=self.v_min,
                roi_top=self.roi_top
            )

            # Generate overlay
            overlay = draw_overlay(frame, result)

            # Publish overlay
            overlay_msg = self.bridge.cv2_to_imgmsg(
                overlay, encoding='bgr8'
            )
            overlay_msg.header = msg.header
            self.overlay_pub.publish(overlay_msg)

            # Publish white mask
            mask_msg = self.bridge.cv2_to_imgmsg(
                result['mask'], encoding='mono8'
            )
            mask_msg.header = msg.header
            self.mask_pub.publish(mask_msg)

            # Publish left and right lane pixel coordinates
            self.publish_points(self.left_pub, result['left'])
            self.publish_points(self.right_pub, result['right'])

            # Publish start/end detection
            start_end_msg = Bool()
            start_end_msg.data = result['start_end']
            self.start_end_pub.publish(start_end_msg)

        except Exception as e:
            self.get_logger().error(f'Image processing failed: {e}')

    def publish_points(self, publisher, points):

        msg = Float32MultiArray()

        if points is not None:
            msg.data = [
                float(value)
                for point in points
                for value in point
            ]

        publisher.publish(msg)


def main(args=None):

    rclpy.init(args=args)

    node = LaneDetectionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
