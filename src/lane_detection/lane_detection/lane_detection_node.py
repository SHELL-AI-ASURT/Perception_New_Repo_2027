import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from lane_detection.lane_logic import process, draw_overlay


class LaneDetectionNode(Node):

    def __init__(self):
        super().__init__('lane_detection_node')

        self.bridge = CvBridge()

        # Camera parameter
        self.declare_parameter('image_topic', '/camera/rgb/image')

        # Yellow HSV thresholds
        self.declare_parameter('yellow_lower', [20, 100, 120])
        self.declare_parameter('yellow_upper', [35, 255, 255])

        # Orange HSV thresholds
        self.declare_parameter('orange_lower', [5, 120, 120])
        self.declare_parameter('orange_upper', [19, 255, 255])

        # Ignore upper image region
        self.declare_parameter('roi_top', 0.35)

        self.image_topic = self.get_parameter('image_topic').value

        self.yellow_lower = self.get_parameter('yellow_lower').value
        self.yellow_upper = self.get_parameter('yellow_upper').value

        self.orange_lower = self.get_parameter('orange_lower').value
        self.orange_upper = self.get_parameter('orange_upper').value

        self.roi_top = self.get_parameter('roi_top').value

        # Camera subscriber
        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        # Segmentation publishers
        self.yellow_pub = self.create_publisher(
            Image, '/lane_detection/yellow_mask', 10
        )

        self.orange_pub = self.create_publisher(
            Image, '/lane_detection/orange_mask', 10
        )

        self.color_pub = self.create_publisher(
            Image, '/lane_detection/color_mask', 10
        )

        self.overlay_pub = self.create_publisher(
            Image, '/lane_detection/overlay', 10
        )

        self.get_logger().info(
            f'Yellow/orange segmentation started. '
            f'Camera: {self.image_topic}'
        )

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8'
            )

            result = process(
                frame,
                yellow_lower=self.yellow_lower,
                yellow_upper=self.yellow_upper,
                orange_lower=self.orange_lower,
                orange_upper=self.orange_upper,
                roi_top=self.roi_top
            )

            overlay = draw_overlay(frame, result)

            self.publish_image(
                self.yellow_pub, result['yellow_mask'], msg
            )

            self.publish_image(
                self.orange_pub, result['orange_mask'], msg
            )

            self.publish_image(
                self.color_pub, result['color_mask'], msg
            )

            self.publish_image(
                self.overlay_pub, overlay, msg, 'bgr8'
            )

        except Exception as e:
            self.get_logger().error(
                f'Image processing failed: {e}'
            )

    def publish_image(self, publisher, image, original_msg,
                      encoding='mono8'):

        msg = self.bridge.cv2_to_imgmsg(
            image, encoding=encoding
        )

        msg.header = original_msg.header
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
