import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32MultiArray

from shell_car_model.lane_logic import draw_overlay, process


class LaneDetectionNode(Node):

    def __init__(self):
        super().__init__('lane_detection_node')

        # Parameters
        self.declare_parameter('image_topic', '/camera/processed/image')
        self.declare_parameter('s_max', 80)
        self.declare_parameter('v_min', 150)
        self.declare_parameter('roi_top', 0.35)

        image_topic = self.get_parameter('image_topic').value
        self.s_max = int(self.get_parameter('s_max').value)
        self.v_min = int(self.get_parameter('v_min').value)
        self.roi_top = float(self.get_parameter('roi_top').value)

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

    def ros_to_bgr(self, msg: Image) -> np.ndarray:
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.encoding == 'bgr8':
            return raw.reshape(msg.height, msg.width, 3).copy()
        elif msg.encoding == 'rgb8':
            return cv2.cvtColor(raw.reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
        elif msg.encoding == 'bgra8':
            return cv2.cvtColor(raw.reshape(msg.height, msg.width, 4), cv2.COLOR_BGRA2BGR)
        elif msg.encoding == 'rgba8':
            return cv2.cvtColor(raw.reshape(msg.height, msg.width, 4), cv2.COLOR_RGBA2BGR)
        elif msg.encoding == 'mono8':
            return cv2.cvtColor(raw.reshape(msg.height, msg.width), cv2.COLOR_GRAY2BGR)
        raise ValueError(f'Unsupported encoding: {msg.encoding}')

    def numpy_to_ros(self, arr: np.ndarray, header, encoding: str) -> Image:
        img = np.ascontiguousarray(arr, dtype=np.uint8)
        msg = Image()
        msg.header = header
        msg.height = int(img.shape[0])
        msg.width = int(img.shape[1])
        msg.encoding = encoding
        msg.is_bigendian = False
        channels = img.shape[2] if img.ndim == 3 else 1
        msg.step = int(img.shape[1] * channels)
        msg.data = img.tobytes()
        return msg

    def image_callback(self, msg: Image):
        try:
            frame = self.ros_to_bgr(msg)

            result = process(
                frame,
                s_max=self.s_max,
                v_min=self.v_min,
                roi_top=self.roi_top
            )

            overlay = draw_overlay(frame, result)

            self.overlay_pub.publish(self.numpy_to_ros(overlay, msg.header, 'bgr8'))
            self.mask_pub.publish(self.numpy_to_ros(result['mask'], msg.header, 'mono8'))

            self.publish_points(self.left_pub, result['left'])
            self.publish_points(self.right_pub, result['right'])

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
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
