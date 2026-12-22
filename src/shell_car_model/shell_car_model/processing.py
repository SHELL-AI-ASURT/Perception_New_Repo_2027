import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class ImageProcessingNode(Node):

    def __init__(self):
        super().__init__('image_processing_node')

        self.declare_parameter('input_topic', '/camera/rgb/image')
        self.declare_parameter('output_topic', '/camera/processed/image')

        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value

        self.frame_count = 0

        self.subscription = self.create_subscription(
            Image,
            input_topic,
            self.image_callback,
            10
        )

        self.publisher = self.create_publisher(
            Image,
            output_topic,
            10
        )

        self.get_logger().info(f'Image Processing Node started! ({input_topic} -> {output_topic})')
        self.get_logger().info('Image Quality Monitoring enabled.')

    def validate_image(self, msg):
        if msg.width == 0 or msg.height == 0 or not msg.data:
            self.get_logger().warning('Invalid or empty image.')
            return False

        if msg.encoding not in ['rgb8', 'bgr8', 'bgra8', 'rgba8', 'mono8']:
            self.get_logger().warning(f'Unsupported encoding: {msg.encoding}')
            return False

        return True

    def convert_image(self, msg):
        try:
            if msg.encoding == 'mono8':
                return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
            return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        except Exception as error:
            self.get_logger().error(f'Image conversion failed: {error}')
            return None

    def assess_image_quality(self, image, encoding):
        if encoding == 'rgb8':
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif encoding == 'bgr8':
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif encoding == 'bgra8':
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif encoding == 'rgba8':
            gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        else:
            gray = image

        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        overexposure = float(np.mean(gray >= 250) * 100)

        return brightness, contrast, sharpness, overexposure

    def process_image(self, image):
        return image

    def publish_image(self, image, original_msg):
        img = np.ascontiguousarray(image, dtype=np.uint8)
        output_msg = Image()
        output_msg.header = original_msg.header
        output_msg.height = int(img.shape[0])
        output_msg.width = int(img.shape[1])
        output_msg.encoding = original_msg.encoding
        output_msg.is_bigendian = False
        channels = img.shape[2] if img.ndim == 3 else 1
        output_msg.step = int(img.shape[1] * channels)
        output_msg.data = img.tobytes()
        self.publisher.publish(output_msg)

    def image_callback(self, msg):
        if not self.validate_image(msg):
            return

        image = self.convert_image(msg)
        if image is None:
            return

        brightness, contrast, sharpness, overexposure = (
            self.assess_image_quality(image, msg.encoding)
        )

        processed_image = self.process_image(image)
        self.publish_image(processed_image, msg)

        self.frame_count += 1
        if self.frame_count % 30 == 0:
            self.get_logger().info(
                f'Image Quality Report | '
                f'Brightness: {brightness:.2f} | '
                f'Contrast: {contrast:.2f} | '
                f'Sharpness: {sharpness:.2f} | '
                f'Overexposure: {overexposure:.2f}%'
            )


def main(args=None):
    rclpy.init(args=args)
    node = ImageProcessingNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
