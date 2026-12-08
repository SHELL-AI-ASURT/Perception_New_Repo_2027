import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraWrapper(Node):
    def __init__(self):
        super().__init__('camera_wrapper')

        self.declare_parameter('source', '0')
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('topic', '/camera/rgb/image')
        self.declare_parameter('frame_id', 'camera_link')

        self.source = self.get_parameter('source').value
        self.fps = float(self.get_parameter('fps').value)
        self.topic = self.get_parameter('topic').value
        self.frame_id = self.get_parameter('frame_id').value

        if str(self.source).isdigit():
            self.source = int(self.source)

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.get_logger().error(f'Cannot open source: {self.source}')
            raise RuntimeError(f'Cannot open source: {self.source}')

        self.pub = self.create_publisher(Image, self.topic, 10)
        self.timer = self.create_timer(1.0 / self.fps, self.timer_callback)

        self.get_logger().info(
            f'Camera wrapper started: {self.source} -> {self.topic} at {self.fps} fps'
        )

    def timer_callback(self):
        ok, frame = self.cap.read()
        if not ok:
            if isinstance(self.source, str):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        img = np.ascontiguousarray(frame, dtype=np.uint8)
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.height = int(img.shape[0])
        msg.width = int(img.shape[1])
        msg.encoding = 'bgr8'
        msg.is_bigendian = False
        msg.step = int(img.shape[1] * 3)
        msg.data = img.tobytes()
        self.pub.publish(msg)

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraWrapper()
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
