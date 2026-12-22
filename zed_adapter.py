import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class ZedAdapter(Node):
    def __init__(self):
        super().__init__('zed_adapter')

        # 1. Configurable ZED 2i input topic names
        self.declare_parameter('zed_rgb_topic', '/zed/zed_node/rgb/color/rect/image')
        self.declare_parameter('zed_depth_topic', '/zed/zed_node/depth/depth_registered')
        self.declare_parameter('zed_info_topic', '/zed/zed_node/rgb/color/rect/camera_info')

        rgb_in = self.get_parameter('zed_rgb_topic').value
        depth_in = self.get_parameter('zed_depth_topic').value
        info_in = self.get_parameter('zed_info_topic').value

        # 2. Publishers matching your existing perception pipeline
        self.rgb_pub = self.create_publisher(Image, '/camera/rgb/image', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image', 10)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/rgb/camera_info', 10)

        # 3. Subscribers listening to the ZED wrapper with sensor QoS
        self.create_subscription(Image, rgb_in, self.rgb_cb, qos_profile_sensor_data)
        self.create_subscription(Image, depth_in, self.depth_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_in, self.info_cb, qos_profile_sensor_data)

        self.get_logger().info(f'ZED Adapter ready: waiting for {rgb_in} -> /camera/rgb/image (bgr8)')

    def rgb_cb(self, msg: Image):
        # Convert 4-channel bgra8 -> 3-channel bgr8 for OpenCV & YOLO
        if msg.encoding == 'bgra8':
            bgra = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 4))
            bgr = np.ascontiguousarray(bgra[:, :, :3])

            out = Image()
            out.header = msg.header
            out.height = msg.height
            out.width = msg.width
            out.encoding = 'bgr8'
            out.is_bigendian = False
            out.step = msg.width * 3
            out.data = bgr.tobytes()
            self.rgb_pub.publish(out)
        else:
            self.rgb_pub.publish(msg)

    def depth_cb(self, msg: Image):
        # Replace NaN / Inf stereo depth pixels with 0.0
        if msg.encoding == '32FC1':
            depth = np.frombuffer(msg.data, dtype=np.float32).copy()
            depth[~np.isfinite(depth)] = 0.0

            out = Image()
            out.header = msg.header
            out.height = msg.height
            out.width = msg.width
            out.encoding = '32FC1'
            out.is_bigendian = msg.is_bigendian
            out.step = msg.step
            out.data = depth.tobytes()
            self.depth_pub.publish(out)
        else:
            self.depth_pub.publish(msg)

    def info_cb(self, msg: CameraInfo):
        # Forward lens calibration matrix unchanged
        self.info_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ZedAdapter()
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
