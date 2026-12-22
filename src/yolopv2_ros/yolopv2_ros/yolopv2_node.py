"""ROS 2 node publishing YOLOPv2 drivable-area segmentation masks."""

import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from yolopv2_ros.inference import YOLOPv2Inference


class YOLOPv2Node(Node):
    def __init__(self):
        super().__init__("yolopv2_node")

        self.declare_parameter("image_topic", "/camera/rgb/image")
        self.declare_parameter("mask_topic", "/yolopv2/drivable_area")
        self.declare_parameter("weights_path", "")
        self.declare_parameter("yolopv2_repo", "")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("image_size", 640)
        self.declare_parameter("log_every_n_frames", 30)

        image_topic = self.get_parameter("image_topic").value
        mask_topic = self.get_parameter("mask_topic").value
        weights_path = self.get_parameter("weights_path").value
        repo_path = self.get_parameter("yolopv2_repo").value
        device = self.get_parameter("device").value
        image_size = self.get_parameter("image_size").value

        self.log_every_n_frames = max(
            1, int(self.get_parameter("log_every_n_frames").value)
        )

        if not weights_path:
            raise RuntimeError("Set the 'weights_path' parameter to yolopv2.pt.")

        if not repo_path:
            raise RuntimeError(
                "Set the 'yolopv2_repo' parameter to the official YOLOPv2 submodule."
            )

        self.bridge = CvBridge()

        self.get_logger().info(
            f"Loading YOLOPv2 from {repo_path}"
        )
        self.get_logger().info(
            f"Loading checkpoint on {device}: {weights_path}"
        )

        self.inference = YOLOPv2Inference(
            weights_path=weights_path,
            repo_path=repo_path,
            device=device,
            image_size=image_size,
        )

        self.publisher = self.create_publisher(Image, mask_topic, 10)
        self.subscription = self.create_subscription(
            Image, image_topic, self.image_callback, 10
        )

        self.frame_count = 0
        self.last_log_time = time.monotonic()

        self.get_logger().info(f"Subscribed: {image_topic}")
        self.get_logger().info(f"Publishing mono8 masks: {mask_topic}")

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding="bgr8"
            )
            mask = self.inference.predict(frame)

            output = self.bridge.cv2_to_imgmsg(mask, encoding="mono8")
            output.header = msg.header
            self.publisher.publish(output)

            self.frame_count += 1

            if self.frame_count % self.log_every_n_frames == 0:
                now = time.monotonic()
                elapsed = now - self.last_log_time
                fps = self.log_every_n_frames / elapsed if elapsed > 0 else 0.0

                self.get_logger().info(
                    f"Processed {self.frame_count} frames; "
                    f"recent throughput: {fps:.2f} FPS"
                )
                self.last_log_time = now

        except Exception as exc:
            self.get_logger().error(f"Frame processing failed: {exc}")


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = YOLOPv2Node()
        rclpy.spin(node)
    except Exception as exc:
        if node is not None:
            node.get_logger().fatal(str(exc))
        else:
            print(f"YOLOPv2 node startup failed: {exc}")
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
