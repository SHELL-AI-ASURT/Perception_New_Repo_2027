import os
import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose
)

from ament_index_python.packages import get_package_share_directory


class YoloWebcamTestNode(Node):

    def __init__(self):
        super().__init__('yolo_webcam_test_node')

        # CHANGED: Webcam parameters instead of simulator image subscription
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('confidence', 0.25)
        self.declare_parameter('model_path', '')

        camera_index = int(self.get_parameter('camera_index').value)
        self.conf = float(self.get_parameter('confidence').value)
        model_path = self.get_parameter('model_path').value

        # Same model-loading approach as the original YOLO node
        if not model_path:
            package_share = get_package_share_directory('shell_car_model')
            model_path = os.path.join(
                package_share,
                'models',
                'yolov8n.pt'
            )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'YOLO model not found: {model_path}'
            )

        self.get_logger().info(f'Loading YOLO model: {model_path}')
        self.model = YOLO(model_path)

        # CHANGED: CvBridge converts OpenCV frames into ROS Image messages
        self.bridge = CvBridge()

        # CHANGED: Open the laptop webcam using OpenCV
        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f'Cannot open webcam with camera index {camera_index}'
            )

        self.get_logger().info('Laptop webcam opened successfully!')

        # Same detection publisher as the original node
        self.det_pub = self.create_publisher(
            Detection2DArray,
            '/perception/detections_2d',
            10
        )

        # Same debug image topic
        self.debug_pub = self.create_publisher(
            Image,
            '/perception/yolo_debug',
            10
        )

        # CHANGED: Timer replaces the simulator image subscription.
        # It captures and processes a webcam frame periodically.
        self.timer = self.create_timer(0.03, self.camera_callback)

        self.get_logger().info('YOLO Webcam Test Node is READY!')

    # CHANGED: This callback captures frames directly from the laptop camera
    def camera_callback(self):

        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().warning('Failed to read webcam frame')
            return

        # OpenCV webcam frames are already in BGR format
        results = self.model(
            frame,
            conf=self.conf,
            verbose=False
        )

        det_array = Detection2DArray()

        # CHANGED: Create a ROS timestamp for the webcam frame
        stamp = self.get_clock().now().to_msg()
        det_array.header.stamp = stamp
        det_array.header.frame_id = 'webcam'

        detected = []

        # SAME: Original YOLO detection logic
        for box in results[0].boxes:

            x, y, w, h = box.xywh[0].tolist()

            cls_name = self.model.names[
                int(box.cls[0].item())
            ]

            score = float(box.conf[0].item())

            detected.append(f'{cls_name} ({score:.2f})')

            det = Detection2D()
            det.header = det_array.header

            det.bbox.center.position.x = float(x)
            det.bbox.center.position.y = float(y)

            det.bbox.size_x = float(w)
            det.bbox.size_y = float(h)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = cls_name
            hyp.hypothesis.score = score

            det.results.append(hyp)
            det_array.detections.append(det)

        if detected:
            self.get_logger().info(
                f'DETECTED: {", ".join(detected)}'
            )

        self.det_pub.publish(det_array)

        # SAME: Draw YOLO detections on the image
        plotted = np.ascontiguousarray(
            results[0].plot(),
            dtype=np.uint8
        )

        # CHANGED: Convert the OpenCV debug frame into a ROS Image message
        debug_msg = self.bridge.cv2_to_imgmsg(
            plotted,
            encoding='bgr8'
        )

        debug_msg.header = det_array.header
        self.debug_pub.publish(debug_msg)

    # CHANGED: Release the webcam when the node shuts down
    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)
    node = YoloWebcamTestNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()