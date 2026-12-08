import os
import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO

from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    ObjectHypothesisWithPose
)


class YoloWebcamTestNode(Node):

    def __init__(self):
        super().__init__('yolo_webcam_test_node')

        # Webcam parameters (defaults to your trained cone model)
        self.declare_parameter('camera_index', 0)
        self.declare_parameter('confidence', 0.25)
        self.declare_parameter('model_path', __import__('os').path.join(__import__('ament_index_python.packages').packages.get_package_share_directory('shell_car_model'), 'models', 'best.pt'))

        camera_index = int(self.get_parameter('camera_index').value)
        self.conf = float(self.get_parameter('confidence').value)
        model_path = self.get_parameter('model_path').value

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f'YOLO model not found: {model_path}'
            )

        self.get_logger().info(f'Loading trained cone model: {model_path}')
        self.model = YOLO(model_path)

        # Open the laptop webcam using OpenCV
        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f'Cannot open webcam with camera index {camera_index}'
            )

        self.get_logger().info('Laptop webcam opened successfully!')

        # Detection publisher
        self.det_pub = self.create_publisher(
            Detection2DArray,
            '/perception/detections_2d',
            10
        )

        # Debug image publisher for RViz2 / rqt_image_view
        self.debug_pub = self.create_publisher(
            Image,
            '/perception/yolo_debug',
            10
        )

        # Capture and process a webcam frame every 30ms (~33 FPS)
        self.timer = self.create_timer(0.03, self.camera_callback)

        self.get_logger().info('YOLO Webcam Test Node is READY!')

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
        stamp = self.get_clock().now().to_msg()
        det_array.header.stamp = stamp
        det_array.header.frame_id = 'webcam'

        detected = []

        for box in results[0].boxes:
            x, y, w, h = box.xywh[0].tolist()
            cls_name = self.model.names[int(box.cls[0].item())]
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
            self.get_logger().info(f'DETECTED: {", ".join(detected)}')

        self.det_pub.publish(det_array)

        # Draw YOLO detections on the image and convert via pure NumPy
        plotted = np.ascontiguousarray(results[0].plot(), dtype=np.uint8)
        debug_msg = Image()
        debug_msg.header = det_array.header
        debug_msg.height = int(plotted.shape[0])
        debug_msg.width = int(plotted.shape[1])
        debug_msg.encoding = 'bgr8'
        debug_msg.is_bigendian = False
        debug_msg.step = int(plotted.shape[1] * 3)
        debug_msg.data = plotted.tobytes()
        self.debug_pub.publish(debug_msg)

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
