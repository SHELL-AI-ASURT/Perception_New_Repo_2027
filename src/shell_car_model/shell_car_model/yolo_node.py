import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class YoloDetectionNode(Node):
    def __init__(self):
        super().__init__('yolo_detection_node')
        self.declare_parameter('model_path', __import__('os').path.join(__import__('ament_index_python.packages').packages.get_package_share_directory('shell_car_model'), 'models', 'best.pt'))
        self.declare_parameter('confidence', 0.5)

        model_path = self.get_parameter('model_path').value
        self.conf = float(self.get_parameter('confidence').value)

        self.get_logger().info(f'Loading trained cone model: {model_path}')
        self.model = YOLO(model_path)
        self.got_frame = False

        self.image_sub = self.create_subscription(
            Image,
            '/camera/rgb/image',
            self.image_callback,
            10
        )

        self.det_pub = self.create_publisher(Detection2DArray, '/perception/detections_2d', 10)
        self.debug_pub = self.create_publisher(Image, '/perception/yolo_debug', 10)
        self.get_logger().info('READY! Waiting for simulator image...')

    def image_callback(self, msg: Image):
        if not self.got_frame:
            self.get_logger().info('CONNECTED! Receiving simulator video!')
            self.got_frame = True

        img_np = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == 'rgb8':
            img_np = img_np[:, :, ::-1].copy()

        results = self.model(img_np, conf=self.conf, verbose=False)

        det_array = Detection2DArray()
        det_array.header = msg.header
        detected = []

        for box in results[0].boxes:
            x, y, w, h = box.xywh[0].tolist()
            cls_name = self.model.names[int(box.cls[0].item())]
            score = float(box.conf[0].item())
            detected.append(f'{cls_name} ({score:.2f})')

            det = Detection2D()
            det.header = msg.header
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

        plotted = np.ascontiguousarray(results[0].plot(), dtype=np.uint8)
        debug_msg = Image()
        debug_msg.header = msg.header
        debug_msg.height = int(plotted.shape[0])
        debug_msg.width = int(plotted.shape[1])
        debug_msg.encoding = 'bgr8'
        debug_msg.is_bigendian = False
        debug_msg.step = int(plotted.shape[1] * 3)
        debug_msg.data = plotted.tobytes()
        self.debug_pub.publish(debug_msg)


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


