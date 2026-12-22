import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class ObstaclesWebcamTest(Node):
    def __init__(self):
        super().__init__('obstacles_webcam_test')

        # Auto-detect the first working laptop webcam index (0, 1, or 2)
        self.declare_parameter('camera_index', -1)
        req_idx = self.get_parameter('camera_index').value

        self.cap = None
        indices = [req_idx] if req_idx >= 0 else [0, 1, 2, 4]
        for idx in indices:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    self.cap = cap
                    self.get_logger().info(f'Opened laptop webcam on /dev/video{idx}')
                    break
                cap.release()

        if self.cap is None:
            raise RuntimeError('Could not open any laptop webcam! Close other camera apps first.')

        # Publishers for RViz2 visualization and 2D detections
        self.debug_pub = self.create_publisher(Image, '/perception/obstacles_debug', 10)
        self.det_pub = self.create_publisher(Detection2DArray, '/perception/detections_2d', 10)

        # Run at ~30 FPS
        self.timer = self.create_timer(0.033, self.timer_cb)
        self.get_logger().info('Obstacles Webcam Test Node READY! Hold up a blue bottle...')

    def timer_cb(self):
        ret, bgr = self.cap.read()
        if not ret:
            return

        h, w, _ = bgr.shape
        det_array = Detection2DArray()
        det_array.header.stamp = self.get_clock().now().to_msg()
        det_array.header.frame_id = 'webcam_link'

        # 1. Blue HSV filter
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([100, 80, 60]), np.array([135, 255, 255]))

        # 2. Vertical closing kernel bridges shiny glare streaks across the bottle
        glare_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 25))
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, glare_kernel)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) < 500:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # 3. Aspect ratio check: bottles/pins are taller than they are wide
            if bh < bw * 1.3:
                continue

            det = Detection2D()
            det.header = det_array.header
            det.bbox.center.position.x = float(x + bw / 2.0)
            det.bbox.center.position.y = float(y + bh / 2.0)
            det.bbox.size_x = float(bw)
            det.bbox.size_y = float(bh)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = 'blue_pin_test'
            hyp.hypothesis.score = 0.90
            det.results.append(hyp)
            det_array.detections.append(det)

            # Draw detection box on debug feed
            cv2.rectangle(bgr, (x, y), (x + bw, y + bh), (255, 100, 0), 2)
            cv2.putText(
                bgr, 'Blue Object Detected', (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2
            )

        self.det_pub.publish(det_array)

        debug_msg = Image()
        debug_msg.header = det_array.header
        debug_msg.height = h
        debug_msg.width = w
        debug_msg.encoding = 'bgr8'
        debug_msg.step = w * 3
        debug_msg.data = bgr.tobytes()
        self.debug_pub.publish(debug_msg)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ObstaclesWebcamTest()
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
