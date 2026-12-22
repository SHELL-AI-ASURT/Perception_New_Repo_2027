import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
import message_filters


class ObstaclesNode(Node):
    def __init__(self):
        super().__init__('obstacles')

        self.declare_parameter('camera_height_m', 0.50)
        self.declare_parameter('desk_test_mode', False)
        self.cam_h = self.get_parameter('camera_height_m').value
        self.desk_test = self.get_parameter('desk_test_mode').value

        # Subscribe to zed_adapter topics
        rgb_sub = message_filters.Subscriber(self, Image, '/camera/rgb/image', qos_profile=qos_profile_sensor_data)
        depth_sub = message_filters.Subscriber(self, Image, '/camera/depth/image', qos_profile=qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera/rgb/camera_info', self.info_cb, qos_profile_sensor_data)

        self.ts = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub], queue_size=10, slop=0.2
        )
        self.ts.registerCallback(self.sync_cb)

        # Publish directly to your existing projection node
        self.det_pub = self.create_publisher(Detection2DArray, '/perception/detections_2d', 10)
        self.debug_pub = self.create_publisher(Image, '/perception/obstacles_debug', 10)

        self.fx = self.fy = self.cx = self.cy = None
        self.get_logger().info(
            f'Hybrid Blue-Pin Node Started! (cam_h={self.cam_h}m, desk_test_mode={self.desk_test})'
        )

    def info_cb(self, msg: CameraInfo):
        self.fx = msg.k[0]
        self.cx = msg.k[2]
        self.fy = msg.k[4]
        self.cy = msg.k[5]

    def sync_cb(self, rgb_msg: Image, depth_msg: Image):
        if self.fx is None:
            return

        bgr = np.frombuffer(rgb_msg.data, dtype=np.uint8).reshape(
            (rgb_msg.height, rgb_msg.width, 3)
        ).copy()
        depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(
            (depth_msg.height, depth_msg.width)
        )
        if rgb_msg.encoding == 'rgb8':
            bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
        h, w, _ = bgr.shape

        # Ignore top 35% of image (upper sky)
        roi_y = int(h * 0.35)
        roi_bgr = bgr[roi_y:, :]
        roi_depth = depth[roi_y:, :]

        det_array = Detection2DArray()
        det_array.header = rgb_msg.header

        # Article 408f physical bounds (0.45m diameter x 1.10m height)
        min_w, max_w = (0.05, 0.70) if self.desk_test else (0.25, 0.65)
        min_h, max_h = (0.15, 1.40) if self.desk_test else (0.70, 1.35)

        # ----------------------------------------------------------
        # STEP 1: COLOR + GLARE STITCHING (Finds shiny blue shape)
        # ----------------------------------------------------------
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, np.array([100, 80, 60]), np.array([135, 255, 255]))

        glare_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 25))
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, glare_kernel)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) < 250:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh < bw * 0.7:  # Must be taller than wide
                continue

            # Extract valid depth pixels inside the blue box (skips 0.0 shiny center holes)
            box_depth = roi_depth[y:y + bh, x:x + bw]
            valid_mask = (box_depth > 0.3) & (box_depth < 15.0)
            if np.count_nonzero(valid_mask) < 15:
                continue

            Z = float(np.median(box_depth[valid_mask]))

            # ----------------------------------------------------------
            # STEP 2: GROUND-PLANE HEIGHT CHECK (Same exact object)
            # ----------------------------------------------------------
            v_local, _ = np.where(valid_mask)
            v_full = v_local + y + roi_y
            Y_3d = (v_full - self.cy) * box_depth[valid_mask] / self.fy

            # Check that the object's valid pixels stick >10cm above the road and <1.5m high
            # (In camera optical frame, +Y points down toward the ground)
            min_y_top = float(np.percentile(Y_3d, 10))      # Highest point of the object
            max_y_bottom = float(np.percentile(Y_3d, 90))   # Lowest point near the road

            is_above_road = min_y_top < (self.cam_h - 0.10)
            is_below_ceiling = min_y_top > (self.cam_h - 1.50)
            is_grounded = abs(max_y_bottom - self.cam_h) < 0.35  # Base is near road level

            if not (is_above_road and is_below_ceiling and is_grounded):
                continue

            # ----------------------------------------------------------
            # STEP 3: ARTICLE 408 PHYSICAL SIZE CHECK (0.45m x 1.10m)
            # ----------------------------------------------------------
            real_w = (bw * Z) / self.fx
            real_h = (bh * Z) / self.fy
            if not (min_w <= real_w <= max_w and min_h <= real_h <= max_h):
                continue

            # All 3 checks passed -> Publish bounding box to projection node
            full_y = y + roi_y
            det = Detection2D()
            det.header = det_array.header
            det.bbox.center.position.x = float(x + bw / 2.0)
            det.bbox.center.position.y = float(full_y + bh / 2.0)
            det.bbox.size_x = float(bw)
            det.bbox.size_y = float(bh)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = 'blue_pin'
            hyp.hypothesis.score = 0.95
            det.results.append(hyp)
            det_array.detections.append(det)

            cv2.rectangle(bgr, (x, full_y), (x + bw, full_y + bh), (255, 100, 0), 2)
            cv2.putText(
                bgr, f'Pin Z={Z:.2f}m ({real_w:.2f}x{real_h:.2f}m)',
                (x, full_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2
            )

        self.det_pub.publish(det_array)

        debug_msg = Image()
        debug_msg.header = rgb_msg.header
        debug_msg.height = h
        debug_msg.width = w
        debug_msg.encoding = 'bgr8'
        debug_msg.step = w * 3
        debug_msg.data = bgr.tobytes()
        self.debug_pub.publish(debug_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObstaclesNode()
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
