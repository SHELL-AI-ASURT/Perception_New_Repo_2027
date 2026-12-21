#!/usr/bin/env python3
"""Lidar-camera late fusion node (ROS 2 Humble).

Idea
    Lidar knows WHERE an obstacle is (accurate 3D), camera/YOLO knows WHAT it
    is (class label). This node projects every lidar obstacle centroid into
    the camera image and gives it the label of the YOLO box it falls into.

Pipeline
    lidar_detection --/lidar_detection/objects--------+
    yolo_node -------/perception/detections_2d--------+--> fusion_node
    gz bridge -------/camera/camera_info--------------+
    TF (robot_state_publisher): lidar_frame -> camera frame

Subscribes
    objects_topic     std_msgs/Float32MultiArray  [id, cx, cy, cz, radius] * N
                      (no header, so the frame comes from param lidar_frame)
    detections_topic  vision_msgs/Detection2DArray
    camera_info_topic sensor_msgs/CameraInfo

Publishes
    /fusion/objects   vision_msgs/Detection3DArray (in output_frame)
        every lidar obstacle; class_id = YOLO class if matched, else 'unknown'
        id field = '<lidar_id>'; score = YOLO score (0.0 if unmatched)
    /fusion/markers   visualization_msgs/MarkerArray (RViz)

Timing
    /lidar_detection/objects has no timestamp, so we cannot use
    message_filters. We keep the latest lidar message with its ARRIVAL time
    and fuse it on every YOLO message if it is younger than max_lidar_age.
    Fix later: have lidar_detection publish a stamped message.
"""
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import (Detection2DArray, Detection3D, Detection3DArray,
                             ObjectHypothesisWithPose)
from visualization_msgs.msg import Marker, MarkerArray

FIELDS_PER_OBJECT = 5

# Body frame (x fwd, y left, z up) -> optical frame (x right, y down, z fwd)
R_BODY_TO_OPTICAL = np.array([[0.0, -1.0, 0.0],
                              [0.0, 0.0, -1.0],
                              [1.0, 0.0, 0.0]])


# --------------------------------------------------------------------------
# Pure functions (no ROS objects, easy to unit test)
# --------------------------------------------------------------------------
def parse_objects(data):
    """Flat [id, cx, cy, cz, r, ...] -> (ids (N,), xyz (N,3), radius (N,))."""
    arr = np.asarray(data, dtype=np.float64)
    n = len(arr) // FIELDS_PER_OBJECT
    arr = arr[:n * FIELDS_PER_OBJECT].reshape(n, FIELDS_PER_OBJECT)
    return arr[:, 0].astype(int), arr[:, 1:4], arr[:, 4]


def quat_to_rot(x, y, z, w):
    """Unit quaternion -> 3x3 rotation matrix."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_points(pts, rot, trans):
    """Apply p' = R p + t to (N,3) points."""
    return pts @ rot.T + trans


def project_points(pts_optical, K):
    """Pinhole projection. Returns (uv (N,2), depth (N,)). depth<=0 is behind."""
    z = pts_optical[:, 2]
    safe = np.where(z > 1e-6, z, np.nan)
    u = K[0, 0] * pts_optical[:, 0] / safe + K[0, 2]
    v = K[1, 1] * pts_optical[:, 1] / safe + K[1, 2]
    return np.column_stack((u, v)), z


def match_objects_to_boxes(uv, depth, boxes, img_w, img_h,
                           box_margin=0.1, max_norm_dist=1.0,
                           center_weight=2.0):
    """Greedy 1-to-1 match of projected lidar objects to 2D boxes.

    boxes: (M,4) array of [cx, cy, w, h] in pixels.
    A pair is a candidate if the projected point is in front of the camera,
    inside the image, and inside the box grown by box_margin on each side.
    Cost = depth + center_weight * norm, where norm is the distance from the
    box centre over the box half-size (0 = centre, 1 = edge). Depth dominates,
    so a near object beats a far one behind it (occlusion); center_weight (m)
    only decides between objects at similar depth.
    Returns dict {object_index: box_index}.
    """
    n, m = len(uv), len(boxes)
    if n == 0 or m == 0:
        return {}

    valid = (depth > 0.0) & np.isfinite(uv).all(axis=1)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < img_w)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < img_h)

    half = boxes[:, 2:4] / 2.0 * (1.0 + box_margin)          # (M,2)
    half = np.maximum(half, 1.0)
    d = (uv[:, None, :] - boxes[None, :, 0:2]) / half[None]   # (N,M,2)
    norm = np.abs(d).max(axis=2)                              # (N,M) Chebyshev
    inside = norm <= max_norm_dist
    cost = np.where(inside & valid[:, None],
                    depth[:, None] + center_weight * norm, np.inf)

    matches = {}
    used_obj, used_box = set(), set()
    for flat in np.argsort(cost, axis=None):
        i, j = np.unravel_index(flat, cost.shape)
        if not np.isfinite(cost[i, j]):
            break
        if i in used_obj or j in used_box:
            continue
        matches[int(i)] = int(j)
        used_obj.add(i)
        used_box.add(j)
    return matches


# --------------------------------------------------------------------------
# ROS node
# --------------------------------------------------------------------------
class FusionNode(Node):
    def __init__(self):
        super().__init__('fusion_node')

        self.declare_parameter('objects_topic', '/lidar_detection/objects')
        self.declare_parameter('detections_topic', '/perception/detections_2d')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('lidar_frame', 'velodyne_link')
        self.declare_parameter('output_frame', '')          # '' = lidar_frame
        # 'auto': treat camera frame as optical only if its name has 'optical'
        self.declare_parameter('camera_optical', 'auto')    # auto|true|false
        self.declare_parameter('max_lidar_age', 0.3)        # s
        self.declare_parameter('box_margin', 0.15)          # grow boxes by 15%
        self.declare_parameter('center_weight', 2.0)        # m per box half-size
        self.declare_parameter('camera_frame', 'zed_link')  # if header is empty
        self.declare_parameter('static_tf', True)           # cache rig TFs
        self.declare_parameter('min_score', 0.0)
        self.declare_parameter('publish_unmatched', True)
        self.declare_parameter('marker_lifetime', 0.5)      # s

        p = self.get_parameter
        self.lidar_frame = p('lidar_frame').value
        self.output_frame = p('output_frame').value or self.lidar_frame

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.K = None
        self.img_size = None
        self.lidar = None          # (ids, xyz, radius)
        self.lidar_time = None     # arrival time (node clock)
        self.prev_ids = set()
        self.tf_cache = {}

        self.create_subscription(Float32MultiArray, p('objects_topic').value,
                                 self.objects_cb, 10)
        self.create_subscription(Detection2DArray, p('detections_topic').value,
                                 self.detections_cb, 10)
        self.create_subscription(CameraInfo, p('camera_info_topic').value,
                                 self.info_cb, qos_profile_sensor_data)

        self.pub = self.create_publisher(Detection3DArray, '/fusion/objects', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/fusion/markers', 10)
        self.get_logger().info(
            f'fusion_node: lidar frame "{self.lidar_frame}", '
            f'output frame "{self.output_frame}"')

    # ---------------- inputs ----------------
    def info_cb(self, msg):
        if msg.k[0] == 0.0 or msg.width == 0:
            self.get_logger().warn('camera_info has zero K/size, ignoring',
                                   throttle_duration_sec=2.0)
            return
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.img_size = (msg.width, msg.height)

    def objects_cb(self, msg):
        self.lidar = parse_objects(msg.data)
        self.lidar_time = self.get_clock().now()

    # ---------------- helpers ----------------
    def lookup(self, target, source):
        """Latest TF source->target as (R, t), or None. Non-blocking.

        Lidar and camera are bolted to the car, so with static_tf=True the
        first successful lookup is cached and reused.
        """
        key = (target, source)
        static = self.get_parameter('static_tf').value
        if static and key in self.tf_cache:
            return self.tf_cache[key]
        try:
            tf = self.tf_buffer.lookup_transform(target, source, Time())
        except TransformException as e:
            self.get_logger().warn(f'TF {source}->{target}: {e}',
                                   throttle_duration_sec=2.0)
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        out = quat_to_rot(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])
        if static:
            self.tf_cache[key] = out
        return out

    def is_optical(self, frame):
        mode = str(self.get_parameter('camera_optical').value).lower()
        if mode == 'auto':
            return 'optical' in frame
        return mode == 'true'

    # ---------------- fusion ----------------
    def detections_cb(self, msg):
        if self.K is None:
            self.get_logger().warn('Waiting for camera_info...',
                                   throttle_duration_sec=2.0)
            return
        if self.lidar is None:
            return
        age = (self.get_clock().now() - self.lidar_time).nanoseconds * 1e-9
        if age > self.get_parameter('max_lidar_age').value:
            self.get_logger().warn(f'Lidar objects too old ({age:.2f}s), skip',
                                   throttle_duration_sec=2.0)
            return

        ids, xyz, radius = self.lidar
        cam_frame = msg.header.frame_id
        if not cam_frame:
            cam_frame = self.get_parameter('camera_frame').value
            self.get_logger().warn(
                f'detections have empty frame_id, using "{cam_frame}"',
                throttle_duration_sec=5.0)
        tf_cam = self.lookup(cam_frame, self.lidar_frame)
        if tf_cam is None:
            return

        pts_cam = transform_points(xyz, *tf_cam)
        if not self.is_optical(cam_frame):
            pts_cam = pts_cam @ R_BODY_TO_OPTICAL.T
        uv, depth = project_points(pts_cam, self.K)

        min_score = self.get_parameter('min_score').value
        # results are not guaranteed sorted: take the best hypothesis
        dets, best = [], []
        for d in msg.detections:
            if not d.results:
                continue
            h = max(d.results, key=lambda r: r.hypothesis.score).hypothesis
            if h.score >= min_score:
                dets.append(d)
                best.append(h)
        boxes = np.array([[d.bbox.center.position.x, d.bbox.center.position.y,
                           d.bbox.size_x, d.bbox.size_y] for d in dets]
                         ).reshape(-1, 4)

        matches = match_objects_to_boxes(
            uv, depth, boxes, self.img_size[0], self.img_size[1],
            box_margin=self.get_parameter('box_margin').value,
            center_weight=self.get_parameter('center_weight').value)

        if self.output_frame != self.lidar_frame:
            tf_out = self.lookup(self.output_frame, self.lidar_frame)
            if tf_out is None:
                return
            xyz_out = transform_points(xyz, *tf_out)
        else:
            xyz_out = xyz

        out = Detection3DArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.output_frame
        keep_unmatched = self.get_parameter('publish_unmatched').value

        for i in range(len(ids)):
            j = matches.get(i)
            if j is None and not keep_unmatched:
                continue
            det = Detection3D()
            det.header = out.header
            det.id = str(int(ids[i]))
            det.bbox.center.position.x = float(xyz_out[i, 0])
            det.bbox.center.position.y = float(xyz_out[i, 1])
            det.bbox.center.position.z = float(xyz_out[i, 2])
            det.bbox.center.orientation.w = 1.0
            det.bbox.size.x = det.bbox.size.y = float(2.0 * radius[i])
            det.bbox.size.z = 1.0
            hyp = ObjectHypothesisWithPose()
            if j is not None:
                src = best[j]
                hyp.hypothesis.class_id = src.class_id
                hyp.hypothesis.score = float(src.score)
            else:
                hyp.hypothesis.class_id = 'unknown'
                hyp.hypothesis.score = 0.0
            hyp.pose.pose = det.bbox.center
            det.results.append(hyp)
            out.detections.append(det)

        self.pub.publish(out)
        self.marker_pub.publish(self.make_markers(out))
        self.get_logger().info(
            f'{len(matches)}/{len(ids)} lidar objects labelled '
            f'({len(dets)} YOLO boxes, lidar age {age:.2f}s)',
            throttle_duration_sec=1.0)

    def make_markers(self, arr):
        life = Duration(
            seconds=float(self.get_parameter('marker_lifetime').value)).to_msg()
        out = MarkerArray()
        current = set()
        for k, det in enumerate(arr.detections):
            hyp = det.results[0].hypothesis
            matched = hyp.class_id != 'unknown'
            current.add(k)

            cyl = Marker()
            cyl.header.frame_id = arr.header.frame_id
            cyl.ns, cyl.id, cyl.type = 'fusion_obj', k, Marker.CYLINDER
            cyl.action, cyl.lifetime = Marker.ADD, life
            cyl.pose = det.bbox.center
            cyl.scale.x = cyl.scale.y = max(det.bbox.size.x, 0.1)
            cyl.scale.z = det.bbox.size.z
            cyl.color.a = 0.6
            if matched:
                cyl.color.r, cyl.color.g = 1.0, 0.8
            else:
                cyl.color.r = cyl.color.g = cyl.color.b = 0.5
            out.markers.append(cyl)

            txt = Marker()
            txt.header.frame_id = arr.header.frame_id
            txt.ns, txt.id, txt.type = 'fusion_label', k, Marker.TEXT_VIEW_FACING
            txt.action, txt.lifetime = Marker.ADD, life
            # copy fields: assigning the Pose object would share it with det
            txt.pose.position.x = det.bbox.center.position.x
            txt.pose.position.y = det.bbox.center.position.y
            txt.pose.position.z = det.bbox.center.position.z + 1.0
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.4
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            txt.text = (f'{hyp.class_id} {hyp.score:.2f}' if matched
                        else f'OBJ #{det.id}')
            out.markers.append(txt)

        for k in self.prev_ids - current:
            for ns in ('fusion_obj', 'fusion_label'):
                d = Marker()
                d.header.frame_id = arr.header.frame_id
                d.ns, d.id, d.action = ns, k, Marker.DELETE
                out.markers.append(d)
        self.prev_ids = current
        return out


def main(args=None):
    rclpy.init(args=args)
    node = FusionNode()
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
