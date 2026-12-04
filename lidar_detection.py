#!/usr/bin/env python3
"""LIDAR detection node (ROS 2 Humble).

Job of this node:
    1) Detect and classify the track boundaries FIRST, assigning persistent IDs
       (id=0 for Left boundary, id=1 for Right boundary) and publishing them on
       dedicated boundary topics so they are never treated as obstacles.
    2) Cluster and output the remaining non-boundary points as obstacles/objects.

Pipeline
    lidar_processing_node --/filtered_lidar_point_cloud--> ground_removal_node
    --/ground_removed_point_cloud--> lidar_detection

Subscribes
    input_topic (default /ground_removed_point_cloud)  sensor_msgs/PointCloud2

Publishes
    /lidar_detection/boundaries        std_msgs/Float32MultiArray
        flat array, 10 floats per boundary:
        [id, side, cx, cy, cz, radius, size_x, size_y, size_z, num_points]
        where id=0 is Left boundary (side=+1.0), id=1 is Right boundary (side=-1.0)
    /lidar_detection/boundary_markers  visualization_msgs/MarkerArray (RViz)
        orange-red line strip along each boundary + label
    /lidar_detection/objects           std_msgs/Float32MultiArray
        flat array, 5 floats per obstacle (track boundaries excluded):
        [id, cx, cy, cz, radius]
        where (cx, cy, cz) is the obstacle centroid and radius is its XY radius
    /lidar_detection/markers           visualization_msgs/MarkerArray (RViz)
        combined markers: boundaries (orange-red strip + label) and obstacles
        (green box, blue radius cylinder, white label)

All outputs are in the same frame as the input cloud.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from visualization_msgs.msg import Marker, MarkerArray

FIELDS_PER_OBJECT = 5
FIELDS_PER_BOUNDARY = 10
_FLOAT_FORMATS = {PointField.FLOAT32: 'f4', PointField.FLOAT64: 'f8'}


# --------------------------------------------------------------------------
# Pure functions (no ROS objects needed, easy to unit test)
# --------------------------------------------------------------------------
def cloud_to_xyz(msg):
    """PointCloud2 -> (N, 3) float64 array, NaN/inf points removed.

    Reads the raw buffer directly so it works on any ROS 2 distro.
    """
    fields = {f.name: f for f in msg.fields}
    if not all(k in fields for k in ('x', 'y', 'z')):
        raise ValueError('PointCloud2 has no x/y/z fields')
    ftype = fields['x'].datatype
    if ftype not in _FLOAT_FORMATS:
        raise ValueError(f'unsupported x/y/z datatype {ftype}')

    fmt = ('>' if msg.is_bigendian else '<') + _FLOAT_FORMATS[ftype]
    dtype = np.dtype({
        'names': ['x', 'y', 'z'],
        'formats': [fmt, fmt, fmt],
        'offsets': [fields['x'].offset, fields['y'].offset, fields['z'].offset],
        'itemsize': msg.point_step,
    })
    n = len(msg.data) // msg.point_step if msg.point_step else 0
    if n == 0:
        return np.empty((0, 3))
    raw = np.frombuffer(bytes(msg.data), dtype=dtype, count=n)
    pts = np.column_stack((raw['x'], raw['y'], raw['z'])).astype(np.float64)
    return pts[np.isfinite(pts).all(axis=1)]


def euclidean_clusters(points, tolerance, adaptive_k=0.0, max_tolerance=2.0):
    """Euclidean clustering. Returns a list of index arrays (one per cluster).

    Two points are neighbours if their distance < tolerance.
    If adaptive_k > 0 the tolerance grows with range (lidar gets sparser far
    away): tol = tolerance + adaptive_k * mean_range_of_the_two_points,
    capped at max_tolerance.
    """
    n = len(points)
    if n == 0:
        return []
    tree = cKDTree(points)

    if adaptive_k > 0.0:
        ranges = np.linalg.norm(points[:, :2], axis=1)
        r_query = min(tolerance + adaptive_k * ranges.max(), max_tolerance)
        pairs = tree.query_pairs(r=r_query, output_type='ndarray')
        if len(pairs):
            d = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
            thr = tolerance + adaptive_k * 0.5 * (ranges[pairs[:, 0]] +
                                                  ranges[pairs[:, 1]])
            pairs = pairs[d <= np.minimum(thr, max_tolerance)]
    else:
        pairs = tree.query_pairs(r=tolerance, output_type='ndarray')

    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                           shape=(n, n))
    else:
        graph = coo_matrix((n, n))
    _, labels = connected_components(graph, directed=False)

    order = np.argsort(labels, kind='stable')
    splits = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, splits)


def extract_boundary_polyline(cluster_pts, bin_size=0.5):
    """Build an ordered 3D polyline along a boundary wall for visualization.

    Projects XY points onto their dominant principal axis and averages each
    bin so straight and curved barriers render as a clean line strip.
    """
    if len(cluster_pts) < 2:
        return cluster_pts.copy()

    xy = cluster_pts[:, :2]
    mean_xy = xy.mean(axis=0)
    centered = xy - mean_xy
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_axis = eigvecs[:, np.argmax(eigvals)]

    proj = centered @ major_axis
    p_min, p_max = float(proj.min()), float(proj.max())
    if p_max - p_min < 1e-3:
        return np.array([cluster_pts.mean(axis=0)])

    num_bins = max(2, int(np.ceil((p_max - p_min) / bin_size)))
    bin_idx = np.clip(
        ((proj - p_min) / (p_max - p_min) * num_bins).astype(np.int32),
        0, num_bins - 1,
    )

    polyline = []
    for b in range(num_bins):
        mask = bin_idx == b
        if np.any(mask):
            polyline.append(cluster_pts[mask].mean(axis=0))
    return np.asarray(polyline, dtype=np.float64)


def classify_boundary_side(cluster_pts):
    """Return (+1, closest_pt) for Left boundary or (-1, closest_pt) for Right.

    Uses the points closest to the ego vehicle so left/right classification
    remains reliable even on sharp curves.
    """
    dists = np.hypot(cluster_pts[:, 0], cluster_pts[:, 1])
    k = max(1, min(20, len(cluster_pts) // 5))
    closest_idx = np.argpartition(dists, k - 1)[:k]
    closest_pts = cluster_pts[closest_idx]
    side = 1 if float(np.median(closest_pts[:, 1])) >= 0.0 else -1
    anchor = closest_pts.mean(axis=0)
    return side, anchor


def detect_boundaries_and_objects(
    points,
    tolerance,
    min_size,
    max_size,
    boundary_min_length=4.0,
    boundary_min_points=20,
    cluster_2d=True,
    adaptive_k=0.0,
    max_tolerance=2.0,
):
    """Detect track boundaries FIRST, then classify remaining clusters as objects.

    Returns (boundaries, objects):
      - boundaries: list of dicts with persistent IDs
          id=0 (Left boundary, side=+1), id=1 (Right boundary, side=-1),
          plus id=2+ for any extra boundary segments.
          Fields: id, side, label, center, anchor, size, radius, num_points, polyline.
      - objects: list of non-boundary obstacle dicts sorted by range from ego.
          Fields: id, center, size, radius, num_points.
    """
    if len(points) == 0:
        return [], []
    tree_pts = points[:, :2] if cluster_2d else points

    clusters = euclidean_clusters(tree_pts, tolerance, adaptive_k, max_tolerance)

    left_boundaries = []
    right_boundaries = []
    remaining_clusters = []

    # ---- STAGE 1: Detect and extract track boundaries FIRST ----
    for idx in clusters:
        n_pts = int(len(idx))
        if n_pts < min_size:
            continue

        c = points[idx]
        lo, hi = c.min(axis=0), c.max(axis=0)
        center = (lo + hi) / 2.0
        size = hi - lo
        radius = float(np.max(np.hypot(c[:, 0] - center[0],
                                       c[:, 1] - center[1])))
        span_xy = 2.0 * radius

        if n_pts >= boundary_min_points and span_xy >= boundary_min_length:
            side, anchor = classify_boundary_side(c)
            boundary = {
                'side': side,
                'center': center,
                'anchor': anchor,
                'size': size,
                'radius': max(radius, 0.05),
                'num_points': n_pts,
                'polyline': extract_boundary_polyline(c),
            }
            if side > 0:
                left_boundaries.append(boundary)
            else:
                right_boundaries.append(boundary)
        else:
            remaining_clusters.append((c, center, size, radius, n_pts))

    # Assign persistent boundary IDs: Left = 0, Right = 1, extra segments = 2+
    left_boundaries.sort(key=lambda b: b['num_points'], reverse=True)
    right_boundaries.sort(key=lambda b: b['num_points'], reverse=True)

    boundaries = []
    next_extra_id = 2

    for rank, b in enumerate(left_boundaries):
        if rank == 0:
            b['id'] = 0
        else:
            b['id'] = next_extra_id
            next_extra_id += 1
        b['label'] = f"BOUNDARY #{b['id']} (L)"
        boundaries.append(b)

    for rank, b in enumerate(right_boundaries):
        if rank == 0:
            b['id'] = 1
        else:
            b['id'] = next_extra_id
            next_extra_id += 1
        b['label'] = f"BOUNDARY #{b['id']} (R)"
        boundaries.append(b)

    boundaries.sort(key=lambda b: b['id'])

    # ---- STAGE 2: Detect non-boundary obstacles/objects ----
    objects = []
    for c, center, size, _, n_pts in remaining_clusters:
        if n_pts > max_size:
            continue
        centroid = c.mean(axis=0)
        radius = float(np.max(np.hypot(c[:, 0] - centroid[0],
                                       c[:, 1] - centroid[1])))
        objects.append({
            'centroid': centroid,
            'center': center,
            'size': size,
            'radius': max(radius, 0.05),
            'num_points': n_pts,
        })

    objects.sort(key=lambda o: float(np.hypot(o['centroid'][0], o['centroid'][1])))
    for i, o in enumerate(objects):
        o['id'] = i

    return boundaries, objects


def detect_objects(points, tolerance, min_size, max_size,
                   cluster_2d=True, adaptive_k=0.0, max_tolerance=2.0):
    """Backward-compatible wrapper returning non-boundary objects only."""
    _, objects = detect_boundaries_and_objects(
        points,
        tolerance=tolerance,
        min_size=min_size,
        max_size=max_size,
        cluster_2d=cluster_2d,
        adaptive_k=adaptive_k,
        max_tolerance=max_tolerance,
    )
    return objects


# --------------------------------------------------------------------------
# ROS node
# --------------------------------------------------------------------------
class LidarDetection(Node):
    def __init__(self):
        super().__init__('lidar_detection')

        # ---- parameters (override with: --ros-args -p name:=value) ----
        self.declare_parameter('input_topic', '/ground_removed_point_cloud')
        self.declare_parameter('cluster_tolerance', 0.5)    # m, max gap inside a cluster
        self.declare_parameter('min_cluster_size', 5)       # points
        self.declare_parameter('max_cluster_size', 50000)   # points (for obstacles)
        self.declare_parameter('boundary_min_length', 4.0)  # m, min XY span to classify as boundary
        self.declare_parameter('boundary_min_points', 20)   # points, min count for boundary
        self.declare_parameter('cluster_2d', True)          # cluster on x,y only
        self.declare_parameter('adaptive_k', 0.0)           # >0: tolerance grows with range
        self.declare_parameter('max_tolerance', 2.0)        # m, cap for adaptive mode
        self.declare_parameter('marker_lifetime', 1.0)      # s

        topic = self.get_parameter('input_topic').value
        self.sub = self.create_subscription(
            PointCloud2, topic, self.callback, qos_profile_sensor_data)

        # Track boundary publishers (detected FIRST)
        self.boundaries_pub = self.create_publisher(
            Float32MultiArray, '/lidar_detection/boundaries', 10)
        self.boundary_marker_pub = self.create_publisher(
            MarkerArray, '/lidar_detection/boundary_markers', 10)

        # Obstacle / object publishers (track boundaries excluded)
        # Single topic containing [id, cx, cy, cz, radius] per obstacle
        self.objects_pub = self.create_publisher(
            Float32MultiArray, '/lidar_detection/objects', 10)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/lidar_detection/markers', 10)

        self.prev_boundary_ids = set()
        self.prev_object_ids = set()
        self.got_msg = False
        self.warn_timer = self.create_timer(5.0, self.check_input)
        self.get_logger().info(f'lidar_detection listening on {topic}')

    # -- helps debugging "nothing shows up": warns if the input is silent --
    def check_input(self):
        if self.got_msg:
            self.warn_timer.cancel()
            return
        topic = self.get_parameter('input_topic').value
        clouds = [n for n, t in self.get_topic_names_and_types()
                  if 'sensor_msgs/msg/PointCloud2' in t]
        self.get_logger().warn(
            f'No cloud received on "{topic}". PointCloud2 topics available: '
            f'{clouds}. Re-run with -p input_topic:=<one of them>.')

    def callback(self, msg):
        self.got_msg = True
        p = lambda name: self.get_parameter(name).value

        try:
            pts = cloud_to_xyz(msg)
        except ValueError as e:
            self.get_logger().error(f'Bad cloud: {e}', throttle_duration_sec=2.0)
            return

        boundaries, objects = detect_boundaries_and_objects(
            pts,
            tolerance=p('cluster_tolerance'),
            min_size=p('min_cluster_size'),
            max_size=p('max_cluster_size'),
            boundary_min_length=p('boundary_min_length'),
            boundary_min_points=p('boundary_min_points'),
            cluster_2d=p('cluster_2d'),
            adaptive_k=p('adaptive_k'),
            max_tolerance=p('max_tolerance'),
        )

        self.publish(msg.header, boundaries, objects)
        self.get_logger().info(
            f'{len(boundaries)} boundaries, {len(objects)} objects detected '
            f'from {len(pts)} points',
            throttle_duration_sec=1.0)

    # ------------------------------------------------------------------
    def publish(self, header, boundaries, objects):
        # 1) Track boundaries array (published FIRST):
        #    [id, side (+1=L, -1=R), cx, cy, cz, radius, sx, sy, sz, num_points]
        nb = len(boundaries)
        b_arr = Float32MultiArray()
        b_arr.layout.dim = [
            MultiArrayDimension(label='boundaries', size=nb,
                                stride=nb * FIELDS_PER_BOUNDARY),
            MultiArrayDimension(label='fields', size=FIELDS_PER_BOUNDARY,
                                stride=FIELDS_PER_BOUNDARY),
        ]
        for b in boundaries:
            b_arr.data.extend([
                float(b['id']),
                float(b['side']),
                *map(float, b['center']),
                float(b['radius']),
                *map(float, b['size']),
                float(b['num_points']),
            ])
        self.boundaries_pub.publish(b_arr)

        # 2) Non-boundary obstacles array (single topic with centroid + radius):
        #    [id, cx, cy, cz, radius]
        no = len(objects)
        arr = Float32MultiArray()
        arr.layout.dim = [
            MultiArrayDimension(label='objects', size=no,
                                stride=no * FIELDS_PER_OBJECT),
            MultiArrayDimension(label='fields: id, cx, cy, cz, radius',
                                size=FIELDS_PER_OBJECT,
                                stride=FIELDS_PER_OBJECT),
        ]
        for o in objects:
            arr.data.extend([
                float(o['id']),
                *map(float, o['centroid']),
                float(o['radius']),
            ])
        self.objects_pub.publish(arr)

        # 3) RViz markers (dedicated boundary topic + combined topic)
        boundary_markers = self.make_boundary_markers(header, boundaries)
        object_markers = self.make_object_markers(header, objects)

        self.boundary_marker_pub.publish(boundary_markers)

        combined = MarkerArray()
        combined.markers.extend(boundary_markers.markers)
        combined.markers.extend(object_markers.markers)
        self.marker_pub.publish(combined)

        self.prev_boundary_ids = {b['id'] for b in boundaries}
        self.prev_object_ids = {o['id'] for o in objects}

    def _base_marker(self, header, ns, i, mtype, life):
        m = Marker()
        m.header.frame_id = header.frame_id
        # stamp 0 = "use latest TF"; avoids RViz dropping markers because
        # of sim-time / TF timing mismatches
        m.header.stamp.sec = 0
        m.header.stamp.nanosec = 0
        m.ns, m.id, m.type, m.action = ns, i, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.lifetime = life
        return m

    def make_boundary_markers(self, header, boundaries):
        life = Duration(seconds=float(self.get_parameter('marker_lifetime').value)).to_msg()
        out = MarkerArray()
        current_ids = set()

        for b in boundaries:
            i = b['id']
            current_ids.add(i)
            poly = b['polyline']
            ax, ay, az = map(float, b['anchor'])
            sz = max(float(b['size'][2]), 0.1)

            if len(poly) >= 2:
                strip = self._base_marker(header, 'boundary_line', i, Marker.LINE_STRIP, life)
                strip.scale.x = 0.25
                strip.color.r = 1.0
                strip.color.g = 0.35
                strip.color.b = 0.0
                strip.color.a = 0.9
                for pt in poly:
                    p = Point()
                    p.x, p.y, p.z = map(float, pt)
                    strip.points.append(p)
                out.markers.append(strip)

            txt = self._base_marker(header, 'boundary_label', i, Marker.TEXT_VIEW_FACING, life)
            txt.pose.position.x = ax
            txt.pose.position.y = ay
            txt.pose.position.z = az + sz / 2.0 + 0.5
            txt.scale.z = 0.45
            txt.color.r = 1.0
            txt.color.g = 0.65
            txt.color.b = 0.0
            txt.color.a = 1.0
            txt.text = b['label']
            out.markers.append(txt)

        # remove boundary markers that disappeared since the last frame
        for stale_id in self.prev_boundary_ids - current_ids:
            for ns in ('boundary_line', 'boundary_label'):
                d = Marker()
                d.header.frame_id = header.frame_id
                d.ns, d.id, d.action = ns, stale_id, Marker.DELETE
                out.markers.append(d)

        return out

    def make_object_markers(self, header, objects):
        life = Duration(seconds=float(self.get_parameter('marker_lifetime').value)).to_msg()
        out = MarkerArray()
        current_ids = set()

        for o in objects:
            i = o['id']
            current_ids.add(i)
            bx, by, bz = map(float, o['center'])
            cx, cy, cz = map(float, o['centroid'])
            sx, sy, sz = (max(float(v), 0.1) for v in o['size'])
            r = float(o['radius'])

            box = self._base_marker(header, 'bbox', i, Marker.CUBE, life)
            box.pose.position.x, box.pose.position.y, box.pose.position.z = bx, by, bz
            box.scale.x, box.scale.y, box.scale.z = sx, sy, sz
            box.color.g, box.color.a = 1.0, 0.4
            out.markers.append(box)

            cyl = self._base_marker(header, 'radius', i, Marker.CYLINDER, life)
            cyl.pose.position.x, cyl.pose.position.y, cyl.pose.position.z = cx, cy, cz
            cyl.scale.x = cyl.scale.y = 2.0 * r
            cyl.scale.z = sz
            cyl.color.b, cyl.color.a = 1.0, 0.2
            out.markers.append(cyl)

            txt = self._base_marker(header, 'label', i, Marker.TEXT_VIEW_FACING, life)
            txt.pose.position.x, txt.pose.position.y = cx, cy
            txt.pose.position.z = cz + sz / 2.0 + 0.4
            txt.scale.z = 0.4
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            txt.text = f'OBJ #{i} r={r:.2f}'
            out.markers.append(txt)

        # remove markers of objects that disappeared since the last frame
        for stale_id in self.prev_object_ids - current_ids:
            for ns in ('bbox', 'radius', 'label'):
                d = Marker()
                d.header.frame_id = header.frame_id
                d.ns, d.id, d.action = ns, stale_id, Marker.DELETE
                out.markers.append(d)

        return out


def main(args=None):
    rclpy.init(args=args)
    node = LidarDetection()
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
