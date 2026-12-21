#!/usr/bin/env python3
"""Hardware Velodyne LiDAR UDP driver node (ROS 2 Humble).

Receives raw 1206-byte Velodyne data packets over UDP (default port 2368),
decodes spherical laser measurements into 3D Cartesian points in the ROS
REP-103 vehicle frame (+X forward, +Y left, +Z up), accumulates a full 360°
revolution, and publishes sensor_msgs/PointCloud2 for downstream perception
nodes (lidar_processing_node -> ground_removal_node -> lidar_detection).

Supported models
    - VLP-16  (Puck / Puck Lite, factory ID 0x22, 16 rings, 2 mm resolution)
    - VLP-32C (Ultra Puck,        factory ID 0x28, 32 rings, 4 mm resolution)
    - HDL-32E (                   factory ID 0x21, 32 rings, 2 mm resolution)
    - auto    (detects model automatically from packet factory byte 1205)

Publishes
    output_topic (default /lidar/points)   sensor_msgs/PointCloud2
        Fields: x (FLOAT32), y (FLOAT32), z (FLOAT32),
                intensity (FLOAT32), ring (UINT16)
"""
import math
import socket
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as RosTime
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField

# ---------------------------------------------------------------------------
# Velodyne UDP packet constants
# ---------------------------------------------------------------------------
PACKET_SIZE = 1206
NUM_BLOCKS = 12
CHANNELS_PER_BLOCK = 32
BLOCK_HEADER_FLAG = 0xEEFF

RETURN_MODE_STRONGEST = 0x37
RETURN_MODE_LAST = 0x38
RETURN_MODE_DUAL = 0x39

FACTORY_ID_TO_MODEL = {
    0x21: 'HDL-32E',
    0x22: 'VLP-16',
    0x28: 'VLP-32C',
}

# Structured numpy dtype matching the 12 x 100-byte firing blocks
_CHANNEL_DTYPE = np.dtype([
    ('distance', '<u2'),
    ('intensity', 'u1'),
])
_BLOCK_DTYPE = np.dtype([
    ('flag', '<u2'),
    ('azimuth', '<u2'),
    ('channels', _CHANNEL_DTYPE, (CHANNELS_PER_BLOCK,)),
])

# Structured numpy dtype matching output PointCloud2 layout (18 bytes/point)
CLOUD_DTYPE = np.dtype([
    ('x', '<f4'),
    ('y', '<f4'),
    ('z', '<f4'),
    ('intensity', '<f4'),
    ('ring', '<u2'),
])

CLOUD_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name='ring', offset=16, datatype=PointField.UINT16, count=1),
]


# ---------------------------------------------------------------------------
# Per-model laser geometry & calibration tables (official Velodyne manuals)
# ---------------------------------------------------------------------------
def _make_profile(elevations_deg, azimuth_offsets_deg, distance_resolution,
                  firings_per_block):
    elev_deg = np.asarray(elevations_deg, dtype=np.float64)
    elev_rad = np.deg2rad(elev_deg)
    az_off_deg = np.asarray(azimuth_offsets_deg, dtype=np.float64)
    # Ring index sorted bottom-to-top: 0 = lowest elevation, N-1 = highest
    rings = np.argsort(np.argsort(elev_deg)).astype(np.uint16)
    return {
        'num_lasers': len(elev_deg),
        'firings_per_block': firings_per_block,
        'distance_resolution': float(distance_resolution),
        'elevations_deg': elev_deg,
        'cos_elev': np.cos(elev_rad),
        'sin_elev': np.sin(elev_rad),
        'azimuth_offsets_deg': az_off_deg,
        'rings': rings,
    }


VELODYNE_PROFILES = {
    'VLP-16': _make_profile(
        elevations_deg=[
            -15.0, 1.0, -13.0, 3.0, -11.0, 5.0, -9.0, 7.0,
            -7.0, 9.0, -5.0, 11.0, -3.0, 13.0, -1.0, 15.0,
        ],
        azimuth_offsets_deg=[0.0] * 16,
        distance_resolution=0.002,
        firings_per_block=2,
    ),
    'HDL-32E': _make_profile(
        elevations_deg=[
            -30.67, -9.33, -29.33, -8.00, -28.00, -6.66, -26.66, -5.33,
            -25.33, -4.00, -24.00, -2.67, -22.67, -1.33, -21.33, 0.00,
            -20.00, 1.33, -18.67, 2.67, -17.33, 4.00, -16.00, 5.33,
            -14.67, 6.67, -13.33, 8.00, -12.00, 9.33, -10.67, 10.67,
        ],
        azimuth_offsets_deg=[0.0] * 32,
        distance_resolution=0.002,
        firings_per_block=1,
    ),
    'VLP-32C': _make_profile(
        elevations_deg=[
            -25.0, -1.0, -1.667, -15.639, -11.31, 0.0, -0.667, -8.843,
            -7.254, 0.333, -0.333, -6.148, -5.333, 1.333, 0.667, -4.0,
            -4.667, 1.667, 1.0, -3.667, -3.333, 3.333, 2.333, -2.667,
            -3.0, 7.0, 4.667, -2.333, -2.0, 15.0, 10.333, -1.333,
        ],
        azimuth_offsets_deg=[
            1.4, -4.2, 1.4, -1.4, 1.4, -1.4, 4.2, -1.4,
            1.4, -4.2, 1.4, -1.4, 4.2, -1.4, 4.2, -1.4,
            1.4, -4.2, 1.4, -4.2, 4.2, -1.4, 1.4, -1.4,
            1.4, -1.4, 1.4, -4.2, 4.2, -1.4, 1.4, -1.4,
        ],
        distance_resolution=0.004,
        firings_per_block=1,
    ),
}


# ---------------------------------------------------------------------------
# Pure decoding & scan accumulation helpers (easy to unit-test without ROS)
# ---------------------------------------------------------------------------
def inspect_packet_metadata(packet: bytes):
    """Return (timestamp_us, return_mode, product_id, detected_model)."""
    if len(packet) != PACKET_SIZE:
        raise ValueError(
            f'Expected {PACKET_SIZE}-byte Velodyne packet, got {len(packet)}'
        )
    timestamp_us = int.from_bytes(packet[1200:1204], 'little')
    return_mode = packet[1204]
    product_id = packet[1205]
    detected_model = FACTORY_ID_TO_MODEL.get(product_id)
    return timestamp_us, return_mode, product_id, detected_model


def _compute_firing_azimuths(block_azimuths_deg, firings_per_block,
                             return_mode):
    """Compute per-firing azimuth array (deg).

    For 32-laser models (1 firing/block), returns the 12 block azimuths.
    For VLP-16 (2 firings/block), interpolates the second 16-laser firing
    halfway toward the next block's azimuth, handling dual-return pairs and
    360° wraparound.
    """
    if firings_per_block == 1:
        return block_azimuths_deg

    # VLP-16: 12 blocks x 2 firings = 24 firing sequences
    step = 2 if return_mode == RETURN_MODE_DUAL else 1
    deltas = np.zeros(NUM_BLOCKS, dtype=np.float64)
    if NUM_BLOCKS > step:
        raw_deltas = (
            block_azimuths_deg[step:] - block_azimuths_deg[:-step]
        ) % 360.0
        # Guard against corrupted spikes
        valid_deltas = raw_deltas[raw_deltas < 10.0]
        fallback = float(np.median(valid_deltas)) if valid_deltas.size else 0.2
        raw_deltas = np.where(raw_deltas < 10.0, raw_deltas, fallback)
        deltas[:-step] = raw_deltas
        deltas[-step:] = raw_deltas[-1] if raw_deltas.size else fallback

    firing_az = np.empty(NUM_BLOCKS * 2, dtype=np.float64)
    firing_az[0::2] = block_azimuths_deg
    firing_az[1::2] = (block_azimuths_deg + 0.5 * deltas) % 360.0
    return firing_az


def parse_velodyne_packet(
    packet: bytes,
    model: str,
    min_range: float = 0.15,
    max_range: float = 200.0,
    yaw_offset_deg: float = 0.0,
):
    """Decode one 1206-byte Velodyne UDP packet into per-firing structured points.

    Returns
    -------
    points : np.ndarray of CLOUD_DTYPE, shape (num_firings, num_lasers)
    valid_mask : np.ndarray of bool, shape (num_firings, num_lasers)
    firing_azimuths_deg : np.ndarray of float64, shape (num_firings,)
    timestamp_us : int
        Microseconds since top of the hour reported by the sensor.
    """
    if model not in VELODYNE_PROFILES:
        raise ValueError(
            f'Unsupported Velodyne model "{model}". '
            f'Choose from {list(VELODYNE_PROFILES.keys())}.'
        )
    timestamp_us, return_mode, _, _ = inspect_packet_metadata(packet)

    blocks = np.frombuffer(packet, dtype=_BLOCK_DTYPE, count=NUM_BLOCKS)
    if not np.all(blocks['flag'] == BLOCK_HEADER_FLAG):
        raise ValueError('Invalid Velodyne block header flag (expected 0xEEFF)')

    profile = VELODYNE_PROFILES[model]
    n_lasers = profile['num_lasers']
    fpb = profile['firings_per_block']
    n_firings = NUM_BLOCKS * fpb

    block_azimuths_deg = blocks['azimuth'].astype(np.float64) * 0.01
    firing_azimuths_deg = _compute_firing_azimuths(
        block_azimuths_deg, fpb, return_mode
    )

    # Reshape raw distance & intensity into (num_firings, num_lasers)
    raw_dist = blocks['channels']['distance'].reshape(n_firings, n_lasers)
    raw_intensity = blocks['channels']['intensity'].reshape(n_firings, n_lasers)

    distances = raw_dist.astype(np.float64) * profile['distance_resolution']
    valid_mask = (
        (raw_dist > 0) &
        (distances >= min_range) &
        (distances <= max_range)
    )

    # Effective azimuth per laser: block azimuth + per-laser calibration offset
    # + optional mounting yaw offset (clockwise positive in Velodyne convention)
    az_deg = (
        firing_azimuths_deg[:, np.newaxis]
        + profile['azimuth_offsets_deg'][np.newaxis, :]
        - yaw_offset_deg
    )
    az_rad = np.deg2rad(az_deg)

    # Spherical -> ROS REP-103 Cartesian (+X forward, +Y left, +Z up)
    # Azimuth 0° = +X (forward), 90° CW = -Y (right), 270° CW = +Y (left)
    xy_dist = distances * profile['cos_elev'][np.newaxis, :]
    x = xy_dist * np.cos(az_rad)
    y = -xy_dist * np.sin(az_rad)
    z = distances * profile['sin_elev'][np.newaxis, :]

    points = np.empty((n_firings, n_lasers), dtype=CLOUD_DTYPE)
    points['x'] = x.astype(np.float32)
    points['y'] = y.astype(np.float32)
    points['z'] = z.astype(np.float32)
    points['intensity'] = raw_intensity.astype(np.float32)
    points['ring'] = np.broadcast_to(
        profile['rings'][np.newaxis, :], (n_firings, n_lasers)
    )

    return points, valid_mask, firing_azimuths_deg, timestamp_us


class ScanAccumulator:
    """Accumulates decoded Velodyne packets into full 360° scans.

    A scan finishes whenever the laser azimuth crosses `cut_angle_deg`
    (detected as a wraparound > 180° in shifted azimuth). Points before the
    split complete the current scan; points after the split start the next.
    """

    def __init__(self, cut_angle_deg: float = 0.0,
                 max_packets_per_scan: int = 2000):
        self.cut_angle_deg = float(cut_angle_deg) % 360.0
        self.max_packets_per_scan = int(max_packets_per_scan)
        self._chunks = []
        self._packet_count = 0
        self._prev_rel_az = None

    def add_packet(self, points, valid_mask, firing_azimuths_deg):
        """Add one decoded packet and return a list of completed 360° scans."""
        completed_scans = []
        rel_az = (firing_azimuths_deg - self.cut_angle_deg) % 360.0

        # Find firing indices where azimuth wraps past the cut angle
        split_indices = []
        prev = self._prev_rel_az
        for idx, curr in enumerate(rel_az):
            if prev is not None and (prev - curr) > 180.0:
                split_indices.append(idx)
            prev = float(curr)
        self._prev_rel_az = prev

        start = 0
        for split in split_indices:
            if split > start:
                valid_pts = points[start:split][valid_mask[start:split]]
                if valid_pts.size:
                    self._chunks.append(valid_pts)
            scan = self._flush()
            if scan is not None:
                completed_scans.append(scan)
            start = split

        if start < len(firing_azimuths_deg):
            valid_pts = points[start:][valid_mask[start:]]
            if valid_pts.size:
                self._chunks.append(valid_pts)

        self._packet_count += 1
        if self._packet_count >= self.max_packets_per_scan:
            scan = self._flush()
            if scan is not None:
                completed_scans.append(scan)

        return completed_scans

    def _flush(self):
        self._packet_count = 0
        if not self._chunks:
            return None
        scan = np.concatenate(self._chunks)
        self._chunks.clear()
        return scan


def build_pointcloud2(points: np.ndarray, frame_id: str, stamp: RosTime):
    """Pack a 1-D CLOUD_DTYPE numpy array into a sensor_msgs/PointCloud2."""
    contiguous = np.ascontiguousarray(points, dtype=CLOUD_DTYPE)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(contiguous.shape[0])
    msg.fields = CLOUD_FIELDS
    msg.is_bigendian = False
    msg.point_step = CLOUD_DTYPE.itemsize
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = contiguous.tobytes()
    return msg


def sensor_timestamp_to_ros_time(timestamp_us: int, wall_time_sec: float):
    """Convert Velodyne top-of-hour microsecond counter to a ROS Time stamp."""
    hour_start = math.floor(wall_time_sec / 3600.0) * 3600.0
    total_sec = hour_start + (timestamp_us * 1e-6)
    # Handle boundary wrap if sensor clock is just across the hour mark
    if total_sec - wall_time_sec > 1800.0:
        total_sec -= 3600.0
    elif wall_time_sec - total_sec > 1800.0:
        total_sec += 3600.0
    sec = int(math.floor(total_sec))
    nanosec = int(round((total_sec - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    stamp = RosTime()
    stamp.sec = sec
    stamp.nanosec = nanosec
    return stamp


# ---------------------------------------------------------------------------
# ROS 2 Node
# ---------------------------------------------------------------------------
class LidarDriverNode(Node):
    """ROS 2 hardware driver node for Velodyne UDP LiDAR sensors."""

    def __init__(self):
        super().__init__('lidar_driver')

        # ---- Parameters (override via launch or --ros-args -p name:=val) ----
        self.declare_parameter('model', 'auto')
        self.declare_parameter('bind_ip', '0.0.0.0')
        self.declare_parameter('device_ip', '')
        self.declare_parameter('port', 2368)
        self.declare_parameter('output_topic', '/lidar/points')
        self.declare_parameter('frame_id', 'velodyne_link')
        self.declare_parameter('min_range', 0.15)
        self.declare_parameter('max_range', 200.0)
        self.declare_parameter('cut_angle_deg', 0.0)
        self.declare_parameter('yaw_offset_deg', 0.0)
        self.declare_parameter('use_sensor_time', False)
        self.declare_parameter('socket_buffer_size', 2 * 1024 * 1024)

        self.model = str(self.get_parameter('model').value).strip()
        self.bind_ip = str(self.get_parameter('bind_ip').value).strip()
        self.device_ip = str(self.get_parameter('device_ip').value).strip()
        self.port = int(self.get_parameter('port').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.frame_id = str(self.get_parameter('frame_id').value)
        self.min_range = float(self.get_parameter('min_range').value)
        self.max_range = float(self.get_parameter('max_range').value)
        self.cut_angle_deg = float(self.get_parameter('cut_angle_deg').value)
        self.yaw_offset_deg = float(self.get_parameter('yaw_offset_deg').value)
        self.use_sensor_time = bool(self.get_parameter('use_sensor_time').value)
        self.socket_buffer_size = int(
            self.get_parameter('socket_buffer_size').value
        )

        if self.model != 'auto' and self.model not in VELODYNE_PROFILES:
            raise ValueError(
                f'Unsupported model "{self.model}". '
                f'Expected "auto" or one of {list(VELODYNE_PROFILES.keys())}.'
            )

        self._active_model = None if self.model == 'auto' else self.model
        self._accumulator = ScanAccumulator(cut_angle_deg=self.cut_angle_deg)

        # Reliable QoS (depth 10) works with both Reliable subscribers
        # (lidar_processing_node) and Best-Effort subscribers (RViz, etc.)
        self.publisher = self.create_publisher(
            PointCloud2, self.output_topic, 10
        )

        # UDP socket setup
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_RCVBUF, self.socket_buffer_size
            )
        except OSError as exc:
            self.get_logger().warning(
                f'Could not resize UDP receive buffer: {exc}'
            )
        self._sock.settimeout(0.5)
        self._sock.bind((self.bind_ip, self.port))

        # Diagnostics counters
        self._stats_lock = threading.Lock()
        self._packets_received = 0
        self._bad_packets = 0
        self._scans_published = 0
        self._last_scan_points = 0
        self._last_diag_time = time.monotonic()
        self._last_diag_scans = 0
        self._last_diag_packets = 0

        # Background UDP reader thread
        self._stop_event = threading.Event()
        self._rx_thread = threading.Thread(
            target=self._udp_loop, name='velodyne_udp_rx', daemon=True
        )
        self._rx_thread.start()

        self._diag_timer = self.create_timer(5.0, self._log_diagnostics)

        filter_desc = self.device_ip if self.device_ip else 'any IP'
        self.get_logger().info(
            f'Velodyne LiDAR driver started | '
            f'listening UDP {self.bind_ip}:{self.port} (from {filter_desc}) | '
            f'model={self.model} -> {self.output_topic} '
            f'(frame_id="{self.frame_id}")'
        )

    def _resolve_model(self, packet: bytes):
        if self._active_model is not None:
            return self._active_model
        _, _, product_id, detected = inspect_packet_metadata(packet)
        if detected is not None:
            self._active_model = detected
            self.get_logger().info(
                f'Auto-detected Velodyne model: {detected} '
                f'(factory product ID 0x{product_id:02X})'
            )
        else:
            self._active_model = 'VLP-32C'
            self.get_logger().warning(
                f'Unknown Velodyne product ID 0x{product_id:02X}; '
                f'defaulting to VLP-32C. Override with -p model:=VLP-16|VLP-32C|HDL-32E.'
            )
        return self._active_model

    def _make_stamp(self, timestamp_us: int) -> RosTime:
        if self.use_sensor_time:
            return sensor_timestamp_to_ros_time(timestamp_us, time.time())
        return self.get_clock().now().to_msg()

    def _udp_loop(self):
        while not self._stop_event.is_set() and rclpy.ok():
            try:
                data, (src_ip, _) = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                if self._stop_event.is_set():
                    break
                continue

            if self.device_ip and src_ip != self.device_ip:
                continue

            if len(data) != PACKET_SIZE:
                with self._stats_lock:
                    self._bad_packets += 1
                continue

            try:
                model = self._resolve_model(data)
                points, valid_mask, firing_az, timestamp_us = (
                    parse_velodyne_packet(
                        data,
                        model=model,
                        min_range=self.min_range,
                        max_range=self.max_range,
                        yaw_offset_deg=self.yaw_offset_deg,
                    )
                )
            except ValueError:
                with self._stats_lock:
                    self._bad_packets += 1
                continue

            scans = self._accumulator.add_packet(points, valid_mask, firing_az)
            with self._stats_lock:
                self._packets_received += 1

            for scan_points in scans:
                if self._stop_event.is_set() or not rclpy.ok():
                    break
                msg = build_pointcloud2(
                    scan_points,
                    frame_id=self.frame_id,
                    stamp=self._make_stamp(timestamp_us),
                )
                self.publisher.publish(msg)
                with self._stats_lock:
                    self._scans_published += 1
                    self._last_scan_points = len(scan_points)

    def _log_diagnostics(self):
        now = time.monotonic()
        with self._stats_lock:
            pkts = self._packets_received
            bad = self._bad_packets
            scans = self._scans_published
            pts = self._last_scan_points

        dt = max(now - self._last_diag_time, 1e-3)
        delta_scans = scans - self._last_diag_scans
        delta_pkts = pkts - self._last_diag_packets
        self._last_diag_time = now
        self._last_diag_scans = scans
        self._last_diag_packets = pkts

        if delta_pkts == 0:
            self.get_logger().warning(
                f'No Velodyne UDP packets received on {self.bind_ip}:{self.port} '
                f'in the last {dt:.1f}s. Check Ethernet link, host static IP '
                f'(e.g. 192.168.1.x), firewall, and sensor power.'
            )
            return

        scan_hz = delta_scans / dt
        pkt_hz = delta_pkts / dt
        self.get_logger().info(
            f'Velodyne [{self._active_model}] | '
            f'{scan_hz:.1f} scans/s | {pkt_hz:.0f} pkt/s | '
            f'{pts} pts/scan | bad_pkts={bad}'
        )

    def destroy_node(self):
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._rx_thread.is_alive():
            self._rx_thread.join(timeout=1.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LidarDriverNode()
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
