#!/usr/bin/env python3
"""
Individual Trajectory Tracking Controller (Pure Pursuit + LiDAR Safety + PID Speed)
Author: Rahman Muhammad Masiur
Course: Autonomous Driving Final Project (Track 4)

Subscribes to /planned_path (published once with TRANSIENT_LOCAL QoS by path_player.py,
with standalone CSV fallback), advances forward-only through waypoint indices, tracks
the path with adaptive Pure Pursuit, detects final->first index wrap for lap counting,
and stops cleanly after reaching target_laps.

Supports two profiles:
  - stability : Conservative speed profile (0.45-0.80 m/s, look-ahead 0.55-0.88 m)
  - fast      : Higher speed profile for fastest lap time
"""

import csv
import math
import os
import sys
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float32


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Convert quaternion to planar yaw angle (radians)."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _strip_duplicate_end(pts: np.ndarray) -> np.ndarray:
    """Drop duplicated closing waypoint so index (N-1) -> 0 is a clean wrap."""
    if len(pts) > 2 and math.hypot(*(pts[0] - pts[-1])) < 1e-3:
        return pts[:-1]
    return pts


class RahmanLapController(Node):
    def __init__(self, mode: str = 'stability', target_laps: int = 1, vehicle: str = 'f1tenth_1'):
        super().__init__(f'rahman_lap_controller_{vehicle}')
        self.mode = mode
        self.target_laps = target_laps
        self.vehicle = vehicle
        self.other_vehicle = 'f1tenth_2' if vehicle == 'f1tenth_1' else 'f1tenth_1'
        self.other_x = None
        self.other_y = None
        self.done = False
        self.stopping_until = None

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.fallback_wp_file = os.path.join(base_dir, 'waypoints', 'smoothed_path.csv')

        self.waypoints = None
        self.wp_spacing = 0.115
        self.path_loaded = False
        self.direction_checked = False
        self.node_start_time = time.monotonic()

        if self.mode == 'fast':
            self.base_speed = 1.05
            self.min_speed = 0.55
            self.lookahead_min = 0.70
            self.lookahead_max = 1.15
            self.max_throttle = 0.040
            self.ff_gain = 0.010
            self.kp = 0.020
            self.ki = 0.006
            self.kd = 0.0
        else:  # stability (higher-speed 10-lap target: 1.30-2.35 m/s with wall-clearance guard)
            self.base_speed = 2.35      # speed ceiling [m/s]
            self.min_speed = 1.30       # speed floor   [m/s]
            self.lookahead_min = 0.80   # [m]
            self.lookahead_max = 1.45   # [m]
            self.max_throttle = 0.068
            self.ff_gain = 0.010
            self.kp = 0.022
            self.ki = 0.006
            self.kd = 0.0

        # Forward-only index progress tracking
        self.search_window = 28       # waypoints ahead searched each cycle (~3.2 m)
        self.wp_idx = None
        self.progress_since_lap = 0

        self.wheelbase = 0.324
        self.max_steer = 0.5236

        # PID state
        self.integral_err = 0.0
        self.prev_err = 0.0
        self.prev_time = time.monotonic()

        # Vehicle state (IPS + IMU + kinematic dead-reckoning prediction)
        self.x = None
        self.y = None
        self.x_pred = None
        self.y_pred = None
        self.prev_ips_x = None
        self.prev_ips_y = None
        self.prev_ips_time = None
        self.last_ips_time = None
        self.yaw = None
        self.yaw_pred = None
        self.last_steer_cmd = 0.0
        self.last_throttle_cmd = 0.0
        self.speed = 0.0
        self.speed_pred = 0.0
        self.front_min = 10.0
        self.left_min = 10.0
        self.right_min = 10.0

        # Stuck recovery
        self.reverse_until = 0.0
        self.reverse_steer = 0.0
        self.last_check_time = time.monotonic()
        self.last_check_pos = None

        # Lap timing state
        self.start_x = None
        self.start_y = None
        self.lap_count = 0
        self.lap_start_time = None
        self.lap_times = []

        # Publishers
        self.steer_pub = self.create_publisher(Float32, f'/autodrive/{self.vehicle}/steering_command', 10)
        self.throttle_pub = self.create_publisher(Float32, f'/autodrive/{self.vehicle}/throttle_command', 10)
        self.path_pub = None

        # Subscribe to latched /planned_path from path_player.py
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Path, '/planned_path', self._path_cb, latched_qos)

        # Vehicle sensor subscribers
        self.create_subscription(Point, f'/autodrive/{self.vehicle}/ips', self._ips_cb, 10)
        self.create_subscription(Imu, f'/autodrive/{self.vehicle}/imu', self._imu_cb, 10)
        self.create_subscription(LaserScan, f'/autodrive/{self.vehicle}/lidar', self._lidar_cb, 10)
        self.create_subscription(Point, f'/autodrive/{self.other_vehicle}/ips', self._other_ips_cb, 10)

        self.timer = self.create_timer(0.02, self._control_loop)
        self.get_logger().info(
            f'RahmanLapController started in [{self.mode}] mode '
            f'(target={self.target_laps} laps, speed={self.min_speed:.2f}-{self.base_speed:.2f} m/s, '
            f'lookahead={self.lookahead_min:.2f}-{self.lookahead_max:.2f} m)'
        )

    def _set_waypoints(self, pts: np.ndarray, source: str):
        pts = _strip_duplicate_end(np.asarray(pts, dtype=np.float64))
        self.waypoints = pts
        self.wp_spacing = float(np.mean(np.hypot(*np.diff(pts, axis=0).T)))
        self.path_loaded = True
        self.get_logger().info(f'Loaded {len(self.waypoints)} waypoints ({source}, spacing={self.wp_spacing:.3f} m)')

    def _path_cb(self, msg: Path):
        if self.path_loaded or not msg.poses:
            return
        pts = np.array([[ps.pose.position.x, ps.pose.position.y] for ps in msg.poses], dtype=np.float64)
        self._set_waypoints(pts, 'from /planned_path')

    def _load_fallback_csv(self):
        pts = []
        with open(self.fallback_wp_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                pts.append([float(row['x']), float(row['y'])])
        self._set_waypoints(np.array(pts, dtype=np.float64), f'fallback CSV {self.fallback_wp_file}')
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.path_pub = self.create_publisher(Path, '/planned_path', latched_qos)
        self._publish_path_once()

    def _publish_path_once(self):
        if self.path_pub is None or self.waypoints is None:
            return
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.waypoints:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def _ips_cb(self, msg: Point):
        now = time.monotonic()
        if self.x is not None and math.hypot(msg.x - self.x, msg.y - self.y) > 3.0:
            # Simulator Reset detected: re-initialize start line and direction check
            self.start_x = None
            self.start_y = None
            self.direction_checked = False
            self.wp_idx = None
            self.progress_since_lap = 0
            self.integral_err = 0.0
            self.prev_err = 0.0
            self.speed = 0.0
            self.speed_pred = 0.0
            self.last_throttle_cmd = 0.0
            self.prev_ips_x = None
            self.prev_ips_y = None
            self.prev_ips_time = None
            self.get_logger().info('Simulator reset detected -> re-initializing start pose')

        # Estimate signed linear speed (m/s) from consecutive IPS updates separated by >= 0.08s
        if self.prev_ips_x is None or self.prev_ips_time is None or (now - self.prev_ips_time) >= 2.5:
            self.prev_ips_x = msg.x
            self.prev_ips_y = msg.y
            self.prev_ips_time = now
        else:
            dt_ips = now - self.prev_ips_time
            if dt_ips >= 0.08:
                dx = msg.x - self.prev_ips_x
                dy = msg.y - self.prev_ips_y
                v_mag = math.hypot(dx, dy) / dt_ips
                dot = (dx * math.cos(self.yaw) + dy * math.sin(self.yaw)) if self.yaw is not None else 1.0
                v_signed = v_mag if dot >= 0.0 else -v_mag
                self.speed = 0.80 * v_signed + 0.20 * self.speed
                self.speed_pred = self.speed
                self.prev_ips_x = msg.x
                self.prev_ips_y = msg.y
                self.prev_ips_time = now

        self.x = msg.x
        self.y = msg.y
        self.x_pred = msg.x
        self.y_pred = msg.y
        self.last_ips_time = now

        if self.waypoints is not None and self.start_x is None:
            dists = np.hypot(self.waypoints[:, 0] - self.x, self.waypoints[:, 1] - self.y)
            if float(np.min(dists)) < 2.5:
                self.start_x = msg.x
                self.start_y = msg.y
                self.last_check_pos = (msg.x, msg.y)
                self.last_check_time = now
                self.lap_start_time = now

    def _other_ips_cb(self, msg: Point):
        self.other_x = msg.x
        self.other_y = msg.y

    def _imu_cb(self, msg: Imu):
        self.yaw = quat_to_yaw(
            msg.orientation.x, msg.orientation.y,
            msg.orientation.z, msg.orientation.w
        )
        self.yaw_pred = self.yaw

    def _lidar_cb(self, msg: LaserScan):
        r = np.array(msg.ranges, dtype=np.float32)
        r = np.where(np.isfinite(r) & (r > msg.range_min), r, msg.range_max)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        front = r[np.abs(a) < 0.35]
        left = r[(a >= 0.25) & (a <= 1.2)]
        right = r[(a <= -0.25) & (a >= -1.2)]
        if len(front):
            self.front_min = float(np.min(front))
        if len(left):
            self.left_min = float(np.min(left))
        if len(right):
            self.right_min = float(np.min(right))

    def _init_path_index(self, px: float, py: float, yaw: float):
        """One-time global search: orient the path and pick the starting index near waypoint 0."""
        n = len(self.waypoints)
        dists = np.hypot(self.waypoints[:, 0] - px, self.waypoints[:, 1] - py)
        ni = int(np.argmin(dists))
        fwd = self.waypoints[(ni + 5) % n] - self.waypoints[ni]
        if (math.cos(yaw) * fwd[0] + math.sin(yaw) * fwd[1]) < 0.0:
            # Reverse travel direction while keeping waypoint 0 as the start/finish point
            self.waypoints = np.vstack([self.waypoints[:1], self.waypoints[:0:-1]])
            self._publish_path_once()
            dists = np.hypot(self.waypoints[:, 0] - px, self.waypoints[:, 1] - py)
            ni = int(np.argmin(dists))
            self.get_logger().info('Reversed waypoint order to match vehicle forward heading')
        self.wp_idx = ni
        self.progress_since_lap = 0
        self.direction_checked = True
        self.get_logger().info(
            f'Path index initialised at {ni}/{n - 1} ({dists[ni]:.2f} m from waypoint)'
        )

    def _advance_index(self, px: float, py: float):
        """Forward-only search: the progress index can only move ahead within a small window."""
        n = len(self.waypoints)
        idxs = (self.wp_idx + np.arange(self.search_window + 1)) % n
        d = np.hypot(self.waypoints[idxs, 0] - px, self.waypoints[idxs, 1] - py)
        k = int(np.argmin(d))
        if k == 0:
            return
        new_idx = int(idxs[k])
        wrapped = new_idx < self.wp_idx   # final -> first index wrap
        self.wp_idx = new_idx
        self.progress_since_lap += k
        if wrapped:
            self._on_index_wrap()

    def _on_index_wrap(self):
        n = len(self.waypoints)
        now = time.monotonic()
        # A wrap right after starting slightly behind waypoint 0 is the start line, not a lap
        if self.progress_since_lap < n // 2:
            self.get_logger().info(
                f'Start line crossed (index wrap after {self.progress_since_lap} pts) '
                f'-> lap timing starts now'
            )
            self.progress_since_lap = 0
            self.lap_start_time = now
            return
        lap_time = now - self.lap_start_time
        self.lap_start_time = now
        self.progress_since_lap = 0
        self.lap_count += 1
        self.lap_times.append(lap_time)
        best = min(self.lap_times)
        self.get_logger().info(
            f'LAP {self.lap_count}/{self.target_laps} COMPLETED | '
            f'Time: {lap_time:.3f} s | Best: {best:.3f} s'
        )
        if self.lap_count >= self.target_laps:
            self.get_logger().info(
                f'=== TARGET REACHED ({self.target_laps} LAPS) | '
                f'FASTEST LAP: {best:.3f} s ==='
            )
            self.stopping_until = now + 1.0

    def _find_lookahead_point(self, px: float, py: float, lookahead: float):
        """Pure Pursuit goal: interpolate to exact lookahead distance ahead of wp_idx."""
        n = len(self.waypoints)
        max_steps = int(math.ceil(2.0 * self.lookahead_max / self.wp_spacing)) + 5
        prev_wp = self.waypoints[self.wp_idx]
        prev_d = math.hypot(prev_wp[0] - px, prev_wp[1] - py)
        for offset in range(1, max_steps):
            idx = (self.wp_idx + offset) % n
            curr_wp = self.waypoints[idx]
            curr_d = math.hypot(curr_wp[0] - px, curr_wp[1] - py)
            if curr_d >= lookahead:
                if curr_d > prev_d + 1e-6 and prev_d < lookahead:
                    t = float(np.clip((lookahead - prev_d) / (curr_d - prev_d), 0.0, 1.0))
                    return prev_wp + t * (curr_wp - prev_wp)
                return curr_wp
            prev_wp = curr_wp
            prev_d = curr_d
        fallback = int(math.ceil(lookahead / self.wp_spacing))
        return self.waypoints[(self.wp_idx + fallback) % n]

    def _preview_curvature(self) -> float:
        """Estimate max upcoming path curvature over ~1.8 m ahead of wp_idx."""
        n = len(self.waypoints)
        max_k = 0.0
        for off in (0, 3, 6, 9, 12):
            p0 = self.waypoints[(self.wp_idx + off) % n]
            p1 = self.waypoints[(self.wp_idx + off + 3) % n]
            p2 = self.waypoints[(self.wp_idx + off + 6) % n]
            v1 = p1 - p0
            v2 = p2 - p1
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2) * np.linalg.norm(p2 - p0)), 1e-6)
            k = abs(2.0 * cross / denom)
            if k > max_k:
                max_k = k
        return max_k

    def _publish_cmd(self, steer: float, throttle: float, min_throttle: float = -0.5, max_throttle: float = None):
        s_clipped = float(np.clip(steer, -1.0, 1.0))
        upper = self.max_throttle if max_throttle is None else max_throttle
        t_clipped = float(np.clip(throttle, min_throttle, upper))
        self.last_steer_cmd = s_clipped
        self.last_throttle_cmd = t_clipped
        s_msg = Float32()
        s_msg.data = s_clipped
        t_msg = Float32()
        t_msg.data = t_clipped
        self.steer_pub.publish(s_msg)
        self.throttle_pub.publish(t_msg)

    def _control_loop(self):
        if self.done:
            return
        now = time.monotonic()

        # Physical stop sequence after completing target laps
        if self.stopping_until is not None:
            if now < self.stopping_until:
                brake = -0.012 if self.speed > 0.30 else 0.0
                self._publish_cmd(0.0, brake, min_throttle=-0.015)
            else:
                self._publish_cmd(0.0, 0.0)
                self.done = True
            return

        if not self.path_loaded:
            if (now - self.node_start_time) >= 0.6:
                self._load_fallback_csv()
            else:
                return

        if self.x is None or self.yaw is None:
            return

        if self.start_x is None:
            dists = np.hypot(self.waypoints[:, 0] - self.x, self.waypoints[:, 1] - self.y)
            if float(np.min(dists)) < 2.5:
                self.start_x = self.x
                self.start_y = self.y
                self.last_check_pos = (self.x, self.y)
                self.last_check_time = now
                self.lap_start_time = now
            else:
                return

        if not self.direction_checked or self.wp_idx is None:
            self._init_path_index(self.x, self.y, self.yaw)

        # Stuck detection & safe auto-reverse
        if now < self.reverse_until:
            if self.front_min > 0.45:
                self.reverse_until = 0.0
                self.x_pred, self.y_pred = self.x, self.y
            else:
                self._publish_cmd(self.reverse_steer, -0.10, min_throttle=-0.15)
                self.last_check_time = now
                self.last_check_pos = (self.x, self.y)
                return
        if self.front_min < 0.24:
            self.reverse_steer = -0.6 if self.left_min > self.right_min else 0.6
            self.reverse_until = now + 0.55
            self.last_check_time = self.reverse_until
            self.last_check_pos = (self.x, self.y)
            self._publish_cmd(self.reverse_steer, -0.10, min_throttle=-0.15)
            return
        if self.last_check_pos is not None and (now - self.last_check_time) > 5.0:
            moved = math.hypot(self.x - self.last_check_pos[0], self.y - self.last_check_pos[1])
            self.last_check_time = now
            self.last_check_pos = (self.x, self.y)
            if moved < 0.15:
                self.reverse_steer = -0.6 if self.left_min > self.right_min else 0.6
                self.reverse_until = now + 0.55
                self.last_check_time = self.reverse_until
                self._publish_cmd(self.reverse_steer, -0.10, min_throttle=-0.15)
                return

        # Kinematic dead-reckoning & 50 Hz velocity prediction between IPS updates
        dt = max(now - self.prev_time, 1e-3)
        self.prev_time = now
        if self.yaw_pred is None:
            self.yaw_pred = self.yaw
        if self.last_ips_time is not None and (now - self.last_ips_time) < 0.5:
            if (now - self.last_ips_time) > 0.005:
                acc_pred = (
                    75.0 * self.last_throttle_cmd
                    - 1.4 * self.speed_pred
                    - (0.6 * abs(self.last_steer_cmd) if self.speed_pred > 0.05 else 0.0)
                )
                self.speed_pred = float(np.clip(self.speed_pred + acc_pred * dt, 0.0, self.base_speed))
            omega_kin = (self.speed_pred / self.wheelbase) * math.tan(self.last_steer_cmd * self.max_steer)
            new_yaw = self.yaw_pred + omega_kin * dt
            diff = math.atan2(math.sin(new_yaw - self.yaw), math.cos(new_yaw - self.yaw))
            if abs(diff) <= 0.35:
                self.yaw_pred = new_yaw
            self.x_pred += self.speed_pred * math.cos(self.yaw_pred) * dt
            self.y_pred += self.speed_pred * math.sin(self.yaw_pred) * dt
        px, py, pyaw = self.x_pred, self.y_pred, self.yaw_pred

        # Advance progress index (forward only) + lap detection via final->first index wrap
        self._advance_index(px, py)
        if self.stopping_until is not None or self.done:
            self._publish_cmd(0.0, 0.0)
            return

        # Adaptive Pure Pursuit using speed-mapped look-ahead clipped to [lookahead_min, lookahead_max]
        speed_span = max(self.base_speed - self.min_speed, 0.1)
        speed_frac = float(np.clip((abs(self.speed_pred) - self.min_speed) / speed_span, 0.0, 1.0))
        lookahead = self.lookahead_min + speed_frac * (self.lookahead_max - self.lookahead_min)
        target = self._find_lookahead_point(px, py, lookahead)

        dx = target[0] - px
        dy = target[1] - py
        local_x = math.cos(-pyaw) * dx - math.sin(-pyaw) * dy
        local_y = math.sin(-pyaw) * dx + math.cos(-pyaw) * dy

        if local_x <= 0.0:
            steer_norm = math.copysign(1.0, local_y)
            curvature = 2.0 * local_y / max(local_x * local_x + local_y * local_y, 1e-4)
        else:
            ld_sq = max(local_x * local_x + local_y * local_y, 1e-4)
            curvature = 2.0 * local_y / ld_sq
            steer_angle = math.atan(self.wheelbase * curvature)
            steer_norm = steer_angle / self.max_steer

        # LiDAR wall-clearance guard to keep margin from track borders
        if self.left_min < 0.42:
            steer_norm -= 0.85 * (0.42 - self.left_min) / 0.42
        if self.right_min < 0.42:
            steer_norm += 0.85 * (0.42 - self.right_min) / 0.42

        # Curvature-preview and front-clearance-aware target speed
        preview_curv = self._preview_curvature()
        eff_curv = max(abs(curvature), preview_curv)
        target_speed = float(np.clip(
            self.base_speed / (1.0 + 1.50 * eff_curv),
            self.min_speed, self.base_speed
        ))
        if self.front_min < 0.90:
            target_speed = min(target_speed, max(0.25, 0.9 * (self.front_min - 0.22)))

        # Inter-car collision avoidance (yield & steer around the other car if ahead)
        if self.other_x is not None and self.other_y is not None:
            odx = self.other_x - px
            ody = self.other_y - py
            o_fwd = math.cos(-pyaw) * odx - math.sin(-pyaw) * ody
            o_lat = math.sin(-pyaw) * odx + math.cos(-pyaw) * ody
            o_dist = math.hypot(odx, ody)
            if 0.0 < o_fwd < 1.35 and abs(o_lat) < 0.65:
                if o_dist < 0.65:
                    target_speed = 0.0
                else:
                    target_speed = min(target_speed, max(0.25, 0.85 * (o_dist - 0.55)))
                # Gentle lateral bias away from the other car if wall clearance permits
                if abs(o_lat) < 0.45:
                    steer_norm += -0.35 if o_lat >= 0.0 else 0.35

        # PI speed control (m/s -> normalized throttle) calibrated to K_a ~ 81 m/s^2
        err = target_speed - self.speed_pred
        self.integral_err = float(np.clip(self.integral_err + err * dt, -1.5, 1.5))
        deriv = (err - self.prev_err) / dt
        self.prev_err = err

        ff = self.ff_gain * target_speed
        throttle = ff + self.kp * err + self.ki * self.integral_err + self.kd * deriv
        min_throttle = -0.012 if (self.speed_pred > target_speed + 0.06 and self.speed > 0.40) else 0.0
        eff_max_throttle = self.max_throttle

        self._publish_cmd(steer_norm, throttle, min_throttle=min_throttle, max_throttle=eff_max_throttle)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'stability'
    laps = int(sys.argv[2]) if len(sys.argv) > 2 else (1 if mode == 'stability' else 3)
    vehicle = sys.argv[3] if len(sys.argv) > 3 else 'f1tenth_1'
    rclpy.init()
    node = RahmanLapController(mode=mode, target_laps=laps, vehicle=vehicle)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        if rclpy.ok():
            node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
