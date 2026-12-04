# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
ROS 2 node: event-triggered, learned-gain IBVS with MoveIt Servo.

On every RGB frame the controller decides whether the frame must be processed.
Skipped frames cost almost nothing: no image conversion, no tag detection, no
depth lookup -- the held twist is re-published. Processed frames run ROI tag
detection (OpenCV), depth fusion and the 10-parameter control law.
"""
from __future__ import annotations

import os
import time

from ament_index_python.packages import get_package_share_directory
from controller_manager_msgs.srv import ListControllers
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from moveit_msgs.srv import ServoCommandType
import numpy as np
from ra_avs.baselines.controllers import FixedGain
from ra_avs.core.controller import ControllerConfig, RAAVSController, RAAVSParams
from ra_avs.core.detector import TagDetector
from ra_avs.core.geometry import Camera
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

PARAMS = {
    'controller': 'ra_avs',             # ra_avs | fixed  (A/B test)
    'policy': 'balanced',               # balanced | accuracy | path to an .npz
    'fixed_gain': 5.0,
    'tag_id': 0,
    'tag_side_m': 0.04,
    'desired_side_px': 40.0,
    'fps': 30.0,
    'actuator_tau': 0.05,
    'delay_frames': 1,
    'max_skip': 3,
    'use_roi': True,
    'depth_scale': 0.0,                 # 0 = auto (uint16 -> mm)
    'topics.camera_info': '/wrist_mounted_camera/camera_info',
    'topics.image': '/wrist_mounted_camera/image',
    'topics.depth': '/wrist_mounted_camera/depth_image',
    'topics.servo_cmd': '/servo_node/delta_twist_cmds',
    'command_frame': 'wrist_mounted_camera_color_frame',
    'required_controllers': ['joint_state_broadcaster', 'servo_controller'],
    'stats_period_s': 10.0,
}


def optical_to_link(v):
    """Optical-frame twist (x right, y down, z fwd) -> camera link frame (x fwd, y left, z up)."""
    vx, vy, vz, wx, wy, wz = (float(c) for c in v)
    return vz, -vx, -vy, wz, -wx, -wy


class ServoNode(Node):
    def __init__(self):
        super().__init__('ra_avs_servo')
        for k, d in PARAMS.items():
            self.declare_parameter(k, d)
        self.bridge = CvBridge()
        self.ctrl = None
        self.depth_msg = None
        self.ready = False
        self.detector = TagDetector(self._p('tag_id'), use_roi=self._p('use_roi'))
        self.depth_scale = self._p('depth_scale')
        self.stats = {'frames': 0, 'processed': 0, 'lost': 0, 'busy_s': 0.0}
        self._t_stats = time.monotonic()
        self._switch_servo()
        self.ctl_client = self.create_client(ListControllers,
                                             '/controller_manager/list_controllers')
        self.ctl_timer = self.create_timer(2.0, self._check_controllers)
        self.create_subscription(CameraInfo, self._p('topics.camera_info'), self._on_info, 1)
        self.create_subscription(Image, self._p('topics.depth'), self._on_depth,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, self._p('topics.image'), self._on_image,
                                 qos_profile_sensor_data)
        self.pub = self.create_publisher(TwistStamped, self._p('topics.servo_cmd'), 10)

    def _p(self, name):
        return self.get_parameter(name).value

    # ------------------------------------------------------------------ setup
    def _load_params(self):
        pol = self._p('policy')
        path = pol if pol.endswith('.npz') else os.path.join(
            get_package_share_directory('ra_avs'), 'models', f'ra_avs_{pol}.npz')
        return RAAVSParams.from_raw(np.load(path)['raw'])

    def _on_info(self, msg):
        if self.ctrl is not None:
            return
        cam = Camera(msg.k[0], msg.k[4], msg.k[2], msg.k[5], msg.width, msg.height)
        cfg = ControllerConfig(cam=cam, tag_side=self._p('tag_side_m'),
                               side_px=self._p('desired_side_px'), fps=self._p('fps'),
                               actuator_tau=self._p('actuator_tau'),
                               delay_frames=self._p('delay_frames'), max_skip=self._p('max_skip'))
        if self._p('controller') == 'fixed':
            self.ctrl = FixedGain(self._p('fixed_gain'), cam=cam, tag_side=cfg.tag_side,
                                  side_px=cfg.side_px)
        else:
            self.ctrl = RAAVSController(self._load_params(), cfg)
        self.ctrl.reset(1)
        kind, pol = self._p('controller'), self._p('policy')
        self.get_logger().info(f'controller={kind} policy={pol}')

    def _switch_servo(self):
        cli = self.create_client(ServoCommandType, '/servo_node/switch_command_type')
        while not cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /servo_node/switch_command_type ...')
        req = ServoCommandType.Request()
        req.command_type = ServoCommandType.Request.TWIST
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)

    def _check_controllers(self):
        if not self.ctl_client.service_is_ready():
            return
        need = self._p('required_controllers')

        def done(f):
            try:
                st = {c.name: c.state for c in f.result().controller}
            except Exception:
                return
            if all(st.get(n) == 'active' for n in need):
                self.ready = True
                self.ctl_timer.cancel()
                self.get_logger().info('Controllers active, servoing enabled')
        self.ctl_client.call_async(ListControllers.Request()).add_done_callback(done)

    # ------------------------------------------------------------------ loop
    def _on_depth(self, msg):
        self.depth_msg = msg

    def _depth_at(self, pts):
        if self.depth_msg is None:
            return np.full(len(pts), np.nan)
        d = self.bridge.imgmsg_to_cv2(self.depth_msg, desired_encoding='passthrough')
        if self.depth_scale <= 0:
            self.depth_scale = 0.001 if d.dtype == np.uint16 else 1.0
        u = np.clip(pts[:, 0].astype(int), 0, d.shape[1] - 1)
        v = np.clip(pts[:, 1].astype(int), 0, d.shape[0] - 1)
        return d[v, u].astype(np.float64) * self.depth_scale

    def _on_image(self, msg):
        if not self.ready or self.ctrl is None:
            return
        t0 = time.process_time()
        self.stats['frames'] += 1
        must_process = getattr(self.ctrl, 'skip_left', np.zeros(1))[0] == 0
        obs = None
        if must_process:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            corners, centre = self.detector.detect(img)
            if corners is None:
                self.stats['lost'] += 1
                self.ctrl.reset(1)                       # forget motion estimate, stop
                self._publish(np.zeros(6))
                self.stats['busy_s'] += time.process_time() - t0
                return
            pts = np.vstack([corners, centre])
            obs = {'px': pts[None], 'depth': self._depth_at(pts)[None]}
            self.stats['processed'] += 1
        v, _ = self.ctrl.act(obs)
        self._publish(v[0])
        self.stats['busy_s'] += time.process_time() - t0
        self._log_stats()

    def _publish(self, v):
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = self._p('command_frame')
        t = cmd.twist
        t.linear.x, t.linear.y, t.linear.z, t.angular.x, t.angular.y, t.angular.z = \
            optical_to_link(v)
        self.pub.publish(cmd)

    def _log_stats(self):
        now = time.monotonic()
        if now - self._t_stats < self._p('stats_period_s'):
            return
        s, n = self.stats, max(self.stats['frames'], 1)
        self.get_logger().info(
            f"frames={s['frames']} processed={100 * s['processed'] / n:.1f}% "
            f"lost={s['lost']} cpu/frame={1e3 * s['busy_s'] / n:.2f} ms "
            f"gain={float(getattr(self.ctrl, 'last_gain', [np.nan])[0]):.2f}")
        self.stats = {'frames': 0, 'processed': 0, 'lost': 0, 'busy_s': 0.0}
        self._t_stats = now


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ServoNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
