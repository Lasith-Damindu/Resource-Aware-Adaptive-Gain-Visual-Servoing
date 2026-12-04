# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Move the AprilTag cube in Gazebo.

scenario 1: circle (radius ``radius``, ``angular_speed``)
scenario 2: perturbed circle, r = 0.098 + 0.002 sin(5 theta)
scenario 3: synthetic ship-like relative motion (heave / sway / surge + roll / pitch / yaw
            sinusoids, the same model as the simulator's 'ship' scenario, scaled by ``ship_scale``)
"""
from __future__ import annotations

import math
import subprocess

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

SHIP_LIN = [(0.03, 0.11, 0.3), (0.02, 0.12, 1.1), (0.045, 0.22, 2.0)]     # (amp m, Hz, phase)
SHIP_ANG = [(math.radians(3), 0.10, 0.4), (math.radians(2), 0.14, 1.7),
            (math.radians(1), 0.09, 2.5)]


def target_pose(scenario, t, p):
    """Return (x, y, z, roll, pitch, yaw) of the target at time t."""
    th = p['angular_speed'] * t
    if scenario == 1:
        r = p['radius']
    elif scenario == 2:
        r = min(max(0.098 + 0.002 * math.sin(5 * th), 0.096), 0.10)
    elif scenario == 3:
        k = p['ship_scale']
        d = [k * a * math.sin(2 * math.pi * f * t + ph) for a, f, ph in SHIP_LIN]
        ang = [k * a * math.sin(2 * math.pi * f * t + ph) for a, f, ph in SHIP_ANG]
        return (p['center_x'] + d[0], p['center_y'] + d[1], p['z'] + d[2], *ang)
    else:
        raise ValueError(f'unknown scenario {scenario}')
    return p['center_x'] + r * math.cos(th), p['center_y'] + r * math.sin(th), p['z'], 0, 0, 0


def quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


class TargetMover(Node):
    def __init__(self):
        super().__init__('target_mover')
        d = {'scenario': 1, 'model_name': 'red_cube', 'world': 'default', 'radius': 0.10,
             'center_x': -0.55, 'center_y': 0.0, 'z': 1.04, 'angular_speed': 0.2,
             'ship_scale': 1.0, 'period': 0.1}
        for k, v in d.items():
            self.declare_parameter(k, v)
        self.p = {k: self.get_parameter(k).value for k in d}
        target_pose(self.p['scenario'], 0.0, self.p)          # validate early
        self.service = f"/world/{self.p['world']}/set_pose"
        self.t = 0.0
        self.proc = None
        self.create_timer(self.p['period'], self._tick)
        self.get_logger().info(f"TargetMover scenario {self.p['scenario']}")

    def _tick(self):
        x, y, z, r, pi, ya = target_pose(self.p['scenario'], self.t, self.p)
        self.t += self.p['period']
        if self.proc is not None and self.proc.poll() is None:
            return                                         # previous call still running
        qx, qy, qz, qw = quat(r, pi, ya)
        req = (f'name: "{self.p['model_name']}", position: {{x: {x:.4f}, y: {y:.4f}, '
               f'z: {z:.4f}}}, orientation: {{x: {qx:.5f}, y: {qy:.5f}, z: {qz:.5f}, '
               f'w: {qw:.5f}}}')
        self.proc = subprocess.Popen(
            ['gz', 'service', '-s', self.service, '--reqtype', 'gz.msgs.Pose', '--reptype',
             'gz.msgs.Boolean', '--timeout', '500', '--req', req],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TargetMover()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
