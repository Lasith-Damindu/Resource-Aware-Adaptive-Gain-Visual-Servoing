# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Vectorised eye-in-hand IBVS simulator (pure NumPy, CPU only).

A batch of ``E`` independent episodes is simulated in lock-step; every episode can
be replicated ``copies`` times with identical randomness (common random numbers),
which is what evolution-strategy training needs to compare policies fairly.

Model (per step, ``dt = 1/fps``):
  * camera pose integrated from the *applied* twist (optical frame);
  * applied twist = first-order lag of the commanded twist after the
    direction-preserving speed limit used by MoveIt Servo;
  * an AprilTag (4 corners + centre) moves according to the scenario;
  * measurements are pixel coordinates with Gaussian noise and per-point depth
    with a range-dependent noise / outlier / dropout model, delayed by
    ``delay`` frames;
  * an episode fails when any point leaves the image or gets closer than 0.15 m.

The model is a kinematic abstraction; it is not a substitute for Gazebo or hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ra_avs.core.geometry import Camera, desired_features, expm_so3, project, tag_corners


@dataclass
class Scenario:
    """One scenario family; parameters are sampled per episode from the given ranges."""

    name: str
    motion: str = 'static'                  # static | circle | perturbed | ship
    omega: tuple = (0.2, 0.2)               # circle angular speed [rad/s]
    radius: tuple = (0.10, 0.10)            # circle radius [m]
    ship_scale: float = 1.0                 # amplitude multiplier for ship motion
    px_noise: float = 0.5                   # pixel noise std [px]
    depth_alpha: float = 0.005              # depth std = alpha * Z + beta
    depth_beta: float = 0.002
    depth_outlier_p: float = 0.0
    depth_nan_p: float = 0.0
    delay: int = 1                          # measurement latency [frames]


SCENARIOS = {
    'static': Scenario('static', 'static'),
    'circle': Scenario('circle', 'circle'),
    'perturbed': Scenario('perturbed', 'perturbed'),
    'ship': Scenario('ship', 'ship'),
    'circle_noisy': Scenario('circle_noisy', 'circle', depth_alpha=0.01, depth_beta=0.002,
                             depth_outlier_p=0.05, depth_nan_p=0.02, px_noise=1.0),
    # ---- out-of-distribution, test only ---------------------------------------------
    'fast_circle': Scenario('fast_circle', 'circle', omega=(0.5, 0.7)),
    'ship_heavy': Scenario('ship_heavy', 'ship', ship_scale=2.0),
    'depth_dropout': Scenario('depth_dropout', 'circle', depth_nan_p=0.30,
                              depth_outlier_p=0.10, depth_alpha=0.01),
    'latency2': Scenario('latency2', 'circle', delay=2),
}
TRAIN_SCENARIOS = ['static', 'circle', 'perturbed', 'ship', 'circle_noisy']
OOD_SCENARIOS = ['fast_circle', 'ship_heavy', 'depth_dropout', 'latency2']


@dataclass
class SimConfig:
    fps: float = 30.0
    steps: int = 300                        # 10 s episodes
    tag_side: float = 0.04                  # [m] black border of tag36_11_00000 in world.sdf
    side_px: float = 40.0                   # desired square side [px]
    max_lin: float = 0.25                   # servo speed limits
    max_ang: float = 0.6
    actuator_tau: float = 0.05              # first-order lag [s]
    min_depth: float = 0.15
    cam: Camera = field(default_factory=Camera)

    @property
    def z_star(self) -> float:
        return self.cam.fx * self.tag_side / self.side_px


def saturate(v: np.ndarray, max_lin: float, max_ang: float) -> np.ndarray:
    """Direction-preserving uniform scaling of (B, 6) twists to the speed limits."""
    nl = np.linalg.norm(v[:, :3], axis=1)
    na = np.linalg.norm(v[:, 3:], axis=1)
    s = np.minimum(1.0, np.minimum(max_lin / np.maximum(nl, 1e-12),
                                   max_ang / np.maximum(na, 1e-12)))
    return v * s[:, None]


class VecIBVSEnv:
    def __init__(self, scenario_names, episodes_per_scenario: int, seed: int,
                 copies: int = 1, cfg: SimConfig | None = None, paired: bool = False):
        self.cfg = cfg = cfg or SimConfig()
        self.cam = cfg.cam
        self.dt = 1.0 / cfg.fps
        names = [n for n in scenario_names for _ in range(episodes_per_scenario)]
        self.scen = [SCENARIOS[n] for n in names]
        self.scenario_of_episode = np.array(names)
        self.E = len(names)
        self.copies = copies
        self.B = self.E * copies
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.p_tag = tag_corners(cfg.tag_side)
        self.px_des = desired_features(self.cam, cfg.side_px)
        self._sample_episodes()
        # paired=True: each episode draws its measurement noise from its own stream, so the
        # same episode gives identical noise whether it runs in a batch or alone (subset()).
        self.ep_ids = np.arange(self.E)
        self.ep_rngs = ([np.random.default_rng([seed, i]) for i in range(self.E)]
                        if paired else None)

    _PER_EP = ['is_circle', 'is_perturbed', 'is_ship', 'omega', 'radius', 'phi0', 'ship_A',
               'ship_f', 'ship_p', 'ship_RA', 'ship_Rf', 'ship_Rp', 'px_noise', 'd_alpha',
               'd_beta', 'd_out', 'd_nan', 'delay', 't0', 'rv0', 'scenario_of_episode']

    def subset(self, idx):
        """Return a paired env holding only episodes ``idx`` (same episodes and noise)."""
        idx = np.atleast_1d(idx)
        new = object.__new__(VecIBVSEnv)
        new.__dict__.update({k: v for k, v in self.__dict__.items() if k not in self._PER_EP})
        for k in self._PER_EP:
            setattr(new, k, getattr(self, k)[idx])
        new.scen = [self.scen[i] for i in idx]
        new.E, new.copies, new.B = len(idx), 1, len(idx)
        new.ep_ids = self.ep_ids[idx]
        new.ep_rngs = [np.random.default_rng([self.seed, int(i)]) for i in new.ep_ids]
        return new

    def _draw(self, fn, shape):
        """Draw (E, *shape) from the shared stream or the per-episode streams."""
        if self.ep_rngs is None:
            return fn(self.rng, (self.E,) + shape)
        return np.stack([fn(g, shape) for g in self.ep_rngs])

    # ------------------------------------------------------------------ helpers
    def _tile(self, a):
        """Replicate per-episode arrays (E, ...) to the batch (copies * E, ...)."""
        return np.tile(a, (self.copies,) + (1,) * (a.ndim - 1))

    def _per_ep(self, attr):
        return np.array([getattr(s, attr) for s in self.scen], float)

    def _sample_episodes(self):
        r, E = self.rng, self.E
        motion = [s.motion for s in self.scen]
        self.is_circle = np.array([m in ('circle', 'perturbed') for m in motion])
        self.is_perturbed = np.array([m == 'perturbed' for m in motion])
        self.is_ship = np.array([m == 'ship' for m in motion])
        lo = np.array([s.omega[0] for s in self.scen])
        hi = np.array([s.omega[1] for s in self.scen])
        self.omega = r.uniform(lo, hi) * r.choice([-1, 1], E)
        self.radius = np.array([r.uniform(*s.radius) for s in self.scen]) * self.is_circle
        self.phi0 = r.uniform(0, 2 * np.pi, E)
        k = self._per_ep('ship_scale')[:, None] * self.is_ship[:, None]
        self.ship_A = k * r.uniform([0.02, 0.01, 0.03], [0.04, 0.03, 0.06], (E, 3))
        self.ship_f = r.uniform([0.08, 0.08, 0.15], [0.15, 0.15, 0.30], (E, 3))
        self.ship_p = r.uniform(0, 2 * np.pi, (E, 3))
        self.ship_RA = k * np.deg2rad(r.uniform([2, 1, 0.5], [4, 3, 1.5], (E, 3)))
        self.ship_Rf = r.uniform(0.08, 0.20, (E, 3))
        self.ship_Rp = r.uniform(0, 2 * np.pi, (E, 3))
        self.px_noise = self._per_ep('px_noise')
        self.d_alpha = self._per_ep('depth_alpha')
        self.d_beta = self._per_ep('depth_beta')
        self.d_out = self._per_ep('depth_outlier_p')
        self.d_nan = self._per_ep('depth_nan_p')
        self.delay = np.array([s.delay for s in self.scen])

        # initial camera poses (rejection-sampled so that the tag is fully visible)
        t0 = np.zeros((E, 3))
        rv0 = np.zeros((E, 3))
        todo = np.ones(E, bool)
        zs = self.cfg.z_star
        while todo.any():
            n = todo.sum()
            rv = r.uniform([-0.25, -0.25, -0.6], [0.25, 0.25, 0.6], (n, 3))
            t = r.uniform([-0.075, -0.06, -0.22], [0.075, 0.06, 0.15], (n, 3))
            Rwc = expm_so3(rv)
            rel = ((self.p_tag + [0, 0, zs])[None] - t[:, None]).swapaxes(1, 2)
            P = (np.swapaxes(Rwc, 1, 2) @ rel).swapaxes(1, 2)
            px = project(P, self.cam)
            ok = ((px[..., 0] > 30) & (px[..., 0] < self.cam.width - 30) & (px[..., 1] > 30)
                  & (px[..., 1] < self.cam.height - 30) & (P[..., 2] > 0.25)).all(1)
            idx = np.flatnonzero(todo)
            t0[idx[ok]], rv0[idx[ok]] = t[ok], rv[ok]
            todo[idx[ok]] = False
        self.t0, self.rv0 = t0, rv0

    # ------------------------------------------------------------------ dynamics
    def _tag_pose(self, time):
        """World pose of the tag for every episode at ``time`` -> R (E,3,3), t (E,3)."""
        th = self.phi0 + self.omega * time
        rad = self.radius + self.is_perturbed * 0.002 * np.sin(5 * self.omega * time) - \
            self.is_perturbed * 0.002
        circ = np.stack([rad * np.cos(th) - self.radius * np.cos(self.phi0),
                         rad * np.sin(th) - self.radius * np.sin(self.phi0),
                         np.zeros(self.E)], 1)
        lin = self.ship_A * (np.sin(2 * np.pi * self.ship_f * time + self.ship_p)
                             - np.sin(self.ship_p))
        ang = self.ship_RA * (np.sin(2 * np.pi * self.ship_Rf * time + self.ship_Rp)
                              - np.sin(self.ship_Rp))
        t = circ + lin + np.array([0, 0, self.cfg.z_star])
        return expm_so3(ang), t

    def _points_cam(self):
        Rt, tt = self._tag_pose(self.time)
        Rt, tt = self._tile(Rt), self._tile(tt)
        Pw = (Rt @ self.p_tag.T).swapaxes(1, 2) + tt[:, None]            # (B,5,3)
        rel = (Pw - self.twc[:, None]).swapaxes(1, 2)
        return (np.swapaxes(self.Rwc, 1, 2) @ rel).swapaxes(1, 2)

    def _measure(self, P):
        """Noisy pixel / depth measurement of camera-frame points (common random numbers)."""
        D = self._draw
        px = project(P, self.cam)
        n_px = self._tile(D(lambda g, s: g.normal(0, 1, s), (5, 2)) * self.px_noise[:, None, None])
        Z = P[..., 2]
        g = self._tile(D(lambda g, s: g.normal(0, 1, s), (5,)))
        u_out, u_side, u_nan = (self._tile(D(lambda g, s: g.random(s), (5,))) for _ in range(3))
        f_near = self._tile(D(lambda g, s: g.uniform(0.01, 0.2, s), (5,)))
        f_far = self._tile(D(lambda g, s: g.uniform(5.0, 10.0, s), (5,)))
        a, b = self._tile(self.d_alpha)[:, None], self._tile(self.d_beta)[:, None]
        Zm = Z + g * (a * Z + b)
        out = u_out < self._tile(self.d_out)[:, None]
        Zm = np.where(out & (u_side < 0.5), Z * f_near, Zm)
        Zm = np.where(out & (u_side >= 0.5), Z * f_far, Zm)
        Zm = np.where(u_nan < self._tile(self.d_nan)[:, None], np.nan, Zm)
        return px + n_px, Zm

    # ------------------------------------------------------------------ API
    def reset(self):
        B = self.B
        self.time = 0.0
        self.k = 0
        self.Rwc = expm_so3(self._tile(self.rv0))
        self.twc = self._tile(self.t0).copy()
        self.v_applied = np.zeros((B, 6))
        self.alive = np.ones(B, bool)
        self.fail_step = np.full(B, -1)
        T = self.cfg.steps
        self.err_px = np.full((B, T + 1), np.nan)
        self.cmd_lin = np.zeros((B, T))
        self.cmd_ang = np.zeros((B, T))
        self.dcmd = np.zeros((B, T))
        self.sat = np.zeros((B, T), bool)
        self.processed = np.zeros((B, T), bool)
        self._last_cmd = np.zeros((B, 6))
        P = self._points_cam()
        self.err_px[:, 0] = self._true_err(P)
        m = self._measure(P)
        self._buf = [m] * 3                                    # delay buffer (max delay 2)
        return self._obs()

    def _true_err(self, P):
        e = project(P, self.cam) - self.px_des
        return np.sqrt((e ** 2).sum(-1).mean(-1))

    def _obs(self):
        d = self._tile(self.delay)
        px = np.where((d == 1)[:, None, None], self._buf[-2][0],
                      np.where((d == 2)[:, None, None], self._buf[-3][0], self._buf[-1][0]))
        Z = np.where((d == 1)[:, None], self._buf[-2][1],
                     np.where((d == 2)[:, None], self._buf[-3][1], self._buf[-1][1]))
        return {'px': px, 'depth': Z, 'alive': self.alive.copy(), 'k': self.k}

    def step(self, v_cmd: np.ndarray, processed: np.ndarray | None = None):
        cfg, k = self.cfg, self.k
        v_cmd = np.where(np.isfinite(v_cmd), v_cmd, 0.0)
        v_sat = saturate(v_cmd, cfg.max_lin, cfg.max_ang)
        self.sat[:, k] = np.abs(v_sat - v_cmd).max(1) > 1e-9
        self.cmd_lin[:, k] = np.linalg.norm(v_sat[:, :3], axis=1)
        self.cmd_ang[:, k] = np.linalg.norm(v_sat[:, 3:], axis=1)
        self.dcmd[:, k] = np.linalg.norm(v_sat - self._last_cmd, axis=1) / self.dt
        self._last_cmd = v_sat
        self.processed[:, k] = True if processed is None else processed
        a = np.exp(-self.dt / cfg.actuator_tau)
        self.v_applied = a * self.v_applied + (1 - a) * v_sat
        live = self.alive[:, None]
        v = np.where(live, self.v_applied, 0.0)
        self.twc = self.twc + (self.Rwc @ v[:, :3, None])[..., 0] * self.dt
        self.Rwc = self.Rwc @ expm_so3(v[:, 3:] * self.dt)
        self.time += self.dt
        self.k += 1
        P = self._points_cam()
        px = project(P, self.cam)
        lost = ((px[..., 0] < 0) | (px[..., 0] > self.cam.width) | (px[..., 1] < 0)
                | (px[..., 1] > self.cam.height) | (P[..., 2] < cfg.min_depth)).any(1)
        newly = self.alive & lost
        self.fail_step[newly] = self.k
        self.alive &= ~lost
        self.err_px[:, self.k] = np.where(self.alive, self._true_err(P), np.nan)
        self._buf = self._buf[1:] + [self._measure(P)]
        return self._obs()

    @property
    def done(self) -> bool:
        return self.k >= self.cfg.steps
