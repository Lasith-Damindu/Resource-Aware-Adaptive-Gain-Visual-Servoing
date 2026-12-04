# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Resource-aware adaptive-gain IBVS (RA-AVS) controller.

Control law on every processed frame::

    s      = L^+ e                               (unit-gain IBVS twist)
    m      <- a m + (1 - a) [ de/dt - L v_model ] (target-induced error rate)
    lambda = l_min + (l_max - l_min) * sigmoid(w . phi)
    v      = -lambda * s - k * L^+ m

* ``phi`` is a 6-feature description of the situation (error size, target
  speed, depth confidence, distance to the image border, scale error, bias);
  ``w`` (6 numbers) is the learned policy.
* ``m`` estimates how fast the *target* moves the features, using a model of the
  actuator lag and measurement delay, so a moving target is compensated
  feed-forward instead of being chased by the gain alone.
* Event-triggered processing: when the error and the estimated target motion are
  both below learned thresholds the next ``max_skip`` frames are not processed
  (the last command is held), which removes detector and control computation.

Everything is NumPy on a batch axis, about 10 parameters in total, no GPU and no
neural-network library at run time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ra_avs.core.depth import fuse_depth, HoldDepth
from ra_avs.core.geometry import (Camera, desired_features, feature_error, interaction_matrix,
                                  lstsq_twist)

N_RAW = 10


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class RAAVSParams:
    """Constrained parameters decoded from the 10-D search vector used by ES."""

    w: np.ndarray            # (6,) gain-policy weights
    ff_gain: float           # feed-forward gain k in [0, 1.5]
    est_alpha: float         # EMA factor of the motion estimate in (0, 1)
    skip_err_px: float       # skip when RMS error below this [px] (0..8)
    skip_speed_px: float     # ... and estimated feature speed below this [px/frame] (0..2)

    @staticmethod
    def from_raw(x):
        """Decode a (10,) vector, or a (B, 10) population (one parameter set per row)."""
        x = np.asarray(x, float)
        return RAAVSParams(w=x[..., :6].copy(), ff_gain=1.5 * _sig(x[..., 6]),
                           est_alpha=_sig(x[..., 7]), skip_err_px=8.0 * _sig(x[..., 8]),
                           skip_speed_px=2.0 * _sig(x[..., 9]))

    def to_dict(self):
        return {'w': np.asarray(self.w).tolist(), 'ff_gain': float(self.ff_gain),
                'est_alpha': float(self.est_alpha), 'skip_err_px': float(self.skip_err_px),
                'skip_speed_px': float(self.skip_speed_px)}


@dataclass
class ControllerConfig:
    cam: Camera = Camera()
    tag_side: float = 0.04
    side_px: float = 40.0
    fps: float = 30.0
    lam_min: float = 0.05
    lam_max: float = 5.0
    actuator_tau: float = 0.05      # servo first-order lag used by the motion estimator
    delay_frames: int = 1           # measurement latency used by the motion estimator
    max_skip: int = 3               # at most this many consecutive frames are skipped
    use_feedforward: bool = True
    use_fusion: bool = True
    use_skip: bool = True
    use_policy: bool = True         # False -> constant gain ``const_gain``
    const_gain: float = 1.0


def policy_features(e_rms_px, speed_px, conf, margin_px, scale_err):
    """(B,) inputs -> (B, 6) feature matrix."""
    return np.stack([np.ones_like(e_rms_px),
                     np.log10(1.0 + e_rms_px) - 1.0,
                     np.tanh(speed_px / 3.0),
                     conf,
                     np.tanh(margin_px / 100.0),
                     np.tanh(3.0 * scale_err)], -1)


class RAAVSController:
    def __init__(self, params: RAAVSParams, cfg: ControllerConfig | None = None):
        self.p = params
        self.cfg = cfg = cfg or ControllerConfig()
        self.dt = 1.0 / cfg.fps
        self.px_des = desired_features(cfg.cam, cfg.side_px)
        self.hold = HoldDepth(cfg.cam.fx * cfg.tag_side / cfg.side_px)
        self.a_act = np.exp(-self.dt / cfg.actuator_tau)

    def reset(self, B):
        self.B = B
        self.cmd = np.zeros((B, 6))
        self.v_model = np.zeros((B, 6))
        self.v_hist = [np.zeros((B, 6))] * (self.cfg.delay_frames + 1)
        self.int_v = np.zeros((B, 6))   # integral of the modelled applied twist since last frame
        self.e_prev = None
        self.frames_since = np.zeros(B)
        self.m = np.zeros((B, 10))
        self.skip_left = np.zeros(B, int)
        self.hold.reset(B)
        self.last_gain = np.zeros(B)

    def _advance_model(self):
        """Propagate the actuator model by one frame with the command being sent."""
        self.v_model = self.a_act * self.v_model + (1 - self.a_act) * self.cmd
        self.v_hist = self.v_hist[1:] + [self.v_model]
        # the measurement is delay_frames old -> integrate the twist that acted on it
        self.int_v += self.v_hist[0] * self.dt
        self.frames_since += 1

    def act(self, obs):
        """Return ``(twist (B, 6), processed (B,) bool)`` for the batch observation."""
        cfg = self.cfg
        process = (self.skip_left == 0) | (not cfg.use_skip)
        if process.any():
            self._process(obs, process)
        self.skip_left = np.where(process, self.skip_left, self.skip_left - 1)
        out = self.cmd.copy()
        self._advance_model()
        return out, process

    def _bp(self, val, B):
        """Broadcast a scalar or per-row parameter to shape (B,)."""
        return np.broadcast_to(np.asarray(val, float), (B,))

    def _process(self, obs, mask):
        cfg, p, cam = self.cfg, self.p, self.cfg.cam
        B = len(mask)
        alpha = self._bp(p.est_alpha, B)[:, None]
        px, Zm = obs['px'], obs['depth']
        if cfg.use_fusion:
            Z, conf = fuse_depth(px, Zm, cam.fx, cfg.tag_side)
        else:
            Z, conf = self.hold(Zm)
        e = feature_error(px, self.px_des[None], cam)
        L = interaction_matrix(px, Z, cam)
        s = lstsq_twist(L, e)

        # ---- target-motion estimate (normalised units per second) -------------
        if self.e_prev is not None:
            dt_eff = np.maximum(self.frames_since, 1)[:, None] * self.dt
            r = (e - self.e_prev) / dt_eff - (L @ self.int_v[..., None])[..., 0] / dt_eff
            m_new = alpha * self.m + (1 - alpha) * r
            self.m = np.where(mask[:, None], m_new, self.m)
        self.e_prev = e if self.e_prev is None else np.where(mask[:, None], e, self.e_prev)
        self.int_v = np.where(mask[:, None], 0.0, self.int_v)
        self.frames_since = np.where(mask, 0, self.frames_since)

        e_px = (e.reshape(len(e), -1, 2) * [cam.fx, cam.fy])
        e_rms = np.sqrt((e_px ** 2).sum(-1).mean(-1))
        speed = np.sqrt(((self.m.reshape(len(e), -1, 2) * [cam.fx, cam.fy]) ** 2).sum(-1).mean(-1))
        speed_frame = speed * self.dt
        margin = np.minimum.reduce([px[..., 0].min(1), px[..., 1].min(1),
                                    cam.width - px[..., 0].max(1), cam.height - px[..., 1].max(1)])
        scale_err = np.log(np.maximum(np.linalg.norm(px[:, 0] - px[:, 2], axis=1), 1e-3)
                           / (np.sqrt(2) * cfg.side_px))

        if cfg.use_policy:
            phi = policy_features(e_rms, speed_frame, conf, margin, scale_err)
            lam = cfg.lam_min + (cfg.lam_max - cfg.lam_min) * _sig((phi * p.w).sum(-1))
        else:
            lam = np.full(len(e), cfg.const_gain)
        v = -lam[:, None] * s
        if cfg.use_feedforward:
            v = v - self._bp(p.ff_gain, B)[:, None] * lstsq_twist(L, self.m)
        v = np.where(np.isfinite(v), v, 0.0)
        self.cmd = np.where(mask[:, None], v, self.cmd)
        self.last_gain = np.where(mask, lam, self.last_gain)

        if cfg.use_skip:
            calm = ((e_rms < self._bp(p.skip_err_px, B))
                    & (speed_frame < self._bp(p.skip_speed_px, B)))
            self.skip_left = np.where(mask & calm, cfg.max_skip, self.skip_left)
