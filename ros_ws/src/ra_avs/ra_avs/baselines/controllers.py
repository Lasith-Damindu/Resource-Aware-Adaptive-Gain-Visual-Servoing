# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Baseline gain schedules sharing the RA-AVS observation interface."""
from __future__ import annotations

import numpy as np

from ra_avs.core.depth import HoldDepth
from ra_avs.core.geometry import (Camera, desired_features, feature_error, interaction_matrix,
                                  lstsq_twist)


class _IBVSBase:
    def __init__(self, cam=Camera(), tag_side=0.04, side_px=40.0):
        self.cam = cam
        self.px_des = desired_features(cam, side_px)
        self.hold = HoldDepth(cam.fx * tag_side / side_px)

    def reset(self, B):
        self.hold.reset(B)

    def _s(self, obs):
        Z, _ = self.hold(obs['depth'])
        e = feature_error(obs['px'], self.px_des[None], self.cam)
        L = interaction_matrix(obs['px'], Z, self.cam)
        return e, L, lstsq_twist(L, e)


class FixedGain(_IBVSBase):
    """Classical IBVS, v = -lambda L^+ e with constant lambda."""

    def __init__(self, lam, **kw):
        super().__init__(**kw)
        self.lam = lam

    def act(self, obs):
        _, _, s = self._s(obs)
        return -self.lam * s, np.ones(len(s), bool)


class AdaptiveGainExp(_IBVSBase):
    """
    Hand-designed adaptive gain used in ViSP (vpAdaptiveGain).

    lambda(x) = (l0 - linf) exp(-l0' x / (l0 - linf)) + linf, x = ||e||_inf.
    """

    def __init__(self, l0, linf, slope0, **kw):
        super().__init__(**kw)
        self.l0, self.linf, self.slope0 = l0, linf, slope0

    def act(self, obs):
        e, _, s = self._s(obs)
        x = np.abs(e).max(1)
        d = self.l0 - self.linf
        lam = d * np.exp(-self.slope0 * x / d) + self.linf
        return -lam[:, None] * s, np.ones(len(s), bool)


def reference_reward(e, e_dot, fx, fy):
    """Reward of the reference design (+1 inside 5 px, else -(0.6|e|^2 + 0.1|e_dot|^2))."""
    e_uv = e.reshape(-1, 2)
    if (np.abs(e_uv[:, 0]) < 5.0 / fx).all() and (np.abs(e_uv[:, 1]) < 5.0 / fy).all():
        return 1.0
    return float(-(0.6 * e.dot(e) + 0.1 * e_dot.dot(e_dot)))


class RLGain(_IBVSBase):
    """
    Wraps a v1 agent (CAQL or Q-learning) exactly as the v1 ROS node used it.

    Single environment only (B = 1): state s = L^+ e, gain = agent(s), v = -gain s,
    reward from the reference design, learning continues online.
    """

    def __init__(self, agent, learn=True, **kw):
        super().__init__(**kw)
        self.agent = agent
        self.learn = learn

    def act(self, obs):
        e, L, s = self._s(obs)
        gain, _ = self.agent.act(s[0])
        v = -gain * s
        if self.learn:
            self.agent.observe(reference_reward(e[0], (L[0] @ v[0]), self.cam.fx, self.cam.fy))
        return v, np.ones(1, bool)
