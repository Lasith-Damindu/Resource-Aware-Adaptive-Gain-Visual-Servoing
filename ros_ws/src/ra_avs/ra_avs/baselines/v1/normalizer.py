# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Running mean/variance state normaliser and action scaling helpers."""
from __future__ import annotations

import threading

import numpy as np


class Normalizer:
    """Online state normaliser (Chan et al. parallel variance update), thread-safe."""

    def __init__(self, dim: int, eps: float = 1e-8):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = eps
        self._lock = threading.Lock()

    def update(self, x) -> None:
        x = np.atleast_2d(np.asarray(x, np.float64))
        b_mean, b_var, b_n = x.mean(0), x.var(0), x.shape[0]
        with self._lock:
            delta = b_mean - self.mean
            tot = self.count + b_n
            self.mean = self.mean + delta * b_n / tot
            m2 = self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot
            self.var = m2 / tot
            self.count = tot

    def normalize(self, x) -> np.ndarray:
        with self._lock:
            mean, std = self.mean, np.sqrt(self.var)
        return ((np.asarray(x, np.float64) - mean) / (std + 1e-8)).astype(np.float32)

    def state_dict(self) -> dict:
        return {'mean': self.mean.copy(), 'var': self.var.copy(), 'count': self.count}

    def load_state_dict(self, d: dict) -> None:
        with self._lock:
            self.mean = np.asarray(d['mean'], np.float64)
            self.var = np.asarray(d['var'], np.float64)
            self.count = float(d['count'])

    # ---- action scaling ------------------------------------------------------
    @staticmethod
    def normalize_action(a, bounds):
        lo, hi = bounds
        return 2.0 * (a - lo) / (hi - lo) - 1.0

    @staticmethod
    def denormalize_action(a_n, bounds):
        lo, hi = bounds
        return lo + (a_n + 1.0) * 0.5 * (hi - lo)
