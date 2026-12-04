# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Per-point depth for the interaction matrix.

``fuse_depth`` combines the measured depth with a closed-form estimate from the
apparent tag size, ``Z_size = f * side_m / side_px``. That estimate replaces the
ELM-PSO network of the reference design: it needs no training data and costs a
few arithmetic operations. ``HoldDepth`` is the simple fallback used for the
baselines (last valid value per point).
"""
from __future__ import annotations

import numpy as np

from ra_avs.core.geometry import mean_side_px

Z_MIN, Z_MAX = 0.15, 5.0


def _valid(Z):
    return np.isfinite(Z) & (Z > Z_MIN) & (Z < Z_MAX)


def row_nanmedian(X):
    """
    Row-wise median ignoring NaN, identical to ``np.nanmedian(X, axis=1)``.

    ``np.nanmedian`` goes through masked arrays and dominated the controller's run
    time; sorting puts NaN last, so the median is read from the first ``n`` entries.
    Rows that are all NaN return NaN.
    """
    S = np.sort(X, axis=1)
    n = np.isfinite(X).sum(1)
    lo = np.take_along_axis(S, np.maximum((n - 1) // 2, 0)[:, None], 1)[:, 0]
    hi = np.take_along_axis(S, np.maximum(n // 2, 0)[:, None], 1)[:, 0]
    with np.errstate(invalid='ignore'):
        return np.where(n > 0, (lo + hi) / 2.0, np.nan)


def fuse_depth(px, Zm, fx, tag_side, agree=0.30, point_tol=0.15):
    """
    Robust depth per point.

    Returns ``(Z (B, N), confidence (B,))``. The reference depth is the median of
    the valid measurements when it agrees with the size-based estimate within
    ``agree`` (relative), otherwise the size-based estimate. Each point keeps its
    own measurement only if it is within ``point_tol`` of that reference.
    ``confidence`` is the fraction of points whose own measurement was kept.
    """
    z_size = fx * tag_side / np.maximum(mean_side_px(px), 1e-6)
    ok = _valid(Zm)
    Zv = np.where(ok, Zm, np.nan)
    n_ok = ok.sum(1)
    z_med = row_nanmedian(np.where(n_ok[:, None] > 0, Zv, 0.0))
    use_med = (n_ok >= 2) & (np.abs(z_med - z_size) < agree * z_size)
    z_ref = np.where(use_med, z_med, z_size)
    keep = ok & (np.abs(Zm - z_ref[:, None]) < point_tol * z_ref[:, None])
    Z = np.where(keep, Zm, z_ref[:, None])
    return Z, keep.mean(1)


class HoldDepth:
    """Replace invalid depth with the last valid value of the same point (baseline)."""

    def __init__(self, z_init: float):
        self.z_init = z_init
        self.last = None

    def reset(self, B, N=5):
        self.last = np.full((B, N), self.z_init)

    def __call__(self, Zm):
        ok = _valid(Zm)
        self.last = np.where(ok, Zm, self.last)
        return self.last.copy(), ok.mean(1)
