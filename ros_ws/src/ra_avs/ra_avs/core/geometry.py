# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Batched pinhole / IBVS geometry in pure NumPy.

All functions accept a leading batch axis ``B`` (use ``B = 1`` for a single robot),
so the same code runs inside the ROS node and inside the vectorised simulator.
Camera convention: optical frame, x right, y down, z forward.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float = 554.3
    fy: float = 554.3
    cx: float = 320.5
    cy: float = 240.5
    width: int = 640
    height: int = 480


def skew(w: np.ndarray) -> np.ndarray:
    """(B, 3) -> (B, 3, 3) cross-product matrices."""
    z = np.zeros(w.shape[:-1])
    return np.stack([np.stack([z, -w[..., 2], w[..., 1]], -1),
                     np.stack([w[..., 2], z, -w[..., 0]], -1),
                     np.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def expm_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues formula, (B, 3) rotation vectors -> (B, 3, 3) rotation matrices."""
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    small = th < 1e-9
    th_s = np.where(small, 1.0, th)
    a = np.where(small, 1.0, np.sin(th_s) / th_s)
    b = np.where(small, 0.5, (1.0 - np.cos(th_s)) / th_s ** 2)
    return np.eye(3) + a * K + b * (K @ K)


def project(P: np.ndarray, cam: Camera) -> np.ndarray:
    """Camera-frame points (B, N, 3) -> pixels (B, N, 2)."""
    Z = P[..., 2]
    return np.stack([cam.fx * P[..., 0] / Z + cam.cx, cam.fy * P[..., 1] / Z + cam.cy], -1)


def normalized(px: np.ndarray, cam: Camera) -> np.ndarray:
    """Pixels (B, N, 2) -> normalised image coordinates (B, N, 2)."""
    return np.stack([(px[..., 0] - cam.cx) / cam.fx, (px[..., 1] - cam.cy) / cam.fy], -1)


def feature_error(px: np.ndarray, px_des: np.ndarray, cam: Camera) -> np.ndarray:
    """Focal-normalised error, (B, N, 2) -> (B, 2N) ordered [eu1, ev1, eu2, ...]."""
    d = (px - px_des) / np.array([cam.fx, cam.fy])
    return d.reshape(d.shape[0], -1)


def interaction_matrix(px: np.ndarray, Z: np.ndarray, cam: Camera) -> np.ndarray:
    """
    Point-feature interaction matrix, (B, N, 2) pixels + (B, N) depths -> (B, 2N, 6).

    Rows map the camera twist (v, w) in the optical frame to the time derivative
    of the normalised image coordinates of each point (Chaumette & Hutchinson 2006).
    """
    xy = normalized(px, cam)
    x, y = xy[..., 0], xy[..., 1]
    iz = 1.0 / Z
    zero = np.zeros_like(x)
    r1 = np.stack([-iz, zero, x * iz, x * y, -(1 + x * x), y], -1)
    r2 = np.stack([zero, -iz, y * iz, 1 + y * y, -x * y, -x], -1)
    L = np.stack([r1, r2], -2)                               # (B, N, 2, 6)
    return L.reshape(L.shape[0], -1, 6)


def lstsq_twist(L: np.ndarray, e: np.ndarray, damping: float = 1e-9) -> np.ndarray:
    """
    Return ``L^+ e`` for a batch via the 6x6 normal equations.

    Cheaper than an SVD pseudo-inverse for tall full-rank ``L`` (2N >= 6); the
    tiny Tikhonov term keeps it defined near singular configurations.
    """
    Lt = np.swapaxes(L, -1, -2)
    A = Lt @ L + damping * np.eye(6)
    return np.linalg.solve(A, (Lt @ e[..., None]))[..., 0]


def tag_corners(side: float) -> np.ndarray:
    """Tag-frame points: TL, TR, BR, BL corners and the centre, (5, 3)."""
    h = side / 2.0
    return np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0], [0, 0, 0]], float)


def desired_features(cam: Camera, side_px: float = 40.0) -> np.ndarray:
    """Desired pixels (5, 2): a ``side_px`` square centred on the principal point + centre."""
    h = side_px / 2.0
    c = np.array([cam.cx, cam.cy])
    return c + np.array([[-h, -h], [h, -h], [h, h], [-h, h], [0, 0]], float)


def mean_side_px(px: np.ndarray) -> np.ndarray:
    """Mean edge length (pixels) of the 4-corner quadrilateral, (B, 5, 2) -> (B,)."""
    c = px[:, :4]
    return np.linalg.norm(c - np.roll(c, -1, axis=1), axis=-1).mean(-1)
