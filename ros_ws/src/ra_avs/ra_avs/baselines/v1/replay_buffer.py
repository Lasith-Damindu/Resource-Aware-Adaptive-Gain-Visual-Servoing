# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Pre-allocated NumPy ring-buffer for experience replay.

Compared with a ``deque`` of tuples this gives O(batch) sampling (deque
indexing is O(n) in the middle), no per-sample object allocation and no
``np.stack`` on every draw.
"""
from __future__ import annotations

import threading

import numpy as np


class ReplayBuffer:
    """Fixed-capacity FIFO replay memory with uniform sampling (thread-safe)."""

    def __init__(self, state_dim: int, action_dim: int = 1, capacity: int = 200_000,
                 seed: int | None = None):
        self.capacity = int(capacity)
        self.s = np.zeros((capacity, state_dim), np.float32)
        self.a = np.zeros((capacity, action_dim), np.float32)
        self.r = np.zeros(capacity, np.float32)
        self.sn = np.zeros((capacity, state_dim), np.float32)
        self.d = np.zeros(capacity, np.float32)
        self._idx = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def push(self, s, a, r, s_next, done) -> None:
        with self._lock:
            i = self._idx
            self.s[i] = s
            self.a[i] = np.asarray(a, np.float32).reshape(-1)
            self.r[i] = r
            self.sn[i] = s_next
            self.d[i] = float(done)
            self._idx = (i + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int):
        """Return ``(s, a, r, s_next, done)`` arrays of length ``batch_size`` (no replacement)."""
        with self._lock:
            if batch_size > self._size:
                raise ValueError(f'Requested {batch_size} samples, buffer holds {self._size}')
            idx = self._rng.choice(self._size, batch_size, replace=False)
            return (self.s[idx], self.a[idx], self.r[idx], self.sn[idx], self.d[idx])

    def __len__(self) -> int:
        return self._size
