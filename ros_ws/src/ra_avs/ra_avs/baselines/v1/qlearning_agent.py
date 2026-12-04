# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Tabular epsilon-greedy Q-learning over a discretised gain set (baseline)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import os
import pickle

import numpy as np
from ra_avs.baselines.v1.base_agent import GainAgent


@dataclass
class QLearningConfig:
    gamma: float = 0.99
    alpha: float = 0.1
    epsilon: float = 0.7
    epsilon_decay: float = 0.9995
    epsilon_min: float = 0.2
    lambda_min: float = 0.05
    lambda_max: float = 5.0
    n_actions: int = 20
    state_decimals: int = 1
    save_every: int = 500              # steps between automatic Q-table saves (0 = off)
    q_table_file: str = '~/ros_workspace/models/qlearning/q_table.pkl'
    seed: int | None = None


class QLearningAgent(GainAgent):
    def __init__(self, cfg: QLearningConfig | None = None, logger=None):
        super().__init__(logger)
        self.cfg = cfg = cfg or QLearningConfig()
        self.gains = np.linspace(cfg.lambda_min, cfg.lambda_max, cfg.n_actions)
        self.epsilon = cfg.epsilon
        self.rng = np.random.default_rng(cfg.seed)
        self.path = os.path.expanduser(cfg.q_table_file)
        self.Q = self._new_table()
        self._pending = None            # (state_key, action_idx, reward)
        self.steps = 0

    def _new_table(self, data=None):
        n = len(self.gains)
        return defaultdict(lambda: np.zeros(n), data or {})

    def _key(self, state) -> tuple:
        return tuple(np.round(np.asarray(state, np.float64).ravel(), self.cfg.state_decimals))

    def act(self, state):
        key = self._key(state)
        if self._pending is not None and self._pending[2] is not None:
            s, a, r = self._pending   # Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
            q = self.Q[s]
            q[a] += self.cfg.alpha * (r + self.cfg.gamma * self.Q[key].max() - q[a])

        if self.rng.random() < self.epsilon:
            idx = int(self.rng.integers(len(self.gains)))
        else:
            idx = int(np.argmax(self.Q[key]))
        self.epsilon = max(self.epsilon * self.cfg.epsilon_decay, self.cfg.epsilon_min)
        self._pending = (key, idx, None)

        self.steps += 1
        if self.cfg.save_every and self.steps % self.cfg.save_every == 0:
            self.save()
        return float(self.gains[idx]), None

    def observe(self, reward: float, done: bool = False) -> None:
        if self._pending is None:
            return
        s, a, _ = self._pending
        if done:
            self.Q[s][a] += self.cfg.alpha * (reward - self.Q[s][a])
            self._pending = None
        else:
            self._pending = (s, a, float(reward))

    def reset_episode(self) -> None:
        self._pending = None

    def save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + '.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump(dict(self.Q), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, self.path)        # atomic: never leaves a half-written table
            self._info(f'[Q-learning] table saved ({len(self.Q)} states) to {self.path}')
        except Exception as exc:
            self._warn(f'[Q-learning] save failed: {exc}')

    def load(self) -> None:
        if not os.path.exists(self.path):
            self._warn(f'[Q-learning] no table at {self.path}, starting fresh')
            return
        try:
            with open(self.path, 'rb') as f:
                self.Q = self._new_table(pickle.load(f))
            self._info(f'[Q-learning] loaded {len(self.Q)} states from {self.path}')
        except Exception as exc:
            self._warn(f'[Q-learning] load failed: {exc}')
