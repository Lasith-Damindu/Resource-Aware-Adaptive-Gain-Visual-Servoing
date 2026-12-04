# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Continuous Action Q-Learning (CAQL) agent that outputs the IBVS gain lambda."""
from __future__ import annotations

from dataclasses import dataclass
import os
import threading

import numpy as np
from ra_avs.baselines.v1.base_agent import GainAgent
from ra_avs.baselines.v1.models import ActionFunction, QNetwork
from ra_avs.baselines.v1.normalizer import Normalizer
from ra_avs.baselines.v1.optimizer import ga_argmax_action
from ra_avs.baselines.v1.replay_buffer import ReplayBuffer
from ra_avs.baselines.v1.trainer import Trainer
import torch


@dataclass
class CAQLConfig:
    """Hyper-parameters (defaults reproduce the original thesis setup)."""

    state_dim: int = 6
    action_dim: int = 1
    gamma: float = 0.99
    batch_size: int = 64
    train_interval: float = 3.0        # seconds between training ticks
    updates_per_tick: int = 1          # gradient steps per tick
    lambda_min: float = 0.05
    lambda_max: float = 5.0
    ga_iters: int = 50
    ga_lr: float = 1e-4
    tau: float = 0.005                 # Polyak factor for the target critic
    min_replay_size: int = 250
    replay_capacity: int = 200_000
    q_lr: float = 1e-4
    actor_lr: float = 3e-3
    actor_alpha: float = 0.1           # weight of the value-consistency term
    k1: float = 0.1                    # dynamic GA tolerance = TD * k1 * k2^step
    k2: float = 0.1
    noise_max: float = 0.2
    noise_min: float = 0.05
    noise_decay: float = 0.999
    noise_cycle_length: int = 1000
    mode_cycle_length: int = 3000      # GA (explore) / actor (exploit) alternation
    ga_phase_length: int = 1500
    use_action_function: bool = False
    model_dir: str = '~/ros_workspace/models/caql'
    device: str = 'auto'
    seed: int | None = None

    @property
    def bounds(self):
        return (self.lambda_min, self.lambda_max)


class CAQLAgent(GainAgent):
    """CAQL with optional imitation actor and asynchronous background training."""

    def __init__(self, cfg: CAQLConfig | None = None, logger=None, start_training: bool = True):
        super().__init__(logger)
        self.cfg = cfg = cfg or CAQLConfig()
        dev = cfg.device
        if dev == 'auto':
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(dev)
        self.rng = np.random.default_rng(cfg.seed)
        if cfg.seed is not None:
            torch.manual_seed(cfg.seed)
        self._info(f'[CAQL] device={self.device}')

        sd, ad = cfg.state_dim, cfg.action_dim
        self.normalizer = Normalizer(sd)
        self.qnet = QNetwork(sd, ad).to(self.device)
        self.q_target = QNetwork(sd, ad).to(self.device)
        self.qnet_live = QNetwork(sd, ad).to(self.device)
        self.q_target.load_state_dict(self.qnet.state_dict())
        self.qnet_live.load_state_dict(self.qnet.state_dict())
        self.q_target.requires_grad_(False)   # never trained directly
        self.qnet_live.requires_grad_(False)  # GA only needs dQ/da
        q_opt = torch.optim.Adam(self.qnet.parameters(), lr=cfg.q_lr)

        self.actor = self.actor_live = actor_opt = None
        if cfg.use_action_function:
            self.actor = ActionFunction(sd, ad).to(self.device)
            self.actor_live = ActionFunction(sd, ad).to(self.device)
            self.actor_live.load_state_dict(self.actor.state_dict())
            self.actor_live.requires_grad_(False)
            actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)

        self.replay = ReplayBuffer(sd, ad, cfg.replay_capacity, seed=cfg.seed)
        self.trainer = Trainer(cfg, self.replay, self.qnet, self.qnet_live, self.q_target, q_opt,
                               self.device, self.actor, self.actor_live, actor_opt, logger)

        self.model_dir = os.path.expanduser(cfg.model_dir)
        self.qnet_path = os.path.join(self.model_dir, 'qnet.pth')
        self.actor_path = os.path.join(self.model_dir, 'actor.pth')
        self.norm_path = os.path.join(self.model_dir, 'normalizer.npz')

        self.sample_counter = 0
        self.noise_step = 0
        self.noise_scale = cfg.noise_max
        self._pending = None          # (s_t, a_t_norm, r_t) waiting for s_{t+1}
        self.last_action: float | None = None

        self._stop = threading.Event()
        self._thread = None
        if start_training:
            self._thread = threading.Thread(target=self._train_loop, name='caql-train',
                                            daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ training
    def _train_loop(self) -> None:
        while not self._stop.wait(self.cfg.train_interval):
            try:
                self.trainer.tick()
            except Exception as exc:  # keep the control loop alive
                self._warn(f'[CAQL] training error: {exc}')

    # ------------------------------------------------------------------ acting
    def act(self, state):
        cfg = self.cfg
        state = np.asarray(state, np.float64).ravel()
        self.normalizer.update(state)
        s_norm = self.normalizer.normalize(state)

        # Close the previous transition (s_t, a_t, r_t, s_{t+1}).
        if self._pending is not None and self._pending[2] is not None:
            s_prev, a_prev, r_prev = self._pending
            self.replay.push(self.normalizer.normalize(s_prev), [a_prev], r_prev, s_norm, False)
        self._pending = None

        noise = 0.0
        if len(self.replay) < cfg.min_replay_size:
            action = float(self.rng.uniform(*cfg.bounds))           # warm-up: uniform random
        else:
            use_ga = (self.sample_counter % cfg.mode_cycle_length) < cfg.ga_phase_length
            if not use_ga and self.actor_live is not None:
                with self.trainer.live_lock, torch.no_grad():
                    a_n = self.actor_live(torch.from_numpy(s_norm).to(self.device)).item()
                action = Normalizer.denormalize_action(a_n, cfg.bounds)
            else:
                warm = (Normalizer.normalize_action(self.last_action, cfg.bounds)
                        if self.last_action is not None else None)
                try:
                    with self.trainer.live_lock:
                        a_n = ga_argmax_action(self.qnet_live, s_norm, (-1.0, 1.0), cfg.ga_iters,
                                               cfg.ga_lr, device=self.device, warmstart=warm,
                                               rng=self.rng)
                    action = Normalizer.denormalize_action(a_n, cfg.bounds)
                except Exception as exc:
                    self._warn(f'[CAQL] GA argmax failed ({exc}); using warm-start')
                    action = (self.last_action if self.last_action is not None
                              else float(np.mean(cfg.bounds)))
            self._update_noise_scale()
            noise = float(self.rng.normal(0.0, self.noise_scale))
            action = float(np.clip(action + noise, *cfg.bounds))

        self.last_action = action
        self._pending = (state, Normalizer.normalize_action(action, cfg.bounds), None)
        self.sample_counter += 1
        return action, noise

    def observe(self, reward: float, done: bool = False) -> None:
        if self._pending is None:
            return
        s, a, _ = self._pending
        if done:
            s_n = self.normalizer.normalize(s)
            self.replay.push(s_n, [a], reward, s_n, True)
            self._pending = None
        else:
            self._pending = (s, a, float(reward))

    def reset_episode(self) -> None:
        self._pending = None

    def _update_noise_scale(self) -> None:
        """Exponential decay that restarts at ``noise_max`` every ``noise_cycle_length`` steps."""
        c = self.cfg
        if self.noise_step % c.noise_cycle_length == 0:
            self.noise_scale = c.noise_max
        else:
            self.noise_scale = max(self.noise_scale * c.noise_decay, c.noise_min)
        self.noise_step += 1

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        try:
            os.makedirs(self.model_dir, exist_ok=True)
            with self.trainer.train_lock:
                torch.save(self.qnet.state_dict(), self.qnet_path)
                if self.actor is not None:
                    torch.save(self.actor.state_dict(), self.actor_path)
            np.savez(self.norm_path, **self.normalizer.state_dict())
            self._info(f'[CAQL] checkpoint saved to {self.model_dir}')
        except Exception as exc:
            self._warn(f'[CAQL] save failed: {exc}')

    def load(self) -> None:
        def _load(path):
            return torch.load(path, map_location=self.device, weights_only=True)
        try:
            with self.trainer.train_lock:
                if os.path.exists(self.qnet_path):
                    self.qnet.load_state_dict(_load(self.qnet_path))
                    self.q_target.load_state_dict(self.qnet.state_dict())
                    self._info(f'[CAQL] critic loaded from {self.qnet_path}')
                else:
                    self._warn(f'[CAQL] no critic checkpoint at {self.qnet_path}')
                if self.actor is not None and os.path.exists(self.actor_path):
                    self.actor.load_state_dict(_load(self.actor_path))
                    self._info(f'[CAQL] actor loaded from {self.actor_path}')
                self.trainer.sync_live()   # live copies must match the loaded weights
            if os.path.exists(self.norm_path):
                with np.load(self.norm_path) as d:
                    self.normalizer.load_state_dict(dict(d))
        except Exception as exc:
            self._warn(f'[CAQL] load failed: {exc}')

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
