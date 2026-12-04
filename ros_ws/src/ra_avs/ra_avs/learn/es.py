# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Antithetic evolution strategies (OpenAI-ES style) for the 10 RA-AVS parameters.

Gradient-free, CPU-only: each generation evaluates ``2P`` parameter vectors on the
same ``E`` simulated episodes (common random numbers), ranks them, and takes an
Adam step on the mean. Model selection uses a fixed validation set.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from ra_avs.core.controller import ControllerConfig, RAAVSController, RAAVSParams
from ra_avs.sim.env import TRAIN_SCENARIOS, VecIBVSEnv
from ra_avs.sim.rollout import es_cost, rollout

X0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0,      # gain weights -> lambda ~ 2.5
               -0.4,                               # ff gain ~ 0.6
               1.4,                                # est alpha ~ 0.8
               -1.1,                               # skip error ~ 2 px
               -1.7])                              # skip speed ~ 0.3 px/frame


@dataclass
class ESConfig:
    generations: int = 120
    pairs: int = 16                  # population = 2 * pairs
    episodes_per_scenario: int = 6   # per generation, shared by the population
    sigma: float = 0.25
    lr: float = 0.08
    val_every: int = 5
    val_episodes_per_scenario: int = 30
    val_seed: int = 1000
    train_seed: int = 10_000
    beta_compute: float = 0.3


def evaluate_population(X, scen, eps, seed, ctrl_cfg, beta):
    """Mean ES cost of each row of X (P, 10) on the same episodes."""
    P = len(X)
    env = VecIBVSEnv(scen, eps, seed=seed, copies=P)
    params = RAAVSParams.from_raw(np.repeat(X, env.E, axis=0))
    rollout(env, RAAVSController(params, ctrl_cfg))
    return es_cost(env, beta_compute=beta).reshape(P, env.E).mean(1)


def centered_ranks(f):
    r = np.empty(len(f))
    r[np.argsort(f)] = np.arange(len(f))
    return r / (len(f) - 1) - 0.5


def train_es(cfg: ESConfig = ESConfig(), ctrl_cfg: ControllerConfig | None = None,
             x0=None, log=print):
    ctrl_cfg = ctrl_cfg or ControllerConfig()
    rng = np.random.default_rng(cfg.train_seed)
    x = np.array(X0 if x0 is None else x0, float)
    m, v = np.zeros_like(x), np.zeros_like(x)
    b1, b2 = 0.9, 0.999
    best = (np.inf, x.copy(), -1)
    history = []
    cpu0, wall0 = time.process_time(), time.perf_counter()
    env_steps = 0
    for g in range(cfg.generations + 1):
        if g % cfg.val_every == 0 or g == cfg.generations:
            val = evaluate_population(x[None], TRAIN_SCENARIOS, cfg.val_episodes_per_scenario,
                                      cfg.val_seed, ctrl_cfg, cfg.beta_compute)[0]
            if val < best[0]:
                best = (val, x.copy(), g)
            history.append({'generation': g, 'val_cost': float(val),
                            'cpu_s': time.process_time() - cpu0, 'env_steps': env_steps})
            log(f'gen {g:4d}  val cost {val:.4f}  best {best[0]:.4f} (gen {best[2]})  '
                f'cpu {time.process_time() - cpu0:6.1f}s')
        if g == cfg.generations:
            break
        eps = rng.normal(size=(cfg.pairs, len(x)))
        X = np.concatenate([x + cfg.sigma * eps, x - cfg.sigma * eps])
        f = evaluate_population(X, TRAIN_SCENARIOS, cfg.episodes_per_scenario,
                                cfg.train_seed + 1 + g, ctrl_cfg, cfg.beta_compute)
        env_steps += len(X) * len(TRAIN_SCENARIOS) * cfg.episodes_per_scenario * 300
        u = centered_ranks(f)
        du = u[:cfg.pairs] - u[cfg.pairs:]
        grad = (du[:, None] * eps).sum(0) / (2 * cfg.pairs * cfg.sigma)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        mh, vh = m / (1 - b1 ** (g + 1)), v / (1 - b2 ** (g + 1))
        x = x - cfg.lr * mh / (np.sqrt(vh) + 1e-8)                 # minimise cost
    return {'x_best': best[1], 'val_cost_best': float(best[0]), 'best_generation': best[2],
            'x_final': x, 'history': history, 'cpu_s': time.process_time() - cpu0,
            'wall_s': time.perf_counter() - wall0, 'env_steps': env_steps}
