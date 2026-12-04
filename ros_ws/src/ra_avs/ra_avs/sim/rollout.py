# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Run a controller on a VecIBVSEnv and turn the logs into per-episode metrics."""
from __future__ import annotations

import numpy as np


def rollout(env, ctrl, on_step=None):
    obs = env.reset()
    ctrl.reset(env.B)
    while not env.done:
        v, proc = ctrl.act(obs)
        obs = env.step(v, proc)
        if on_step is not None:
            on_step(env)
    return env


def episode_metrics(env):
    """Per-episode metrics as a dict of (B,) arrays (true, noise-free pixel error)."""
    T, fps = env.cfg.steps, env.cfg.fps
    err = env.err_px[:, 1:]
    alive = np.isfinite(err)
    success = env.fail_step < 0
    half = T // 2
    with np.errstate(all='ignore'):
        ss = np.sqrt(np.nanmean(err[:, half:] ** 2, axis=1))
        mean_err = np.nanmean(err, axis=1)
        below = err < 3.0
        # settle: first index after which the error stays below 3 px
        stays = np.flip(np.logical_and.accumulate(np.flip(below, 1), axis=1), 1)
        settle_idx = np.where(stays.any(1), stays.argmax(1), -1)
        t_settle = np.where(settle_idx >= 0, (settle_idx + 1) / fps, np.nan)
        n_alive = np.maximum(alive.sum(1), 1)
        jerk = (env.dcmd * alive).sum(1) / n_alive
        sat = (env.sat * alive).sum(1) / n_alive
        proc = (env.processed * alive).sum(1) / n_alive
        lin = (env.cmd_lin * alive).sum(1) / n_alive
    return {'success': success, 'rmse_ss_px': np.where(success, ss, np.nan),
            'mean_err_px': mean_err, 't_settle_s': np.where(success, t_settle, np.nan),
            'cmd_rate': jerk, 'sat_frac': sat, 'processed_frac': proc, 'mean_lin_speed': lin}


def es_cost(env, beta_compute=0.3, w_smooth=0.02, fail_pen=20.0):
    """Scalar cost per episode used as the ES training objective (lower is better)."""
    T = env.cfg.steps
    err = env.err_px[:, 1:]
    alive = np.isfinite(err)
    n = np.maximum(alive.sum(1), 1)
    track = np.where(alive, err / 10.0, 0).sum(1) / n
    failed = env.fail_step >= 0
    frac_left = np.where(failed, 1.0 - env.fail_step / T, 0.0)
    smooth = (env.dcmd * alive).sum(1) / n
    proc = (env.processed * alive).sum(1) / n
    return track + failed * fail_pen * (0.5 + frac_left) + w_smooth * smooth + beta_compute * proc
