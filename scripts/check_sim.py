#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Self-checks of the simulator, each paired with a failure control.

1. Image Jacobian: d(features)/dt from integrating the camera must equal L @ v.
   Control: a sign-flipped L column must be REJECTED.
2. Closed loop: IBVS with lambda = 1 on a static, noise-free target must converge.
   Control: lambda = -1 must be REJECTED.
3. Common random numbers: replicated episodes with equal actions are identical.
   Control: different actions per copy must be REJECTED.
Exit code 0 only if every check passes and every control fails.
"""
import sys

import _path  # noqa: F401
import numpy as np
from ra_avs.core.geometry import feature_error, interaction_matrix, lstsq_twist
from ra_avs.sim.env import Scenario, SCENARIOS, SimConfig, VecIBVSEnv

SCENARIOS['_clean'] = Scenario('_clean', 'static', px_noise=0.0, depth_alpha=0.0,
                               depth_beta=0.0, delay=0)
cfg = SimConfig(actuator_tau=1e-6)
results = []


def record(name, ok, expect):
    results.append(ok == expect)
    tag = 'PASS' if ok == expect else 'UNEXPECTED'
    print(f'[{tag}] {name}: check returned {ok}, expected {expect}')


def jacobian_check(mutate=False):
    env = VecIBVSEnv(['_clean'], 200, seed=1, cfg=cfg)
    obs = env.reset()
    rng = np.random.default_rng(2)
    v = rng.normal(0, 0.05, (env.B, 6))
    P = env._points_cam()
    from ra_avs.core.geometry import project
    px0 = project(P, env.cam)
    L = interaction_matrix(px0, P[..., 2], env.cam)
    if mutate:
        L[:, :, 3] *= -1
    h = 1e-4
    env.dt = h
    env.step(v)
    env.step(v)                          # second step: applied twist == v (tau ~ 0)
    px1 = project(env._points_cam(), env.cam)
    env.step(v)
    px2 = project(env._points_cam(), env.cam)
    ds = feature_error(px2, px1, env.cam) / h
    pred = (L @ v[..., None])[..., 0]
    rel = np.linalg.norm(ds - pred, axis=1) / np.linalg.norm(pred, axis=1)
    del obs
    return float(np.max(rel)) < 1e-2


def closed_loop(lam):
    env = VecIBVSEnv(['_clean'], 100, seed=3, cfg=cfg)
    obs = env.reset()
    while not env.done:
        e = feature_error(obs['px'], env.px_des[None], env.cam)
        L = interaction_matrix(obs['px'], obs['depth'], env.cam)
        obs = env.step(-lam * lstsq_twist(L, e))
    final = env.err_px[:, -1]
    return bool(np.all(np.isfinite(final)) and np.all(final < 0.5))


def crn(same_actions=True):
    env = VecIBVSEnv(['circle_noisy'], 20, seed=4, copies=3)
    obs = env.reset()
    rng = np.random.default_rng(5)
    for _ in range(50):
        v = np.tile(rng.normal(0, 0.05, (env.E, 6)), (3, 1))
        if not same_actions:
            v[env.E:] += 0.01
        obs = env.step(v)
    a, b = np.split(obs['px'], 3)[0], np.split(obs['px'], 3)[1]
    return bool(np.allclose(a, b))


record('Jacobian matches finite differences', jacobian_check(), True)
record('Jacobian control (column 3 sign flipped)', jacobian_check(mutate=True), False)
record('Closed loop converges, lambda=+1', closed_loop(1.0), True)
record('Closed loop control, lambda=-1', closed_loop(-1.0), False)
record('Common random numbers, equal actions', crn(True), True)
record('Common random numbers control, different actions', crn(False), False)
ok = all(results)
print('SIMULATOR CHECKS: ALL PASSED' if ok else 'SIMULATOR CHECKS: FAILED')
sys.exit(0 if ok else 1)
