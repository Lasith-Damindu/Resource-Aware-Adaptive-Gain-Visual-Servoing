#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Tune / train every baseline on the same training and validation data as RA-AVS.

* Fixed gain and exponential adaptive gain (ViSP-style): grid search on the
  validation set (seed 1000), same ES cost without the compute term.
* v1 CAQL and Q-learning agents (previous codebase, PyTorch): trained online on
  sequential training episodes (seed 20000), exactly as the v1 node runs them:
  - caql_ref:   one gradient update every 90 steps (= every 3 s at 30 fps, v1 default)
  - caql_dense: 90 updates every 90 steps (one per control step); optional, slow
  - qlearning:  tabular, v1 defaults
Results are merged into results/baselines_train.json.
Writes models/baselines/* and results/baselines_train.json.
"""
import argparse
import itertools
import json
import os
import time

import _path  # noqa: F401
import numpy as np
from ra_avs.baselines.controllers import AdaptiveGainExp, FixedGain, RLGain
from ra_avs.sim.env import TRAIN_SCENARIOS, VecIBVSEnv
from ra_avs.sim.rollout import es_cost, rollout

ap = argparse.ArgumentParser()
ap.add_argument('--episodes-per-scenario', type=int, default=60)
ap.add_argument('--skip-rl', action='store_true')
ap.add_argument('--rl', default='caql_ref,qlearning',
                help='comma list from caql_ref, caql_dense, qlearning')
a = ap.parse_args()
OUT = _path.BASELINES
os.makedirs(OUT, exist_ok=True)
SUMMARY = os.path.join(_path.ROOT, 'results', 'baselines_train.json')
summary = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
RL = a.rl.split(',')


def val_cost(ctrl):
    env = VecIBVSEnv(TRAIN_SCENARIOS, 30, seed=1000)
    rollout(env, ctrl)
    return float(es_cost(env, beta_compute=0.0).mean())


# ---- classical gain schedules ------------------------------------------------------
LAMBDAS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40]
grid = {lam: val_cost(FixedGain(lam)) for lam in LAMBDAS}
best_lam = min(grid, key=grid.get)
summary['fixed_gain'] = {'grid_val_cost': grid, 'best_lambda': best_lam}
print('fixed gain', best_lam, grid[best_lam])

grid2 = {}
for l0, linf, sl in itertools.product([4, 8, 12, 16, 24, 32], [1, 2, 4, 8, 12, 16],
                                      [5, 20, 60, 150, 400]):
    if linf < l0:
        grid2[(l0, linf, sl)] = val_cost(AdaptiveGainExp(l0, linf, sl))
best2 = min(grid2, key=grid2.get)
summary['adaptive_exp'] = {'best': {'l0': best2[0], 'linf': best2[1], 'slope0': best2[2]},
                           'best_val_cost': grid2[best2], 'n_grid': len(grid2)}
print('adaptive exp', best2, grid2[best2])

# ---- v1 RL agents ----------------------------------------------------------------------
if not a.skip_rl:
    from ra_avs.baselines.v1.caql_agent import CAQLAgent, CAQLConfig
    from ra_avs.baselines.v1.qlearning_agent import QLearningAgent, QLearningConfig

    def train_online(name, agent, updates_per_tick):
        env = VecIBVSEnv(TRAIN_SCENARIOS, a.episodes_per_scenario, seed=20000, paired=True)
        order = np.random.default_rng(0).permutation(env.E)
        ctrl = RLGain(agent, learn=True)
        steps = [0]

        def on_step(_):
            steps[0] += 1
            if hasattr(agent, 'trainer') and steps[0] % 90 == 0:
                for _ in range(updates_per_tick):
                    if len(agent.replay) >= max(agent.cfg.min_replay_size, agent.cfg.batch_size):
                        agent.trainer.train_step()
        cpu0, w0 = time.process_time(), time.perf_counter()
        fails = 0
        for n, i in enumerate(order):
            sub = env.subset(i)
            rollout(sub, ctrl, on_step)
            agent.reset_episode()
            fails += int(sub.fail_step[0] >= 0)
            if (n + 1) % 50 == 0:
                print(f'  {name}: episode {n + 1}/{env.E}, failures so far {fails}', flush=True)
        agent.save()
        if hasattr(agent, 'replay'):
            r = agent.replay
            np.savez(os.path.join(agent.model_dir, 'replay.npz'), s=r.s[:len(r)], a=r.a[:len(r)],
                     r=r.r[:len(r)], sn=r.sn[:len(r)], d=r.d[:len(r)],
                     sample_counter=agent.sample_counter, noise_step=agent.noise_step)
        return {'cpu_s': time.process_time() - cpu0, 'wall_s': time.perf_counter() - w0,
                'env_steps': steps[0], 'episodes': int(env.E), 'train_failures': fails,
                'grad_updates': int(agent.trainer.step_count) if hasattr(agent, 'trainer') else 0}

    for name, upt in [('caql_ref', 1), ('caql_dense', 90)]:
        if name not in RL:
            continue
        ag = CAQLAgent(CAQLConfig(seed=0, model_dir=os.path.join(OUT, name), device='cpu'),
                       start_training=False)
        summary[name] = train_online(name, ag, upt)
        print(name, summary[name], flush=True)
    if 'qlearning' in RL:
        ql = QLearningAgent(QLearningConfig(seed=0, save_every=0,
                                            q_table_file=os.path.join(OUT, 'qlearning', 'q.pkl')))
        summary['qlearning'] = train_online('qlearning', ql, 0)
        summary['qlearning']['epsilon_end'] = ql.epsilon
        print('qlearning', summary['qlearning'])

with open(SUMMARY, 'w') as f:
    json.dump(summary, f, indent=2, default=str)
