#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Held-out evaluation of RA-AVS, its ablations and all baselines.

Test set: 9 scenarios x N episodes, seed 2000 (never used for training or tuning),
paired noise streams, so every method sees identical episodes and noise.
Writes results/episodes_<part>.csv (one row per method x episode).
"""
import argparse
import csv
import json
import os
import time

import _path  # noqa: F401
import numpy as np
from ra_avs.baselines.controllers import AdaptiveGainExp, FixedGain, RLGain
from ra_avs.core.controller import ControllerConfig, RAAVSController, RAAVSParams
from ra_avs.sim.env import OOD_SCENARIOS, TRAIN_SCENARIOS, VecIBVSEnv
from ra_avs.sim.rollout import episode_metrics, rollout

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', type=int, default=60)
ap.add_argument('--part', choices=['batched', 'rl', 'all'], default='all',
                help='batched = gain schedules (fast), rl = v1 PyTorch agents (slow)')
ap.add_argument('--out', default=os.path.join(_path.ROOT, 'results'))
a = ap.parse_args()
SCEN = TRAIN_SCENARIOS + OOD_SCENARIOS
R = os.path.join(_path.ROOT, 'results')
M = _path.MODELS
BL = _path.BASELINES
base = json.load(open(os.path.join(R, 'baselines_train.json')))
P = RAAVSParams.from_raw(np.load(os.path.join(M, 'ra_avs_balanced.npz'))['raw'])
PA = RAAVSParams.from_raw(np.load(os.path.join(M, 'ra_avs_accuracy.npz'))['raw'])


def test_env():
    return VecIBVSEnv(SCEN, a.episodes, seed=2000, paired=True)


def batched(ctrl):
    env = test_env()
    t0 = time.process_time()
    rollout(env, ctrl)
    return env, time.process_time() - t0


def sequential(make_ctrl, on_step_factory=None):
    """Run episodes one by one (single-robot agents that keep learning across episodes)."""
    full = test_env()
    ctrl = make_ctrl()
    metrics = []
    t0 = time.process_time()
    for i in range(full.E):
        sub = full.subset(i)
        rollout(sub, ctrl, on_step_factory(ctrl) if on_step_factory else None)
        if hasattr(ctrl, 'agent'):
            ctrl.agent.reset_episode()
        metrics.append(episode_metrics(sub))
    merged = {k: np.concatenate([m[k] for m in metrics]) for k in metrics[0]}
    return full, merged, time.process_time() - t0


lam_best = float(base['fixed_gain']['best_lambda'])
ae = base['adaptive_exp']['best']
methods = {
    'RA-AVS balanced': lambda: RAAVSController(P),
    'RA-AVS accuracy': lambda: RAAVSController(PA),
    'RA-AVS bal. w/o feed-forward':
        lambda: RAAVSController(P, ControllerConfig(use_feedforward=False)),
    'RA-AVS bal. w/o frame skipping': lambda: RAAVSController(P, ControllerConfig(use_skip=False)),
    'RA-AVS bal. w/o depth fusion': lambda: RAAVSController(P, ControllerConfig(use_fusion=False)),
    'RA-AVS bal. w/o learned gain (lambda=2.5)':
        lambda: RAAVSController(P, ControllerConfig(use_policy=False, const_gain=2.5)),
    f'Fixed gain (tuned, lambda={lam_best:g})': lambda: FixedGain(lam_best),
    'Fixed gain (lambda=5, v1 upper bound)': lambda: FixedGain(5.0),
    f"Adaptive exp. gain (tuned {ae['l0']}/{ae['linf']}/{ae['slope0']})":
        lambda: AdaptiveGainExp(ae['l0'], ae['linf'], ae['slope0']),
}

rows, cpu = [], {}
for name, mk in (methods.items() if a.part in ('batched', 'all') else []):
    env, c = batched(mk())
    m = episode_metrics(env)
    cpu[name] = c
    for i in range(env.B):
        rows.append({'method': name, 'scenario': env.scenario_of_episode[i], 'episode': i,
                     **{k: float(v[i]) for k, v in m.items()}})
    print(f'{name:45s} done ({c:.1f} cpu s)', flush=True)

if a.part in ('rl', 'all'):
    from ra_avs.baselines.v1.caql_agent import CAQLAgent, CAQLConfig
    from ra_avs.baselines.v1.qlearning_agent import QLearningAgent, QLearningConfig

    def caql(name, greedy):
        cfg = CAQLConfig(seed=1, model_dir=os.path.join(BL, name), device='cpu')
        if greedy:
            cfg.noise_max = cfg.noise_min = 0.0
        ag = CAQLAgent(cfg, start_training=False)
        ag.load()
        d = np.load(os.path.join(cfg.model_dir, 'replay.npz'))
        for t in zip(d['s'], d['a'], d['r'], d['sn'], d['d']):
            ag.replay.push(*t)
        ag.sample_counter, ag.noise_step = int(d['sample_counter']), int(d['noise_step'])
        return RLGain(ag, learn=not greedy)

    def ticker(ctrl):
        n = [0]

        def f(_):
            n[0] += 1
            ag = ctrl.agent
            if ctrl.learn and n[0] % 90 == 0 and len(ag.replay) >= ag.cfg.batch_size:
                ag.trainer.train_step()
        return f

    def ql():
        qcfg = QLearningConfig(seed=1, save_every=0, epsilon=0.2,
                               q_table_file=os.path.join(BL, 'qlearning', 'q.pkl'))
        ag = QLearningAgent(qcfg)
        ag.load()
        return RLGain(ag, learn=True)

    for name, mk, tick in [('v1 CAQL (online, as deployed)',
                            lambda: caql('caql_ref', False), ticker),
                           ('v1 CAQL (greedy, frozen)', lambda: caql('caql_ref', True), None),
                           ('v1 Q-learning (online, as deployed)', ql, None)]:
        full, m, c = sequential(mk, tick)
        cpu[name] = c
        for i in range(full.E):
            rows.append({'method': name, 'scenario': full.scenario_of_episode[i], 'episode': i,
                         **{k: float(v[i]) for k, v in m.items()}})
        print(f'{name:45s} done ({c:.1f} cpu s)', flush=True)

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, f'episodes_{a.part}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(a.out, f'eval_cpu_seconds_{a.part}.json'), 'w') as f:
    json.dump({'episodes_per_method': len(SCEN) * a.episodes, 'cpu_s': cpu,
               'note': 'batched methods run all episodes vectorised; v1 agents run one by one'},
              f, indent=2)
print('wrote', os.path.join(a.out, f'episodes_{a.part}.csv'))
