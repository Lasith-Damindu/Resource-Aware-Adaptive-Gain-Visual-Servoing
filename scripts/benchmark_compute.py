#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Per-step compute and memory of every controller for ONE robot (batch size 1).

Each method runs in a fresh subprocess (so imports and peak memory are its own):
3 'circle' episodes x 300 steps. Reported per control step:
  * act_us      wall time of controller.act() (median and p95)
  * cpu_us      process CPU time per step including all threads and, for the v1
                agents, their online training updates (v1 cadence: 1 update / 90 steps)
  * rss_mb      peak resident memory of the process
Writes results/compute_benchmark.json.
"""
import json
import os
import resource
import subprocess
import sys
import time

import _path  # noqa: F401

METHODS = ['RA-AVS balanced', 'RA-AVS accuracy', 'Fixed gain', 'Adaptive exp. gain',
           'v1 CAQL (online, as deployed)', 'v1 CAQL (greedy, frozen)',
           'v1 Q-learning (online, as deployed)']


def child(name):
    import numpy as np
    from ra_avs.sim.env import VecIBVSEnv
    M, BL = _path.MODELS, _path.BASELINES
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    train_step = None
    if name.startswith('RA-AVS'):
        from ra_avs.core.controller import RAAVSController, RAAVSParams
        tag = name.split()[1]
        raw = np.load(os.path.join(M, f'ra_avs_{tag}.npz'))['raw']
        ctrl = RAAVSController(RAAVSParams.from_raw(raw))
        n_params = 10
    elif name == 'Fixed gain':
        from ra_avs.baselines.controllers import FixedGain
        ctrl, n_params = FixedGain(5.0), 1
    elif name.startswith('Adaptive'):
        from ra_avs.baselines.controllers import AdaptiveGainExp
        ctrl, n_params = AdaptiveGainExp(32, 16, 5), 3
    elif 'CAQL' in name:
        from ra_avs.baselines.controllers import RLGain
        from ra_avs.baselines.v1.caql_agent import CAQLAgent, CAQLConfig
        greedy = 'greedy' in name
        d = 'caql_ref'
        cfg = CAQLConfig(seed=1, model_dir=os.path.join(BL, d), device='cpu')
        ag = CAQLAgent(cfg, start_training=False)
        ag.load()
        r = np.load(os.path.join(cfg.model_dir, 'replay.npz'))
        for t in zip(r['s'], r['a'], r['r'], r['sn'], r['d']):
            ag.replay.push(*t)
        ctrl = RLGain(ag, learn=not greedy)
        n_params = sum(p.numel() for p in ag.qnet.parameters())
        if not greedy:
            train_step = ag.trainer.train_step
    else:
        from ra_avs.baselines.controllers import RLGain
        from ra_avs.baselines.v1.qlearning_agent import QLearningAgent, QLearningConfig
        ag = QLearningAgent(QLearningConfig(seed=1, save_every=0, q_table_file=os.path.join(
            BL, 'qlearning', 'q.pkl')))
        ag.load()
        ctrl = RLGain(ag)
        n_params = len(ag.Q) * len(ag.gains)
    rss_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    env = VecIBVSEnv(['circle'], 3, seed=77, paired=True)
    times, cpu, steps = [], 0.0, 0
    for i in range(env.E):
        sub = env.subset(i)
        obs = sub.reset()
        ctrl.reset(1)
        while not sub.done:
            c0, t0 = time.process_time(), time.perf_counter()
            v, p = ctrl.act(obs)
            steps += 1
            if train_step is not None and steps % 90 == 0:
                train_step()
            times.append(time.perf_counter() - t0)
            cpu += time.process_time() - c0
            obs = sub.step(v, p)
    times = np.array(times[30:]) * 1e6
    return {'method': name, 'act_us_median': float(np.median(times)),
            'act_us_p95': float(np.percentile(times, 95)), 'cpu_us_per_step': cpu / steps * 1e6,
            'rss_mb_peak': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            'rss_mb_after_import': rss_loaded / 1024, 'rss_mb_baseline': rss_before / 1024,
            'n_params': int(n_params), 'steps': steps}


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--child':
        print(json.dumps(child(sys.argv[2])))
        sys.exit(0)
    out = []
    for m in METHODS:
        r = subprocess.run([sys.executable, __file__, '--child', m], capture_output=True,
                           text=True)
        if r.returncode:
            print(r.stderr)
            sys.exit(1)
        out.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(out[-1], flush=True)
    import platform
    with open(os.path.join(_path.ROOT, 'results', 'compute_benchmark.json'), 'w') as f:
        json.dump({'machine': f'{platform.machine()}, {os.cpu_count()} cpu', 'python':
                   platform.python_version(), 'results': out}, f, indent=2)
