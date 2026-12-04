#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Train the RA-AVS policy with evolution strategies (CPU only).

    python3 scripts/train.py --tag balanced --beta 0.3   # -> models/ra_avs_balanced.npz
    python3 scripts/train.py --tag accuracy --beta 0.0   # -> models/ra_avs_accuracy.npz
    python3 scripts/train.py --generations 5 # smoke test
"""
import argparse
import csv
import json
import os
import platform

import _path  # noqa: F401
import numpy as np
from ra_avs.core.controller import RAAVSParams
from ra_avs.learn.es import ESConfig, train_es

ap = argparse.ArgumentParser()
ap.add_argument('--generations', type=int, default=ESConfig.generations)
ap.add_argument('--beta', type=float, default=ESConfig.beta_compute,
                help='cost per processed frame (0 = accuracy only)')
ap.add_argument('--tag', default='balanced', help='model / log name suffix')
ap.add_argument('--models', default=_path.MODELS)
ap.add_argument('--results', default=os.path.join(_path.ROOT, 'results'))
a = ap.parse_args()
out = os.path.join(a.models, f'ra_avs_{a.tag}.npz')

res = train_es(ESConfig(generations=a.generations, beta_compute=a.beta))
p = RAAVSParams.from_raw(res['x_best'])
os.makedirs(a.models, exist_ok=True)
np.savez(out, raw=res['x_best'], **{k: np.asarray(v) for k, v in p.to_dict().items()})
os.makedirs(a.results, exist_ok=True)
with open(os.path.join(a.results, f'train_log_{a.tag}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res['history'][0]))
    w.writeheader()
    w.writerows(res['history'])
summary = {'tag': a.tag, 'beta_compute': a.beta, 'generations': a.generations,
           'params': p.to_dict(), 'raw': res['x_best'].tolist(),
           'val_cost_best': res['val_cost_best'], 'best_generation': res['best_generation'],
           'train_cpu_s': res['cpu_s'], 'train_wall_s': res['wall_s'],
           'train_env_steps': res['env_steps'], 'n_params': int(res['x_best'].size),
           'machine': f'{platform.processor() or platform.machine()}, {os.cpu_count()} cpu',
           'numpy': np.__version__}
with open(os.path.join(a.results, f'train_summary_{a.tag}.json'), 'w') as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
