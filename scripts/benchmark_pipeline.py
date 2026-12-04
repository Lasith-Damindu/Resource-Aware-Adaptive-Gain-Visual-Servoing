#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
End-to-end per-frame cost and accuracy with the real tag detector in the loop.

For each method, closed-loop episodes are run in the simulator, but the controller
sees corners found by OpenCV in a rendered 640x480 image (not simulated pixel noise).
CPU time per frame covers detection + control only (rendering excluded); frames that
an event-triggered controller skips run no detection. Writes results/pipeline_benchmark.json.
"""
import json
import os
import time

import _path  # noqa: F401
import cv2
import numpy as np
from ra_avs.baselines.controllers import FixedGain, RLGain
from ra_avs.core.controller import ControllerConfig, RAAVSController, RAAVSParams
from ra_avs.core.detector import TagDetector
from ra_avs.core.geometry import project
from ra_avs.sim.env import VecIBVSEnv

cv2.setNumThreads(1)
rng = np.random.default_rng(1)
MARK = cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 0, 400)
BG = cv2.GaussianBlur(rng.integers(60, 200, (480, 640), dtype=np.uint8), (0, 0), 6)
SRC = np.float32([[0, 0], [399, 0], [399, 399], [0, 399]])
QZ = np.float32([[[-50, -50], [449, -50], [449, 449], [-50, 449]]])


def render(c):
    Hm = cv2.getPerspectiveTransform(SRC, np.float32(c))
    img = BG.copy()
    cv2.fillConvexPoly(img, cv2.perspectiveTransform(QZ, Hm)[0].astype(np.int32), 245)
    w = cv2.warpPerspective(MARK, Hm, (640, 480))
    m = cv2.warpPerspective(np.full_like(MARK, 255), Hm, (640, 480), flags=cv2.INTER_NEAREST)
    img = cv2.GaussianBlur(np.where(m > 0, w, img), (3, 3), 0.8)
    return np.clip(img + rng.normal(0, 3.0, img.shape), 0, 255).astype(np.uint8)


def run(make_ctrl, use_roi, scen=('circle', 'ship'), eps=2):
    env = VecIBVSEnv(list(scen), eps, seed=31337, paired=True)
    ctrl, det = make_ctrl(), TagDetector(use_roi=use_roi)
    cpu, frames, det_calls, lost, err_ss = 0.0, 0, 0, 0, []
    for i in range(env.E):
        sub = env.subset(i)
        sub.reset()
        ctrl.reset(1)
        det.reset()
        hist = [None, None]                          # 1-frame latency, as in the simulator
        while not sub.done:
            P = sub._points_cam()
            gt = project(P, sub.cam)[0]
            img = render(gt[:4])
            Zm = sub._measure(P)[1]
            hist = hist[1:] + [(img, Zm)]
            img_d, Z_d = hist[0] if hist[0] is not None else hist[1]
            c0 = time.process_time()
            skip = getattr(ctrl, 'skip_left', np.zeros(1))[0] > 0
            obs = None
            if not skip:
                det_calls += 1
                corners, centre = det.detect(img_d)
                if corners is None:
                    lost += 1
                    corners, centre = gt[:4], gt[4]      # keep the loop alive; counted as lost
                obs = {'px': np.vstack([corners, centre])[None], 'depth': Z_d}
            v, p = ctrl.act(obs)
            cpu += time.process_time() - c0
            frames += 1
            sub.step(v, p)
        e = sub.err_px[0, 151:]
        ok = sub.fail_step[0] < 0
        err_ss.append(float(np.sqrt(np.nanmean(e ** 2))) if ok else np.nan)
    return {'cpu_us_per_frame': cpu / frames * 1e6, 'detector_calls_frac': det_calls / frames,
            'frames': frames, 'detection_failures': lost,
            'rmse_ss_px_mean': float(np.nanmean(err_ss)),
            'episodes_failed': int(np.isnan(err_ss).sum())}


P = RAAVSParams.from_raw(np.load(os.path.join(_path.MODELS, 'ra_avs_balanced.npz'))['raw'])
base = json.load(open(os.path.join(_path.ROOT, 'results', 'baselines_train.json')))
lam = float(base['fixed_gain']['best_lambda'])
methods = {
    'RA-AVS balanced (ROI detection, event-triggered)': (lambda: RAAVSController(P), True),
    'RA-AVS balanced, every frame, full-frame detection':
        (lambda: RAAVSController(P, ControllerConfig(use_skip=False)), False),
    f'Fixed gain lambda={lam:g}, full-frame detection': (lambda: FixedGain(lam), False),
    f'Fixed gain lambda={lam:g}, ROI detection': (lambda: FixedGain(lam), True),
}
try:
    from ra_avs.baselines.v1.caql_agent import CAQLAgent, CAQLConfig

    def v1():
        ag = CAQLAgent(CAQLConfig(seed=1, model_dir=os.path.join(_path.BASELINES, 'caql_ref'),
                                  device='cpu', noise_max=0.0, noise_min=0.0),
                       start_training=False)
        ag.load()
        d = np.load(os.path.join(_path.BASELINES, 'caql_ref', 'replay.npz'))
        for t in zip(d['s'], d['a'], d['r'], d['sn'], d['d']):
            ag.replay.push(*t)
        return RLGain(ag, learn=False)
    methods['v1 CAQL greedy, full-frame detection (v1 pipeline)'] = (v1, False)
except ImportError:
    pass

out = {}
for name, (mk, roi) in methods.items():
    out[name] = run(mk, roi)
    print(name, out[name], flush=True)
with open(os.path.join(_path.ROOT, 'results', 'pipeline_benchmark.json'), 'w') as f:
    json.dump({'opencv': cv2.__version__, 'episodes': 'circle x2 + ship x2, seed 31337',
               'results': out}, f, indent=2)
