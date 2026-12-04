#!/usr/bin/env python3
# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Detector CPU benchmark on rendered AprilTag sequences (OpenCV aruco, tag36h11).

Frames are rendered from simulator trajectories (camera servoing on the tag with
the trained policy), with a textured background, blur and sensor noise. Full-frame
search and ROI tracking are timed on the same frames, and corner error is measured
against the projected ground truth. Writes results/detector_benchmark.json.
"""
import json
import os
import time

import _path  # noqa: F401
import cv2
import numpy as np
from ra_avs.core.controller import ControllerConfig, RAAVSController, RAAVSParams
from ra_avs.core.detector import TagDetector
from ra_avs.core.geometry import project
from ra_avs.sim.env import VecIBVSEnv

cv2.setNumThreads(1)
rng = np.random.default_rng(0)
W, H = 640, 480
MARK = cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 0, 400)
BG = cv2.GaussianBlur(rng.integers(60, 200, (H, W), dtype=np.uint8), (0, 0), 6)


def render(corners):
    """Warp the tag (plus a white quiet zone) onto the background at the given corners."""
    img = BG.copy()
    src = np.float32([[0, 0], [399, 0], [399, 399], [0, 399]])
    Hm = cv2.getPerspectiveTransform(src, np.float32(corners))
    # white quiet zone: 1/8 of the tag side around it
    q = np.float32([[-50, -50], [449, -50], [449, 449], [-50, 449]])
    quiet = cv2.perspectiveTransform(q[None], Hm)[0]
    cv2.fillConvexPoly(img, quiet.astype(np.int32), 245, lineType=cv2.LINE_AA)
    warped = cv2.warpPerspective(MARK, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(MARK, 255), Hm, (W, H), flags=cv2.INTER_NEAREST)
    img = np.where(mask > 0, warped, img)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    noise = rng.normal(0, 3.0, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def sequences(n_eps=4):
    p = RAAVSParams.from_raw(np.load(os.path.join(_path.MODELS, 'ra_avs_balanced.npz'))['raw'])
    env = VecIBVSEnv(['circle', 'ship'], n_eps // 2, seed=4242)
    frames = [[] for _ in range(env.B)]
    ctrl = RAAVSController(p, ControllerConfig(use_skip=False))
    obs = env.reset()
    ctrl.reset(env.B)
    while not env.done:
        gt = project(env._points_cam(), env.cam)[:, :4]
        for b in range(env.B):
            if env.alive[b]:
                frames[b].append(gt[b])
        v, _ = ctrl.act(obs)
        obs = env.step(v)
    return frames


def run(det, imgs, gts):
    det.reset()
    t, err, miss = [], [], 0
    for img, gt in zip(imgs, gts):
        t0 = time.perf_counter()
        c, _ = det.detect(img)
        t.append(time.perf_counter() - t0)
        if c is None:
            miss += 1
        else:
            err.append(np.abs(c - gt).max())
    t = np.array(t) * 1e3
    return {'median_ms': float(np.median(t)), 'mean_ms': float(t.mean()),
            'p95_ms': float(np.percentile(t, 95)), 'detection_rate': 1 - miss / len(imgs),
            'corner_err_px_median': float(np.median(err)), 'corner_err_px_p95':
            float(np.percentile(err, 95)), 'frames': len(imgs)}


seqs = sequences()
imgs, gts = [], []
for s in seqs:
    for gt in s:
        imgs.append(render(gt))
        gts.append(gt)
out = {'opencv': cv2.__version__, 'threads': 1,
       'full_frame': run(TagDetector(use_roi=False), imgs, gts),
       'roi_tracking': run(TagDetector(use_roi=True), imgs, gts)}
out['speedup_median'] = out['full_frame']['median_ms'] / out['roi_tracking']['median_ms']
cv2.imwrite(os.path.join(_path.ROOT, 'results', 'figures', 'rendered_frame_example.png'), imgs[10])
with open(os.path.join(_path.ROOT, 'results', 'detector_benchmark.json'), 'w') as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
