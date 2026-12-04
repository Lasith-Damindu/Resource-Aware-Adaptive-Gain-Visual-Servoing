# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
import os

import numpy as np
import pytest
from ra_avs.core.controller import ControllerConfig, RAAVSController, RAAVSParams
from ra_avs.core.depth import fuse_depth, HoldDepth
from ra_avs.core.geometry import (Camera, desired_features, expm_so3, interaction_matrix,
                                  lstsq_twist, mean_side_px)
from ra_avs.sim.env import VecIBVSEnv
from ra_avs.sim.rollout import episode_metrics, rollout

CAM = Camera()
MODELS = os.path.join(os.path.dirname(__file__), '..', 'models')


def test_expm_so3_is_rotation():
    R = expm_so3(np.random.default_rng(0).normal(size=(50, 3)))
    np.testing.assert_allclose(R @ np.swapaxes(R, 1, 2), np.broadcast_to(np.eye(3), R.shape),
                               atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0)


def test_lstsq_matches_pinv_within_damping_bias():
    """The 1e-9 Tikhonov term biases ill-conditioned directions by < 0.2 % (relative)."""
    rng = np.random.default_rng(1)
    px = desired_features(CAM)[None] + rng.normal(0, 20, (8, 5, 2))
    L = interaction_matrix(px, np.full((8, 5), 1.1), CAM)
    e = rng.normal(0, 0.05, (8, 10))
    ref = np.einsum('bij,bj->bi', np.linalg.pinv(L), e)
    got = lstsq_twist(L, e)
    rel = np.linalg.norm(got - ref, axis=1) / np.linalg.norm(ref, axis=1)
    assert rel.max() < 2e-3
    assert np.abs(lstsq_twist(L, e, damping=0.0) - ref).max() < 1e-6 * np.abs(ref).max()


def test_depth_fusion_rejects_outliers_and_nans():
    px = desired_features(CAM)[None]                       # 40 px tag -> Z_size = 0.554 m
    z_true = CAM.fx * 0.04 / 40.0
    Zm = np.array([[z_true, 50.0, np.nan, 0.01, z_true * 1.02]])
    Z, conf = fuse_depth(px, Zm, CAM.fx, 0.04)
    assert np.all(np.abs(Z - z_true) < 0.025)
    assert conf[0] == pytest.approx(2 / 5)
    assert mean_side_px(px)[0] == pytest.approx(40.0)


def test_depth_fusion_all_invalid_uses_size():
    px = desired_features(CAM)[None]
    Z, conf = fuse_depth(px, np.full((1, 5), np.nan), CAM.fx, 0.04)
    np.testing.assert_allclose(Z, CAM.fx * 0.04 / 40.0)
    assert conf[0] == 0.0


def test_hold_depth():
    h = HoldDepth(1.0)
    h.reset(1)
    h(np.array([[2.0, 2.0, 2.0, 2.0, 2.0]]))
    Z, conf = h(np.array([[np.nan, 3.0, np.nan, 3.0, 3.0]]))
    np.testing.assert_allclose(Z, [[2.0, 3.0, 2.0, 3.0, 3.0]])
    assert conf[0] == pytest.approx(0.6)


def test_params_decode_bounds():
    for x in (np.full(10, -50.0), np.full(10, 50.0)):
        p = RAAVSParams.from_raw(x)
        assert 0 <= p.ff_gain <= 1.5 and 0 < p.est_alpha <= 1
        assert 0 <= p.skip_err_px <= 8 and 0 <= p.skip_speed_px <= 2


def test_population_params_equal_individual_runs():
    """A batch with per-row parameters gives the same result as separate runs."""
    rng = np.random.default_rng(2)
    X = rng.normal(0, 0.5, (2, 10))
    env = VecIBVSEnv(['circle'], 4, seed=5, copies=2)
    rollout(env, RAAVSController(RAAVSParams.from_raw(np.repeat(X, 4, axis=0))))
    for k in range(2):
        e1 = VecIBVSEnv(['circle'], 4, seed=5)
        rollout(e1, RAAVSController(RAAVSParams.from_raw(X[k])))
        np.testing.assert_allclose(env.err_px[4 * k:4 * k + 4], e1.err_px, equal_nan=True)


def _run(cfg, scen='circle', n=20):
    p = RAAVSParams.from_raw(np.load(os.path.join(MODELS, 'ra_avs_balanced.npz'))['raw'])
    env = VecIBVSEnv([scen], n, seed=99)
    rollout(env, RAAVSController(p, cfg))
    return episode_metrics(env)


@pytest.mark.skipif(not os.path.exists(os.path.join(MODELS, 'ra_avs_balanced.npz')),
                    reason='trained model not present')
def test_trained_policy_tracks_and_skips():
    full = _run(ControllerConfig())
    no_ff = _run(ControllerConfig(use_feedforward=False))
    no_skip = _run(ControllerConfig(use_skip=False))
    assert full['success'].all()
    assert np.nanmean(full['rmse_ss_px']) < np.nanmean(no_ff['rmse_ss_px'])
    assert full['processed_frac'].mean() < 0.9 and no_skip['processed_frac'].mean() == 1.0
