"""Synthetic tests for calibrate_forecast coverage math."""

import numpy as np
import pytest

from calibrate_forecast import coverage, forecast_mahalanobis, sigma_for_coverage


def test_coverage_and_sigma90():
    # d2 values 0..99: sigma=sqrt(50) covers d2<=50, i.e. 51 of 100
    d2 = np.arange(100, dtype=float)
    assert coverage(d2, np.sqrt(50)) == pytest.approx(0.51)
    # 90th percentile of 0..99 is 89.1 -> sigma90 = sqrt(89.1), covers ~90%
    s = sigma_for_coverage(d2, 0.90)
    assert s == pytest.approx(np.sqrt(89.1))
    assert coverage(d2, s) == pytest.approx(0.90, abs=0.01)


def test_mahalanobis_constant_velocity_track():
    # Perfect constant-velocity motion, static camera: forecast error ~0,
    # so every outcome is inside even a tiny ellipse.
    n, fps = 120, 30.0
    pos = np.column_stack([np.arange(n) * 2.0, np.full(n, 100.0)])
    ids = np.ones(n, dtype=int)
    motion = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (n, 1, 1))
    d2 = forecast_mahalanobis(pos, ids, motion, fps, [0.5, 1.0], q=1.0, r=2.0)
    assert len(d2[0.5]) > 50
    assert coverage(d2[1.0], 0.62) == 1.0
    assert np.median(d2[1.0]) < 0.62 ** 2


def test_mahalanobis_identity_change_resets():
    # Identity changes halfway: forecasts must not cross the change.
    n, fps = 60, 30.0
    pos = np.column_stack([np.arange(n) * 2.0, np.zeros(n)])
    ids = np.array([1] * 30 + [2] * 30)
    motion = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (n, 1, 1))
    d2 = forecast_mahalanobis(pos, ids, motion, fps, [1.0])
    # 30-frame horizon: no forecast can land in the other identity's span
    assert len(d2[1.0]) == 0
