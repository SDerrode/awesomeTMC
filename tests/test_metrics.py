"""Diagnostics of experiments/metrics.py on broken input: they must report
NaN or inf, never their best-case value (1.0 p-value, NEES 0 or 1)."""

from __future__ import annotations

import numpy as np
import pytest

from awesometmc.experiments.metrics import compute_jarque_bera, compute_nees


def test_jarque_bera_untestable_input_is_nan():
    assert np.isnan(compute_jarque_bera(np.full((50, 1), np.nan)))
    assert np.isnan(compute_jarque_bera(np.ones((5, 1))))  # N < 8
    rng = np.random.default_rng(0)
    assert 0.0 <= compute_jarque_bera(rng.normal(size=(500, 2))) <= 1.0


def test_nees_flags_broken_steps():
    errors = np.ones((3, 1))
    var = np.ones((3, 1, 1))
    assert compute_nees(errors, var) == pytest.approx(1.0)
    var_zero = var.copy()
    var_zero[1] = 0.0  # error outside the range of a singular covariance
    assert compute_nees(errors, var_zero) == np.inf
    err_nan = errors.copy()
    err_nan[2] = np.nan
    assert np.isnan(compute_nees(err_nan, var))


def test_ljung_box_untestable_input_is_nan():
    pytest.importorskip("statsmodels")
    from awesometmc.experiments.metrics import compute_ljung_box

    assert np.isnan(compute_ljung_box(np.full((100, 1), np.nan), lags=5))
