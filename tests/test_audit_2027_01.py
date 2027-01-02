"""Regressions found by the 2027-01 audit: units, explosive regimes, inputs in the
smoothers, maximum likelihood under AB, and the classification of a model."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from awesometmc.classes.FMatrix import FMatrix
from awesometmc.classes.GSSParams import GSSParams
from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance
from awesometmc.experiments.reference_filters import exact_mixture_filter, with_stationary_init
from awesometmc.filter import (
    GSSFilter,
    constant_gain_smoother,
    lag1_constant_gain_smoother,
    regime_smoother,
    reweight_smoother,
)
from awesometmc.learning.semi_supervised import _em_run
from awesometmc.learning.supervised import _fit_regime
from awesometmc.utils.ab_constraint import validate_ngh_msm
from awesometmc.utils.exactness import (
    ab_residual_max,
    exactness_domains,
    gpb2_domain_residual,
)

P = np.array([[0.9, 0.1], [0.2, 0.8]])


def _model(
    C=(0.4, 0.3), D=(0.5, -0.3), Dt=(0.5, 0.3), A=None, B=None, scale=(1.0, 1.0), G=None, servo=False
):  # fmt: skip
    """K=2, q=s=1, Σ_U=Σ_V=1, AB unless A / B are given, with X and Y in units 1/scale."""
    cx, cy = scale
    A = [Dt[k] * C[k] for k in range(2)] if A is None else A
    B = [Dt[k] * D[k] for k in range(2)] if B is None else B
    m = lambda v: np.array([[float(v)]])  # noqa: E731
    U = np.diag([cx, cy])
    S0 = [np.array([[1.0, d], [d, 1.0]]) for d in Dt] if servo else [np.eye(2)] * 2
    b = [np.array([[0.2], [0.1]]), np.array([[-0.1], [0.3]])]
    # slaved initial law X = M Y + c + e, c = b_X - M b_Y
    mu = [np.array([[b[k][0, 0] - Dt[k] * b[k][1, 0]], [0.0]]) for k in range(2)]
    return GSSParams(
        K=2, q=1, s=1, P=P, pi0=None,
        f_matrix=FMatrix(
            K=2, q=1, s=1, A_list=[m(a) for a in A], B_list=[m(v * cx / cy) for v in B],
            C_list=[m(v * cy / cx) for v in C], D_list=[m(v) for v in D],
        ),
        noise_cov=GSSNoiseCovariance(
            K=2, q=1, s=1, Sigma_U_list=[m(cx**2)] * 2, Delta_list=[m(v * cx * cy) for v in Dt],
            Sigma_V_list=[m(cy**2)] * 2,
        ),
        mu_z0_list=[U @ v for v in mu] if servo else [np.zeros((2, 1))] * 2,
        Sigma_z0_list=[U @ S @ U for S in S0],
        b_list=[U @ v for v in b],
        G_list=G,
    )  # fmt: skip


def _worst(params, ys, scale_x=1.0):
    """Largest errors of ngh_kf on E[X] (in units of the noise) and on p(r | y)."""
    f = GSSFilter(params, mode="ngh_kf")
    res = [f.step(y) for y in ys]
    E, _, pi = exact_mixture_filter(params, ys)[:3]
    e = np.abs(np.vstack([r.E_x.ravel() for r in res]) - np.reshape(E, (len(ys), -1))).max()
    return e / scale_x, np.abs(np.vstack([r.pi for r in res]) - pi).max()


# --- constant-gain filter ---------------------------------------------------
@pytest.mark.parametrize("scale", [(1e-5, 1e-5), (1e-7, 1e-7), (1.0, 1e-6), (1e6, 1.0)])
def test_ngh_kf_does_not_depend_on_the_units(scale):
    p = with_stationary_init(_model(scale=scale))
    ys = np.random.default_rng(0).normal(0, 1.3, (8, 1)) * scale[1]
    e, pi = _worst(p, ys, scale[0])
    assert e < 1e-9 and pi < 1e-9


@pytest.mark.parametrize("servo", [True, False])  # False: any initial law, not X = M Y + c + e
@pytest.mark.parametrize("d", [1.2, 1.5])
def test_ngh_kf_explosive_regime_on_a_plain_gssparams(d, servo):
    p = _model(D=(0.5, d), servo=servo)
    assert type(p) is GSSParams
    logging.disable(logging.WARNING)
    try:
        e, pi = _worst(p, np.random.default_rng(1).normal(0, 2, (8, 1)))
    finally:
        logging.disable(logging.NOTSET)
    assert e < 1e-10 and pi < 1e-10


# --- smoothers --------------------------------------------------------------
@pytest.mark.parametrize(
    "smoother",
    [regime_smoother, reweight_smoother, constant_gain_smoother, lag1_constant_gain_smoother],
)
def test_smoothers_reject_exogenous_inputs(smoother):
    p = _model(G=[np.ones((2, 1))] * 2)
    with pytest.raises(ValueError, match="exogenous"):
        smoother(p, np.zeros((5, 1)))


# --- learning under AB ------------------------------------------------------
def _ab_data(mean, n=500, seed=0):
    rng = np.random.default_rng(seed)
    C, D, M = 0.3, 0.5, 0.6
    Z = np.zeros((n + 1, 2))
    Z[0] = mean
    for t in range(n):
        y = (1 - C - D) * mean + C * Z[t, 0] + D * Z[t, 1] + rng.normal()
        Z[t + 1] = mean + M * (y - mean) + 0.8 * rng.normal(), y
    return Z


def _log_lik(fit, Z):
    A, B, C, D, SU, Dt, SV, b = fit
    res = Z[1:] - Z[:-1] @ np.block([[A, B], [C, D]]).T - b.ravel()
    return multivariate_normal([0, 0], np.block([[SU, Dt], [Dt.T, SV]])).logpdf(res).sum(), res


@pytest.mark.parametrize("delta_zero", [False, True])
@pytest.mark.parametrize("mean", [0.0, 120.0])
def test_supervised_ab_fit_is_the_constrained_maximum(mean, delta_zero):
    Z = _ab_data(mean)
    fit = _fit_regime(Z[:-1], Z[1:], 1, 1, "ab", delta_zero)
    best, res = _log_lik(fit, Z)
    assert np.abs(res.mean(axis=0)).max() < 1e-8  # the intercept matches the A, B returned
    _, _, C, D, SU, Dt, SV, b = (float(np.ravel(v)[0]) for v in fit)
    th = np.array([C, D, Dt / SV, SU - Dt**2 / SV, SV, *fit[7].ravel()])

    def ll(t):  # (C, D, M, Σ_e, Σ_V, b): every AB model near the fit
        c, d, m, se, sv = t[:5]
        blocks = [m * c, m * d, c, d, se + m * m * sv, m * sv, sv]
        return _log_lik([np.array([[v]]) for v in blocks] + [t[5:].reshape(2, 1)], Z)[0]

    assert abs(ll(th) - best) < 1e-6
    for i in range(len(th)):
        if delta_zero and i == 2:
            continue
        for h in (1e-3, -1e-3):
            t = th.copy()
            t[i] += h
            assert ll(t) < best


@pytest.mark.parametrize("each_iter", [False, True])
def test_semi_supervised_ab_fit_on_data_with_a_mean(each_iter):
    Z = _ab_data(120.0)
    params, info = _em_run(
        Z, K=1, q=1, s=1, init_seed=0, constraint="ab", delta_zero=False, max_iter=5, tol=1e-8,
        verbose=False, constraint_each_iter=each_iter,
    )  # fmt: skip
    ref = _fit_regime(Z[:-1], Z[1:], 1, 1, "ab", False)
    keys = ("A", "B", "C", "D", "Sigma_U", "Delta", "Sigma_V", "b")
    for key, val in zip(keys, ref):
        np.testing.assert_allclose(params[f"{key}_list"][0], val, rtol=1e-7)


def test_constrained_em_is_monotone():
    p = _model(D=(0.5, -0.6))
    from awesometmc.classes.GSSSimulator import GSSSimulator

    Z = np.vstack([np.r_[x.ravel(), y.ravel()] for _, _, x, y in GSSSimulator(p, N=400, seed=4)])
    _, info = _em_run(
        Z + 50.0, K=2, q=1, s=1, init_seed=0, constraint="ab", delta_zero=False, max_iter=60,
        tol=1e-10, verbose=False, constraint_each_iter=True,
    )  # fmt: skip
    assert len(info["log_lik_history"]) > 5
    assert np.diff(info["log_lik_history"]).min() >= -1e-7


# --- classification ---------------------------------------------------------
@pytest.mark.parametrize("eps", [1e-12, 1e-9, 1e-7])
def test_constant_gain_domain_is_inside_the_gpb2_domain(eps):
    ab = _model()
    A = [ab.f_matrix.A(k).item() * (1 + eps) for k in range(2)]
    d = exactness_domains(_model(A=A))
    assert d["constant_gain"] and d["gpb2"]


@pytest.mark.parametrize("scale", [(1.0, 1.0), (1e-6, 1.0), (1.0, 1e-6)])
@pytest.mark.parametrize(
    "kw",
    [
        dict(Dt=(0.0, 0.0), A=(1e-15, 0.0)),
        dict(Dt=(0.0, 0.0), B=(1e-15, 0.0)),
        dict(D=(0.0, 0.0), B=(0.0, 1e-15)),
    ],
)
def test_round_off_block_stays_in_the_family(kw, scale):
    p = _model(**kw, scale=scale)
    assert ab_residual_max(p)[0] < 1e-10
    assert gpb2_domain_residual(p) < 1e-10
    assert validate_ngh_msm(p) == []


@pytest.mark.parametrize("scale", [(1.0, 1.0), (1e-6, 1.0), (1.0, 1e-6)])
def test_small_but_real_violation_is_still_rejected(scale):
    for kw in (dict(A=(1e-6, 0.0)), dict(B=(1e-6, 0.0))):
        p = _model(Dt=(0.0, 0.0), **kw, scale=scale)
        assert ab_residual_max(p)[0] > 1e-3
        assert not exactness_domains(p)["constant_gain"]


def test_round_off_channel_is_on_the_gpb2_domain():
    p = _model(C=(1e-16, 0.0), A=(0.8, 0.6), B=(0.1, 0.2))
    assert gpb2_domain_residual(p) < 1e-10
    assert exactness_domains(p)["imm"] and exactness_domains(p)["gpb2"]


def test_check_model_recognises_a_general_cgomsm1():
    from awesometmc.cli import check_model

    rep = check_model(_model(C=(0.0, 0.0), A=(0.8, 0.6), B=(0.1, 0.2)))
    assert rep["family"] == "CGOMSM1 (C = 0)"
    assert rep["exact_filter_available"] and not rep["ab_constraint"]
    rep = check_model(_model(A=(0.8, 0.6), B=(0.1, 0.2)))  # on no domain
    assert rep["family"] == "not AB-constrained" and not rep["exact_filter_available"]
