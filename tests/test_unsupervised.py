#!/usr/bin/env python3
"""
tests/test_unsupervised.py
==========================
Guards for the Y-only exact EM on the ``{C≡0}`` family
(``awesometmc/learning/unsupervised.py``), following the P5 validation protocol:

- T1: the E-step posteriors equal the exact Kᴺ path-enumeration posteriors;
- T2: the EM iterates are identical when the E-step is swapped for the exact
  enumeration one — this EM *is* the exact EM;
- T3: the conditional likelihood log p(y_{2:N} | y_1) never decreases, short
  records and random starts included;
- T4: the state block is a strict nuisance (Y-likelihood flat in it);
- recovery of contrasted chain parameters from a long record.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from awesometmc.classes.GSSParams import GSSParams
from awesometmc.classes.GSSSimulator import GSSSimulator
from awesometmc.experiments.cns_exactness import _params
from awesometmc.experiments.reference_filters import imm_filter
from awesometmc.experiments.reference_smoothers import exact_mixture_smoother
from awesometmc.experiments.smoothing_exactness import _em_loglik
from awesometmc.filter.gss_smoother import chain_log_likelihood
from awesometmc.learning.unsupervised import (
    _estep,
    _mstep,
    c0_chain_to_gss,
    fit_em_c0,
)

TRUE_P = np.array([[0.9, 0.1], [0.1, 0.9]])
TRUE_D = [np.array([[0.3]]), np.array([[0.7]])]
TRUE_BY = [np.array([[0.1]]), np.array([[-0.2]])]
TRUE_SV = [np.array([[0.20]]), np.array([[0.60]])]
TRUE = (TRUE_P, TRUE_D, TRUE_BY, TRUE_SV)

# perturbed EM start (same shape, wrong values)
START = (
    np.array([[0.65, 0.35], [0.35, 0.65]]),
    [np.array([[0.5]]), np.array([[0.5]])],
    [np.array([[0.0]]), np.array([[0.0]])],
    [np.array([[0.35]]), np.array([[0.35]])],
)


def _data(params, N, seed):
    ys = []
    for _, _r, _x, y in GSSSimulator(params, N=N, seed=seed):
        ys.append(np.asarray(y, dtype=float).ravel())
    return np.array(ys)


OMEGA = np.array([0.3, 0.7])


def _given_y1(theta, omega):
    """The chain with p(r_1 | y_1) = omega: same law of Y_1 in every regime."""
    g = c0_chain_to_gss(*theta)
    return GSSParams(
        K=g.K, q=g.q, s=g.s, P=g.P, f_matrix=g.f_matrix, noise_cov=g.noise_cov, pi0=omega,
        mu_z0_list=[np.zeros((g.q + g.s, 1))] * g.K, Sigma_z0_list=[np.eye(g.q + g.s)] * g.K,
        b_list=[g.b(k) for k in range(g.K)],
    )  # fmt: skip


def _exact_estep(theta, omega, ys_):
    """E-step by Kᴺ path enumeration, via the reference smoother."""
    _, _, pi, pi_pair = exact_mixture_smoother(_given_y1(theta, omega), ys_)
    return pi, pi_pair


def test_estep_posteriors_match_exact():
    gss = c0_chain_to_gss(*TRUE)
    for seed in (100, 101, 102):
        ys = _data(gss, 10, seed)
        gamma, xi, ll = _estep(ys.reshape(-1, 1), OMEGA, *TRUE)
        pi_ex, pair_ex = _exact_estep(TRUE, OMEGA, ys)
        assert np.max(np.abs(gamma - pi_ex)) < 1e-9
        assert np.max(np.abs(xi - pair_ex)) < 1e-9
        # and the E-step likelihood is log p(y_{1:N}) - log p(y_1)
        full = chain_log_likelihood(_given_y1(TRUE, OMEGA), ys, kernel="c0")
        assert abs(ll - (full - norm.logpdf(ys[0].item()))) < 1e-8


def test_em_iterates_match_exact_estep():
    """T2 — swap the O(N K²) E-step for the exact Kᴺ one: identical EM."""
    gss = c0_chain_to_gss(*TRUE)
    ys = _data(gss, 10, seed=100)
    ys_ = ys.reshape(-1, 1)
    th_fast, th_exact = START, START
    om_fast = om_exact = OMEGA
    for _ in range(4):
        g_f, x_f, _ = _estep(ys_, om_fast, *th_fast)
        om_fast, th_fast = g_f[0], _mstep(ys_, g_f, x_f, th_fast)
        g_e, x_e = _exact_estep(th_exact, om_exact, ys)
        om_exact, th_exact = g_e[0], _mstep(ys_, g_e, x_e, th_exact)
        assert np.max(np.abs(om_fast - om_exact)) < 1e-9
        gap = max(
            float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
            for pa, pb in zip(th_fast, th_exact)
            for a, b in zip(np.atleast_1d(pa), np.atleast_1d(pb))
        )
        assert gap < 1e-9


def test_loglik_monotone():
    gss = c0_chain_to_gss(*TRUE)
    ys = _data(gss, 300, seed=7)
    res = fit_em_c0(ys, K=2, theta0=START, max_iter=25, tol=0.0)
    assert len(res.log_liks) == 25
    assert np.min(np.diff(res.log_liks)) > -1e-8


def test_loglik_monotone_on_short_records_and_random_starts():
    """With the stationary initial law log L fell from -11.868 to -55.945 in one
    iteration on the record (N = 10, seed 4) started at START."""
    gss = c0_chain_to_gss(*TRUE)
    rng = np.random.default_rng(0)
    for N in (10, 20, 50):
        for seed in range(15):
            ys = _data(gss, N, seed)
            p = rng.uniform(0.05, 0.95, (2, 1))
            rand = (
                np.hstack([p, 1 - p]),
                list(rng.uniform(-0.9, 1.1, (2, 1, 1))),
                list(rng.normal(0, 1, (2, 1, 1))),
                list(rng.uniform(0.1, 1, (2, 1, 1))),
            )
            for start in (START, rand):
                ll = np.array(_em_loglik("free", ys, start, 20)[0])
                assert np.min(np.diff(ll) / (1 + np.abs(ll[1:]))) > -1e-9


def test_state_block_is_nuisance():
    """T4 — models sharing the chain (P, D, b^Y, Σ_V) but with different state
    blocks have identical Y-evidence (here via the exact-on-C≡0 IMM)."""
    models = [
        _params(
            A=list(A),
            B=[0.10, 0.10],
            C=[0.0, 0.0],
            D=[0.3, 0.7],
            SU=[0.40, 0.35],
            Dt=[0.15, -0.20],
            SV=[0.20, 0.60],
            p_switch=0.10,
        )
        for A in [(0.7, 0.4), (0.2, -0.3), (0.0, 0.0)]
    ]
    ys = _data(models[0], 30, seed=11)  # one record, scored under all three
    lls = [(imm_filter(p, ys)[3], chain_log_likelihood(p, ys, kernel="c0")) for p in models]
    full = [a for a, _ in lls]
    chain = [b for _, b in lls]
    assert np.ptp(full) < 1e-8  # flat in the state block
    assert max(abs(a - b) for a, b in lls) < 1e-8  # chain ll IS the evidence
    assert np.ptp(chain) < 1e-8


def test_recovery_from_long_record():
    gss = c0_chain_to_gss(*TRUE)
    ys = _data(gss, 1500, seed=42)
    res = fit_em_c0(ys, K=2, max_iter=100, tol=1e-4, seed=0)
    order = np.argsort([d.item() for d in res.D])  # label matching by D
    D_hat = np.array([res.D[k].item() for k in order])
    b_hat = np.array([res.bY[k].item() for k in order])
    SV_hat = np.array([res.SV[k].item() for k in order])
    P_hat = res.P[np.ix_(order, order)]
    assert np.max(np.abs(D_hat - [0.3, 0.7])) < 0.1
    assert np.max(np.abs(b_hat - [0.1, -0.2])) < 0.1
    assert np.max(np.abs(SV_hat - [0.20, 0.60])) < 0.15
    assert np.min(np.diag(P_hat)) > 0.85
    assert res.converged


def test_result_contract():
    gss = c0_chain_to_gss(*TRUE)
    ys = _data(gss, 120, seed=5)
    res = fit_em_c0(ys, K=2, theta0=START, max_iter=10, tol=1e-8)
    assert res.P.shape == (2, 2)
    assert np.allclose(res.P.sum(axis=1), 1.0)
    assert res.params.K == 2 and res.params.s == 1
    assert all(float(v) > 0 for v in np.ravel(res.SV))
    assert len(res.log_liks) == res.n_iter
    assert np.isclose(res.omega.sum(), 1.0) and np.all(res.omega >= 0)
    # one more E-step from the result continues the likelihood sequence
    _, _, ll = _estep(ys.reshape(-1, 1), res.omega, res.P, res.D, res.bY, res.SV)
    assert ll >= res.log_liks[-1] - 1e-9
