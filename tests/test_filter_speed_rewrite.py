"""The array version of mode="ngh_kf" against a plain loop over the regime pairs, and the
stationary law solved on the rank of F."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from awesometmc.classes.GSSParams import NGHMSMParams
from awesometmc.filter import GSSFilter, gss_filter


def _model(K, q, s, p, seed):
    """Random AB-constrained model whose blocks all differ from one regime to another."""
    g = np.random.default_rng(seed)
    W = []
    for _ in range(K):
        L = g.normal(size=(q + s, q + s)) / np.sqrt(q + s)
        W.append(L @ L.T + 0.3 * np.eye(q + s))
    return NGHMSMParams.from_free_blocks(
        K, q, s, g.dirichlet(np.ones(K), size=K),
        C_list=[0.5 * g.normal(size=(s, q)) for _ in range(K)],
        D_list=[0.3 * g.normal(size=(s, s)) for _ in range(K)],
        Sigma_U_list=[w[:q, :q] for w in W], Delta_list=[w[:q, q:] for w in W],
        Sigma_V_list=[w[q:, q:] for w in W], pi0=None,
        mu_z0_list=[np.zeros((q + s, 1))] * K, Sigma_z0_list=[np.eye(q + s)] * K,
        b_list=[g.normal(size=(q + s, 1)) for _ in range(K)],
        G_list=[g.normal(size=(q + s, p)) for _ in range(K)] if p else None,
    )  # fmt: skip


@pytest.mark.parametrize("K, q, s, p", [(2, 1, 1, 0), (3, 2, 2, 0), (4, 3, 2, 2)])
def test_steps_equal_a_loop_over_the_pairs(K, q, s, p):
    m = _model(K, q, s, p, seed=K)
    g = np.random.default_rng(0)
    ys, us = g.normal(size=(30, s, 1)), g.normal(size=(30, p, 1))
    f = GSSFilter(m, mode="ngh_kf")
    pi = None
    for n in range(30):
        res = f.step(ys[n], us[n] if p else None)
        if n >= 2:  # both lags of the input are there
            w, pred = np.zeros((K, K)), np.zeros((s, 1))
            for j in range(K):
                x = m.noise_cov.M(j) @ ys[n - 1] + m.b(j)[:q] - m.noise_cov.M(j) @ m.b(j)[q:]
                x = x + m.N(j) @ us[n - 2]
                for k in range(K):
                    C = m.f_matrix.C(k)
                    mean = C @ x + m.f_matrix.D(k) @ ys[n - 1] + m.b(k)[q:] + m.G(k)[q:] @ us[n - 1]
                    cov = C @ m.noise_cov.Gamma(j) @ C.T + m.noise_cov.Sigma_V(k)
                    w[j, k] = pi[j] * m.P[j, k]
                    pred += w[j, k] * mean
                    w[j, k] *= multivariate_normal.pdf(ys[n][:, 0], mean[:, 0], cov)
            post = w.sum(axis=0) / w.sum()
            x = [
                m.noise_cov.M(k) @ (ys[n] - m.b(k)[q:]) + m.b(k)[:q] + m.N(k) @ us[n - 1]
                for k in range(K)
            ]
            E = sum(post[k] * x[k] for k in range(K))
            E2 = sum(post[k] * (m.noise_cov.Gamma(k) + x[k] @ x[k].T) for k in range(K))
            np.testing.assert_allclose(res.pi, post, atol=1e-12)
            np.testing.assert_allclose(res.E_x, E, atol=1e-12)
            np.testing.assert_allclose(res.E_xx, E2, atol=1e-12)
            np.testing.assert_allclose(res.Var_x, E2 - E @ E.T, atol=1e-12)
            np.testing.assert_allclose(res.innovation, ys[n] - pred, atol=1e-12)
            assert res.log_lik == pytest.approx(np.log(w.sum()), abs=1e-12)
        pi = res.pi


@pytest.mark.parametrize("rank", [1, 2, 4])
def test_stationary_covariances_are_a_fixed_point(rank):
    K, d = 3, 4
    g = np.random.default_rng(rank)
    F = 0.3 * g.normal(size=(K, d, rank)) @ g.normal(size=(K, rank, d)) / rank
    F[0, :, 1:] = 0  # the ranks differ
    p_rev = g.dirichlet(np.ones(K), size=K).T
    SW = np.array([np.diag(g.uniform(0.5, 2, d)) for _ in range(K)])
    b = g.normal(size=(K, d))
    radius, mu, Sig = gss_filter._stationary_moments(p_rev, F, b, SW)
    assert radius < 1
    for k in range(K):
        bar = sum(p_rev[j, k] * mu[j] for j in range(K))
        np.testing.assert_allclose(mu[k], F[k] @ bar + b[k], atol=1e-12)
        S = sum(p_rev[j, k] * (Sig[j] + np.outer(mu[j] - bar, mu[j] - bar)) for j in range(K))
        np.testing.assert_allclose(Sig[k], F[k] @ S @ F[k].T + SW[k], atol=1e-12)


def test_large_state_does_not_enlarge_the_stationary_system(monkeypatch):
    """With q = 32 it had 2178 unknowns: 1.5 s to build the filter, now 1 ms."""
    sizes = []
    eigvals = np.linalg.eigvals
    monkeypatch.setattr(np.linalg, "eigvals", lambda A: sizes.append(len(A)) or eigvals(A))
    GSSFilter(_model(2, 32, 1, 0, seed=0), mode="ngh_kf")
    assert sizes == [2]  # K s^2
