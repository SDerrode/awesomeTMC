"""The array versions of mode="ngh_kf" and of the constant-gain smoothers against a plain
loop over the regimes, and the stationary law solved on the rank of F."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from awesometmc.classes.FMatrix import FMatrix
from awesometmc.classes.GSSParams import GSSParams, NGHMSMParams
from awesometmc.experiments.study import ab_model_dim
from awesometmc.filter import (
    GSSFilter,
    constant_gain_smoother,
    gss_filter,
    lag1_constant_gain_smoother,
)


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


@pytest.mark.parametrize("dense_max", [500, 0])  # with the matrix, by Krylov iterations
@pytest.mark.parametrize("rank", [1, 2, 4])
def test_stationary_covariances_are_a_fixed_point(rank, dense_max, monkeypatch):
    monkeypatch.setattr(gss_filter, "DENSE_MAX", dense_max)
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


def _lag1_model(seed):
    """A = M C only: the B block is free, so that y_{n-1} enters the read-out."""
    m = _model(2, 2, 1, 0, seed)
    g = np.random.default_rng(seed)
    f, r = m.f_matrix, range(2)
    F = FMatrix(
        K=2, q=2, s=1, A_list=[f.A(k) for k in r], B_list=[g.normal(size=(2, 1)) for _ in r],
        C_list=[f.C(k) for k in r], D_list=[f.D(k) for k in r],
    )  # fmt: skip
    return GSSParams(2, 2, 1, m.P, F, m.noise_cov, None, [m.mu_z0(k) for k in r],
                     [m.Sigma_z0(k) for k in r], [m.b(k) for k in r])  # fmt: skip


@pytest.mark.parametrize(
    "smoother, model",
    [(constant_gain_smoother, _model(3, 2, 2, 0, 3)), (lag1_constant_gain_smoother, _lag1_model(5))],
)  # fmt: skip
def test_smoothers_equal_the_enumeration_of_the_regime_paths(smoother, model):
    """Joint Gaussian law of (X_1, Y_1, …, X_N, Y_N) for each of the K^N regime paths."""
    m, N, K, q, s = model, 4, model.K, model.q, model.s
    dz = q + s
    ys = np.random.default_rng(1).normal(size=(N, s))
    iy = np.array([n * dz + q + i for n in range(N) for i in range(s)])
    ix = np.array([[n * dz + i for i in range(q)] for n in range(N)])
    lw, means, covs, paths = [], [], [], list(itertools.product(range(K), repeat=N))
    pi0 = m.stationary_distribution()
    for path in paths:
        mu, S = np.zeros(N * dz), np.zeros((N * dz, N * dz))
        mu[:dz], S[:dz, :dz] = m.mu_z0(path[0]).ravel(), m.Sigma_z0(path[0])
        logp = np.log(pi0[path[0]])
        for n in range(1, N):
            k, a, c = path[n], slice((n - 1) * dz, n * dz), slice(n * dz, (n + 1) * dz)
            F = m.f_matrix.F(k)
            mu[c] = F @ mu[a] + m.b(k).ravel()
            S[c, : n * dz] = F @ S[a, : n * dz]
            S[: n * dz, c] = S[c, : n * dz].T
            S[c, c] = F @ S[a, a] @ F.T + m.noise_cov.Sigma_W(k)
            logp += np.log(m.P[path[n - 1], k])
        G = np.linalg.solve(S[np.ix_(iy, iy)], S[iy]).T
        lw.append(logp + multivariate_normal.logpdf(ys.ravel(), mu[iy], S[np.ix_(iy, iy)]))
        means.append(mu + G @ (ys.ravel() - mu[iy]))
        covs.append(S - G @ S[iy])
    log_lik = np.logaddexp.reduce(lw)
    w = np.exp(np.array(lw) - log_lik)
    E_x, Var_x, gamma, ll = smoother(m, ys)
    assert ll == pytest.approx(log_lik, abs=1e-10)
    for n in range(N):
        E = sum(wi * mi[ix[n]] for wi, mi in zip(w, means))
        V = sum(
            wi * (Ci[np.ix_(ix[n], ix[n])] + np.outer(mi[ix[n]] - E, mi[ix[n]] - E))
            for wi, mi, Ci in zip(w, means, covs)
        )
        np.testing.assert_allclose(E_x[n], E, atol=1e-10)
        np.testing.assert_allclose(Var_x[n], V, atol=1e-10)
        g = [sum(wi for wi, p in zip(w, paths) if p[n] == k) for k in range(K)]
        np.testing.assert_allclose(gamma[n], g, atol=1e-10)


def test_stationary_radius_without_the_matrix(monkeypatch):
    """Same radius by both routes, on a stable, an unstable and a zero operator."""
    g = np.random.default_rng(0)
    H = g.normal(size=(3, 3, 4, 4)) / 4
    p_rev = g.dirichlet(np.ones(3), size=3).T
    for scale in (0.5, 3.0, 0.0):
        ref, solve = gss_filter._second_moment_system(p_rev, scale * H)
        q = np.tile(np.eye(4), (3, 1, 1)).ravel()
        monkeypatch.setattr(gss_filter, "DENSE_MAX", 0)
        radius, krylov = gss_filter._second_moment_system(p_rev, scale * H)
        monkeypatch.undo()
        assert radius == pytest.approx(ref, abs=1e-12)
        if ref < 1:
            np.testing.assert_allclose(krylov(q), solve(q), rtol=1e-12, atol=1e-14)


def test_large_observation_is_built_without_the_matrix(monkeypatch):
    """q = s = 32: 2048 unknowns; the matrix took 1 s, and 130 s for q = s = 64."""
    monkeypatch.setattr(np.linalg, "eigvals", lambda A: pytest.fail("dense route"))
    assert GSSFilter(ab_model_dim(32), mode="ngh_kf")._stationary_ok
