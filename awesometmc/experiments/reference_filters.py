#!/usr/bin/env python3
"""
awesometmc/experiments/reference_filters.py
====================================
Reference / baseline filters used by the simulation study, for comparison
against the proposed fast exact filter (``GSSFilter`` mode ``ngh_kf``).

The observation model is exact: ``Y_n`` is the lower ``s`` block of the state
``Z_n = [X_n; Y_n]``, observed without noise. Each filter below conditions on
``Y_{1:n}`` via the degenerate measurement ``Y_n = H Z_n`` with ``H = [0, I_s]``
(no measurement noise), which is well posed because Σ_V(k) ≻ 0.

Filters
-------
exact_mixture_filter(params, ys)
    The **exact** Bayesian filter: a hypothesis tree over all Kᴺ regime
    histories (no pruning), each a conditional Kalman filter, recombined by
    posterior weight. Ground truth for short sequences (cost ~Kᴺ).
single_kalman_filter(params, ys)
    A pairwise (coupled) Kalman filter on the π-stationary-averaged model — the
    regime-blind "ignore the switching" baseline (a Kalman couple on Z=[X;Y]).
oracle_filter(params, rs, ys)
    A Kalman filter that switches with the *known* regime sequence ``rs`` — the
    best achievable X-estimate (regimes given). Lower bound on the error.
imm_filter(params, ys)
    Blom-Bar-Shalom Interacting Multiple Model — O(K) Kalman updates/step.
gpb2_filter(params, ys)
    Generalized Pseudo-Bayesian order 2 — O(K²) Kalman updates/step.
rbpf_filter(params, ys, n_particles, seed)
    Rao-Blackwellised particle filter — converges to the exact posterior.

The three approximate switching baselines (``imm_filter``, ``gpb2_filter``,
``rbpf_filter``) all return ``(E_x, Var_x, pi, log_lik)`` so they can be scored
uniformly against the exact filter (see issue #5).

Helpers
-------
stationary_moments(params) -> (mu_list, Sigma_list)
    Per-regime stationary mean/covariance E[Z|r=k], Var[Z|r=k] (the prior the
    exact-under-AB filter starts from).
with_stationary_init(params) -> GSSParams
    Copy of ``params`` whose μ_z0/Σ_z0 are the stationary moments, so the exact
    filter and ``ngh_kf`` share the same prior.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "exact_mixture_filter",
    "single_kalman_filter",
    "oracle_filter",
    "imm_bank",
    "gpb2_bank",
    "imm_filter",
    "gpb2_filter",
    "rbpf_filter",
    "stationary_moments",
    "with_stationary_init",
]


def _obs_matrix(q: int, s: int) -> np.ndarray:
    """H = [0_{s×q}, I_s] — selects Y from Z = [X; Y]."""
    return np.hstack([np.zeros((s, q)), np.eye(s)])


def _gauss_logpdf(nu: np.ndarray, S: np.ndarray) -> float:
    """log N(nu; 0, S) for a column vector nu and SPD S."""
    s = nu.shape[0]
    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0:
        S = S + 1e-12 * np.eye(s)
        sign, logdet = np.linalg.slogdet(S)
    quad = float((nu.T @ np.linalg.solve(S, nu)).item())
    return -0.5 * (s * np.log(2.0 * np.pi) + logdet + quad)


def _kalman_exact_y_update(
    z_pred: np.ndarray, P_pred: np.ndarray, y: np.ndarray, H: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """One exact-observation Kalman update; returns (z_post, P_post, log_lik)."""
    nu = y - H @ z_pred
    S = H @ P_pred @ H.T
    log_lik = _gauss_logpdf(nu, S)
    Kg = P_pred @ H.T @ np.linalg.inv(S)
    z_post = z_pred + Kg @ nu
    P_post = (np.eye(P_pred.shape[0]) - Kg @ H) @ P_pred
    return z_post, 0.5 * (P_post + P_post.T), log_lik


def _kalman_exact_y_update_batch(z_pred, P_pred, y, H):
    """:func:`_kalman_exact_y_update` on a stack (M, dim, 1) / (M, dim, dim):
    one batched Cholesky; per-item fallback if some S is singular."""
    nu = y - H @ z_pred
    S = H @ P_pred @ H.T
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        out = [_kalman_exact_y_update(z, P, y, H) for z, P in zip(z_pred, P_pred)]
        return (np.array([o[0] for o in out]), np.array([o[1] for o in out]),
                np.array([o[2] for o in out]))  # fmt: skip
    a = np.linalg.solve(L, nu)
    log_det = 2.0 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)
    log_lik = -0.5 * (S.shape[-1] * np.log(2.0 * np.pi) + log_det + (a * a).sum((-2, -1)))
    Kg = np.linalg.solve(S, H @ P_pred).swapaxes(-1, -2)  # P Hᵀ S⁻¹
    P_post = P_pred - Kg @ H @ P_pred
    return z_pred + Kg @ nu, 0.5 * (P_post + P_post.swapaxes(-1, -2)), log_lik


# ---------------------------------------------------------------------------
# Stationary moments and stationary-init params
# ---------------------------------------------------------------------------
def stationary_moments(params) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-regime stationary E[Z|r=k] and Var[Z|r=k] (fixed point of the
    time-reversed moment recursion used by ``GSSFilter``)."""
    import warnings

    from awesometmc.filter.gss_filter import GSSFilter

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        filt = GSSFilter(params, mode="ngh_kf")
    mu = [m.copy() for m in filt._mu_z]
    Sigma = [S.copy() for S in filt._Sigma]
    return mu, Sigma


def with_stationary_init(params):
    """Return a copy of ``params`` whose initial law is the stationary one."""
    from awesometmc.classes.GSSParams import GSSParams

    mu, Sigma = stationary_moments(params)
    K = params.K
    G_list = [params.G(k) for k in range(K)] if params.p > 0 else None
    return GSSParams(
        K=K,
        q=params.q,
        s=params.s,
        P=params.P,
        f_matrix=params.f_matrix,
        noise_cov=params.noise_cov,
        pi0=params.pi0,
        mu_z0_list=mu,
        Sigma_z0_list=[0.5 * (S + S.T) for S in Sigma],
        b_list=[params.b(k) for k in range(K)],
        G_list=G_list,
    )


# ---------------------------------------------------------------------------
# Exact Bayesian filter — Kᴺ hypothesis tree (ground truth)
# ---------------------------------------------------------------------------
def _collect(hyps, q, K):
    """Normalise hypothesis weights; return (E_x (q,), Var_x (q,q), pi (K,))."""
    logws = np.array([h["logw"] for h in hyps])
    w = np.exp(logws - logws.max())
    w /= w.sum()
    ex = np.zeros((q, 1))
    for wi, h in zip(w, hyps):
        ex += wi * h["z"][:q]
    vx = np.zeros((q, q))
    for wi, h in zip(w, hyps):
        d = h["z"][:q] - ex
        vx += wi * (h["P"][:q, :q] + d @ d.T)
    pr = np.zeros(K)
    for wi, h in zip(w, hyps):
        pr[h["r"]] += wi
    return ex.ravel(), vx, pr


def exact_mixture_filter(params, ys, us=None):
    """Exact filtered posterior over all Kᴺ regime histories (no pruning).

    Returns ``(E_x, Var_x, pi)`` with shapes ``(N, q)``, ``(N, q, q)``,
    ``(N, K)``: ``E[X_n|Y_{1:n}]``, ``Var[X_n|Y_{1:n}]`` and ``p(r_n|Y_{1:n})``.
    Cost grows as Kᴺ — use short sequences (N ≲ 12 for K=2).

    ``us`` is the optional exogenous input, shape ``(N, p)``; the prediction
    to Z_n uses u_{n-1} (input is deterministic → only the means shift, the
    read-out stays implicit in the per-history Kalman state).
    """
    K, q, s = params.K, params.q, params.s
    dim = q + s
    ys = np.asarray(ys, dtype=float).reshape(-1, s)
    N = ys.shape[0]
    p_in = params.p
    has_u = us is not None and p_in > 0
    us = np.asarray(us, dtype=float).reshape(N, p_in) if has_u else None
    G = [params.G(k) for k in range(K)] if has_u else None
    P = params.P
    pi0 = params.pi0
    F = [params.f_matrix.F(k) for k in range(K)]
    b = [params.b(k).reshape(dim, 1) for k in range(K)]
    SW = [params.noise_cov.Sigma_W(k) for k in range(K)]
    mu0 = [params.mu_z0(k).reshape(dim, 1) for k in range(K)]
    Sig0 = [params.Sigma_z0(k) for k in range(K)]
    H = _obs_matrix(q, s)

    E_x = np.zeros((N, q))
    Var_x = np.zeros((N, q, q))
    pis = np.zeros((N, K))

    # n = 0 : prior p(Z_1|r_1) = N(mu0, Sig0), weight pi0; then observe Y_1.
    y1 = ys[0].reshape(s, 1)
    hyps = []
    for k in range(K):
        z, Pc, ll = _kalman_exact_y_update(mu0[k], Sig0[k], y1, H)
        hyps.append({"z": z, "P": Pc, "logw": float(np.log(pi0[k] + 1e-300) + ll), "r": k})
    E_x[0], Var_x[0], pis[0] = _collect(hyps, q, K)

    # n >= 1 : branch each hypothesis by the K next regimes.
    for n in range(1, N):
        yn = ys[n].reshape(s, 1)
        new = []
        for h in hyps:
            j = h["r"]
            for k in range(K):
                z_pred = F[k] @ h["z"] + b[k]
                if has_u:
                    z_pred = z_pred + G[k] @ us[n - 1].reshape(p_in, 1)  # u_{n-1}
                P_pred = F[k] @ h["P"] @ F[k].T + SW[k]
                z, Pc, ll = _kalman_exact_y_update(z_pred, P_pred, yn, H)
                logw = h["logw"] + float(np.log(P[j, k] + 1e-300)) + ll
                new.append({"z": z, "P": Pc, "logw": logw, "r": k})
        hyps = new
        E_x[n], Var_x[n], pis[n] = _collect(hyps, q, K)

    return E_x, Var_x, pis


# ---------------------------------------------------------------------------
# Pairwise (coupled) Kalman on the π-averaged model ("ignore the switching")
# ---------------------------------------------------------------------------
def single_kalman_filter(params, ys, us=None):
    """Pairwise (coupled) Kalman filter on the stationary-π-averaged model.

    Uses F̄ = Σ_k π_k F_k, Σ̄_W = Σ_k π_k Σ_W(k), b̄ = Σ_k π_k b(k), started from
    the averaged stationary moment — a fair regime-blind baseline. It runs on the
    couple Z=[X;Y] with the full averaged coupling F̄=[[A,B],[C,D]] (a Kalman
    *couple*, not a traditional reduced-state filter; name kept for compatibility).
    Returns ``(E_x, Var_x)`` of shapes ``(N, q)``, ``(N, q, q)``.
    """
    K, q, s = params.K, params.q, params.s
    dim = q + s
    ys = np.asarray(ys, dtype=float).reshape(-1, s)
    N = ys.shape[0]
    H = _obs_matrix(q, s)
    pi = params.stationary_distribution()

    Fbar = sum(pi[k] * params.f_matrix.F(k) for k in range(K))
    SWbar = sum(pi[k] * params.noise_cov.Sigma_W(k) for k in range(K))
    bbar = sum(pi[k] * params.b(k).reshape(dim, 1) for k in range(K))
    p_in = params.p
    has_u = us is not None and p_in > 0
    us = np.asarray(us, dtype=float).reshape(N, p_in) if has_u else None
    Gbar = sum(pi[k] * params.G(k) for k in range(K)) if has_u else None
    mu, Sigma = stationary_moments(params)
    z = sum(pi[k] * mu[k] for k in range(K))
    Pc = sum(pi[k] * (Sigma[k] + (mu[k] - z) @ (mu[k] - z).T) for k in range(K))

    E_x = np.zeros((N, q))
    Var_x = np.zeros((N, q, q))
    for n in range(N):
        if n > 0:
            z = Fbar @ z + bbar
            if has_u:
                z = z + Gbar @ us[n - 1].reshape(p_in, 1)  # u_{n-1}
            Pc = Fbar @ Pc @ Fbar.T + SWbar
        z, Pc, _ = _kalman_exact_y_update(z, Pc, ys[n].reshape(s, 1), H)
        E_x[n] = z[:q].ravel()
        Var_x[n] = Pc[:q, :q]
    return E_x, Var_x


# ---------------------------------------------------------------------------
# Oracle Kalman — known regime sequence (best achievable X-estimate)
# ---------------------------------------------------------------------------
def oracle_filter(params, rs, ys, us=None):
    """Kalman filter that switches with the *known* regime sequence ``rs``.

    Returns ``(E_x, Var_x)``: the minimum-mean-square X-estimate attainable when
    the regimes are observed — a lower bound on any regime-blind filter.
    """
    K, q, s = params.K, params.q, params.s
    dim = q + s
    ys = np.asarray(ys, dtype=float).reshape(-1, s)
    rs = np.asarray(rs, dtype=int).ravel()
    N = ys.shape[0]
    H = _obs_matrix(q, s)
    mu, Sigma = stationary_moments(params)
    p_in = params.p
    has_u = us is not None and p_in > 0
    us = np.asarray(us, dtype=float).reshape(N, p_in) if has_u else None

    r0 = int(rs[0])
    z = mu[r0].reshape(dim, 1).copy()
    Pc = Sigma[r0].copy()
    E_x = np.zeros((N, q))
    Var_x = np.zeros((N, q, q))
    for n in range(N):
        k = int(rs[n])
        if n > 0:
            z = params.f_matrix.F(k) @ z + params.b(k).reshape(dim, 1)
            if has_u:
                z = z + params.G(k) @ us[n - 1].reshape(p_in, 1)  # u_{n-1}, target regime k
            Pc = params.f_matrix.F(k) @ Pc @ params.f_matrix.F(k).T + params.noise_cov.Sigma_W(k)
        z, Pc, _ = _kalman_exact_y_update(z, Pc, ys[n].reshape(s, 1), H)
        E_x[n] = z[:q].ravel()
        Var_x[n] = Pc[:q, :q]
    return E_x, Var_x


# ---------------------------------------------------------------------------
# Approximate switching baselines (IMM, GPB2, RBPF) — issue #5
# ---------------------------------------------------------------------------
def _logsumexp(a: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    m = float(a.max())
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.exp(a - m).sum()))


def _moments_from_mix(weights, zs, Ps, regimes, q, K):
    """Collapse a weighted Gaussian Z-mixture to (E_x (q,), Var_x (q,q), pi (K,))."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    x = np.asarray(zs, dtype=float)[:, :q]  # (n, q, 1)
    ex = np.einsum("i,iab->ab", w, x)
    d = x - ex
    vx = np.einsum("i,iab->ab", w, np.asarray(Ps, dtype=float)[:, :q, :q] + d @ d.swapaxes(1, 2))
    pr = np.bincount(np.asarray(list(regimes), dtype=int), weights=w, minlength=K)
    return ex.ravel(), vx, pr


def _model_arrays(params):
    """(F, b, Σ_W, μ_z0, Σ_z0, π0, H, K, q, s, dim) extracted from a GSSParams."""
    K, q, s = params.K, params.q, params.s
    dim = q + s
    F = [params.f_matrix.F(k) for k in range(K)]
    b = [params.b(k).reshape(dim, 1) for k in range(K)]
    SW = [params.noise_cov.Sigma_W(k) for k in range(K)]
    mu0 = [params.mu_z0(k).reshape(dim, 1) for k in range(K)]
    Sig0 = [params.Sigma_z0(k) for k in range(K)]
    pi0 = params.pi0
    pi0 = (
        np.asarray(pi0, dtype=float).ravel()
        if pi0 is not None
        else params.stationary_distribution()
    )
    return F, b, SW, mu0, Sig0, pi0, _obs_matrix(q, s), K, q, s, dim


def _bank_setup(params, ys, us):
    """Arrays shared by the IMM and GPB2 passes, and the first step (each
    regime prior updated against y_1, weighted by π0)."""
    F, b, SW, mu0, Sig0, pi0, H, K, q, s, dim = _model_arrays(params)
    ys = np.asarray(ys, dtype=float).reshape(-1, s)
    N = ys.shape[0]
    p_in = params.p
    has_u = us is not None and p_in > 0
    drift = np.zeros((N, K, dim, 1))  # b_k + G_k u_{n-1}, used at step n
    drift[:] = np.array(b)
    if has_u:
        us = np.asarray(us, dtype=float).reshape(N, p_in)
        G = np.array([params.G(k) for k in range(K)])  # (K, dim, p)
        drift[1:] += np.einsum("kap,np->nka", G, us[:-1])[..., None]
    zs, Ps = np.zeros((N, K, dim, 1)), np.zeros((N, K, dim, dim))
    alpha = np.zeros((N, K))
    zs[0], Ps[0], ll = _kalman_exact_y_update_batch(
        np.array(mu0), np.array(Sig0), ys[0].reshape(s, 1), H
    )
    la = np.log(pi0 + 1e-300) + ll
    loglik = _logsumexp(la)
    alpha[0] = np.exp(la - loglik)
    return np.array(F), np.array(SW), drift, H, ys, zs, Ps, alpha, loglik


def _sym_stack(P):
    return 0.5 * (P + P.swapaxes(-1, -2))


def imm_bank(params, ys, us=None):
    """Pairwise IMM forward pass keeping the per-regime pair summaries.

    Returns ``(zs (N,K,dim,1), Ps (N,K,dim,dim), alpha (N,K), log_lik)``: the
    mean and covariance of Z_n given (r_n = k, y_{1:n}) as the IMM carries them,
    and the mode probabilities. A regime that cannot be reached (predicted
    probability 0) keeps its previous summary, with probability 0.
    """
    F, SW, drift, H, ys, zs, Ps, alpha, loglik = _bank_setup(params, ys, us)
    P = params.P
    N, K = alpha.shape
    s = ys.shape[1]
    for n in range(1, N):
        cbar = P.T @ alpha[n - 1]  # predicted mode probabilities
        live = cbar > 0.0
        W = alpha[n - 1][:, None] * P / np.where(live, cbar, 1.0)  # mixing weights (j, k)
        z0 = np.einsum("jk,jab->kab", W, zs[n - 1])
        d = zs[n - 1][:, None] - z0[None]
        P0 = _sym_stack(np.einsum("jk,jkab->kab", W, Ps[n - 1][:, None] + d @ d.swapaxes(-1, -2)))
        P_pred = _sym_stack(F @ P0 @ F.swapaxes(-1, -2) + SW)
        z, Pc, ll = _kalman_exact_y_update_batch(F @ z0 + drift[n], P_pred, ys[n].reshape(s, 1), H)
        zs[n] = np.where(live[:, None, None], z, zs[n - 1])
        Ps[n] = np.where(live[:, None, None], Pc, Ps[n - 1])
        with np.errstate(divide="ignore"):
            la = np.log(cbar) + ll
        lse = _logsumexp(la)
        loglik += lse
        alpha[n] = np.exp(la - lse)
    return zs, Ps, alpha, loglik


def gpb2_bank(params, ys, us=None):
    """GPB2 forward pass keeping the per-regime merged pair summaries.

    Returns ``(zs (N,K,dim,1), Ps (N,K,dim,dim), alpha (N,K), log_A (N-1,K,K),
    log_lik)`` with ``log_A[n-1, j, k] = log(p_jk Λ_n^{jk})``, the log-likelihood of
    y_n for the regime pair (j, k), used by the backward kernels of the smoothers.
    """
    F, SW, drift, H, ys, zs, Ps, alpha, loglik = _bank_setup(params, ys, us)
    P = params.P
    N, K = alpha.shape
    dim, s = zs.shape[2], ys.shape[1]
    log_A = np.zeros((N - 1, K, K))
    Ft = F.swapaxes(-1, -2)
    for n in range(1, N):
        # all K² pairs (j previous, k current) at once
        z_pred = np.einsum("kab,jbc->jkac", F, zs[n - 1]) + drift[n][None]
        P_pred = _sym_stack(F[None] @ Ps[n - 1][:, None] @ Ft[None] + SW[None])
        z, Pc, ll = _kalman_exact_y_update_batch(
            z_pred.reshape(K * K, dim, 1), P_pred.reshape(K * K, dim, dim), ys[n].reshape(s, 1), H
        )
        z, Pc, ll = z.reshape(K, K, dim, 1), Pc.reshape(K, K, dim, dim), ll.reshape(K, K)
        with np.errstate(divide="ignore"):
            log_A[n - 1] = np.log(P) + ll
            logw = np.log(alpha[n - 1])[:, None] + log_A[n - 1]
        lse = _logsumexp(logw.ravel())
        loglik += lse
        w = np.exp(logw - lse)
        alpha[n] = w.sum(axis=0)  # collapsed current-mode probabilities
        sk = alpha[n]
        wn = np.where(sk > 1e-300, w / np.where(sk > 1e-300, sk, 1.0), 1.0 / K)
        zs[n] = np.einsum("jk,jkab->kab", wn, z)
        d = z - zs[n][None]
        Ps[n] = _sym_stack(np.einsum("jk,jkab->kab", wn, Pc + d @ d.swapaxes(-1, -2)))
    return zs, Ps, alpha, log_A, loglik


def _bank_moments(zs, Ps, alpha, q):
    """(E_x (N,q), Var_x (N,q,q), pi (N,K)) of the per-regime Gaussian mixtures."""
    N, K = alpha.shape
    E_x, Var_x = np.zeros((N, q)), np.zeros((N, q, q))
    for n in range(N):
        E_x[n], Var_x[n], _ = _moments_from_mix(alpha[n], zs[n], Ps[n], range(K), q, K)
    return E_x, Var_x, alpha.copy()


def imm_filter(params, ys, us=None):
    """Blom-Bar-Shalom Interacting Multiple Model (IMM) filter.

    Keeps one regime-conditional Kalman state and a mode probability per
    regime; each step mixes the K states (interaction), runs K mode-matched
    Kalman updates, and re-weights the modes by likelihood. An O(K)-per-step
    approximation of the exact Kᴺ posterior.

    Returns ``(E_x (N,q), Var_x (N,q,q), pi (N,K), log_lik)``.
    """
    zs, Ps, alpha, loglik = imm_bank(params, ys, us)
    return (*_bank_moments(zs, Ps, alpha, params.q), loglik)


def gpb2_filter(params, ys, us=None):
    """Generalized Pseudo-Bayesian order 2 (GPB2) filter.

    Keeps one Gaussian per current regime; each step expands to the K² regime
    pairs (previous, current), runs K² Kalman updates, then collapses back to K
    by merging over the previous regime. More accurate but K× costlier per step
    than IMM.

    Returns ``(E_x (N,q), Var_x (N,q,q), pi (N,K), log_lik)``.
    """
    zs, Ps, alpha, _, loglik = gpb2_bank(params, ys, us)
    return (*_bank_moments(zs, Ps, alpha, params.q), loglik)


def rbpf_filter(params, ys, n_particles=1000, seed=0, resample_threshold=0.5, us=None):
    """Rao-Blackwellised particle filter (Doucet, de Freitas, Murphy & Russell, 2000).

    Particles over the discrete regime path, each carrying an exact
    regime-conditional Kalman state for Z. Regimes are proposed from the
    transition prior, weighted by the observation likelihood, and resampled
    (systematic) when the effective sample size falls below
    ``resample_threshold × n_particles``. Converges to the exact posterior as
    ``n_particles → ∞``.

    Returns ``(E_x (N,q), Var_x (N,q,q), pi (N,K), log_lik)``.
    """
    F, b, SW, mu0, Sig0, pi0, H, K, q, s, dim = _model_arrays(params)
    P = params.P
    ys = np.asarray(ys, dtype=float).reshape(-1, s)
    N = ys.shape[0]
    rng = np.random.default_rng(seed)
    M = int(n_particles)

    E_x = np.zeros((N, q))
    Var_x = np.zeros((N, q, q))
    pis = np.zeros((N, K))
    loglik = 0.0
    p_in = params.p
    has_u = us is not None and p_in > 0
    us = np.asarray(us, dtype=float).reshape(N, p_in) if has_u else None
    Gin = [params.G(k) for k in range(K)] if has_u else None

    Fa, ba, SWa = np.array(F), np.array(b), np.array(SW)  # (K, dim, dim) …
    Ga = np.array(Gin) if has_u else None
    cumP = np.cumsum(P, axis=1)

    # n = 0 : sample r_0 ~ π0, init each particle's Kalman state, weight by Λ.
    # The M particles are updated as one stack (one batched Cholesky per step).
    y0 = ys[0].reshape(s, 1)
    r = rng.choice(K, size=M, p=pi0 / pi0.sum())
    z, Pc, incr = _kalman_exact_y_update_batch(np.array(mu0)[r], np.array(Sig0)[r], y0, H)
    loglik += _logsumexp(incr) - np.log(M)  # uniform prior weights 1/M
    logw = incr - _logsumexp(incr)
    W = np.exp(logw)
    E_x[0], Var_x[0], pis[0] = _moments_from_mix(W, z, Pc, r, q, K)

    for n in range(1, N):
        yn = ys[n].reshape(s, 1)
        # transition prior, by inversion of each particle's row CDF
        r = np.minimum((rng.random(M)[:, None] > cumP[r]).sum(axis=1), K - 1)
        z_pred = Fa[r] @ z + ba[r]
        if has_u:
            z_pred = z_pred + Ga[r] @ us[n - 1].reshape(p_in, 1)  # u_{n-1}
        P_pred = Fa[r] @ Pc @ Fa[r].swapaxes(1, 2) + SWa[r]
        P_pred = 0.5 * (P_pred + P_pred.swapaxes(1, 2))
        z, Pc, incr = _kalman_exact_y_update_batch(z_pred, P_pred, yn, H)
        loglik += _logsumexp(logw + incr)  # log Σ_p W_{n-1}[p] Λ_p
        logw = logw + incr
        logw -= _logsumexp(logw)
        W = np.exp(logw)
        E_x[n], Var_x[n], pis[n] = _moments_from_mix(W, z, Pc, r, q, K)
        # systematic resampling if the effective sample size is too low
        if 1.0 / np.sum(W**2) < resample_threshold * M:
            pos = (rng.random() + np.arange(M)) / M
            idx = np.clip(np.searchsorted(np.cumsum(W), pos), 0, M - 1)
            z, Pc, r = z[idx], Pc[idx], r[idx]
            logw = np.full(M, -np.log(M))
            W = np.exp(logw)

    return E_x, Var_x, pis, loglik
