#!/usr/bin/env python3
"""
awesometmc/filter/gss_smoother.py
==========================
Exact fixed-interval smoothers for the GSS model on the exactness domains
(the smoothing companion of the filtering CNS paper, manuscrits/papiers/CNS-exactness).

On the two uniform families where finite-dimensional *filtering* is exact —
``{C≡0}`` (CGOMSM1) and the AB constraint (CGOMSM2), plus the intermediate
slaving-(A) family ``{A≡MC}`` — fixed-interval smoothing is also exact with an
O(N K²) two-pass algorithm, but the *mechanism* differs per family:

``regime_smoother(params, ys, kernel=...)``
    Smoothed regime posteriors ``p(r_n | y_{1:N})`` and pair posteriors
    ``p(r_n, r_{n+1} | y_{1:N})`` from an HMM forward-backward on the observed
    chain: under AB the pair (R, Y) is Markov with kernel ``Q`` (kernel
    ``"ab"``); under C≡0 (R, Y) is Markov too, and its kernel does not involve the
    state (kernel ``"c0"``);
    under slaving (A) only, the lag-1 chain (R, (Y_{n-1}, Y_n)) is Markov
    (kernel ``"lag1"``). Exact on the matching family.

``reweight_smoother(params, ys)``
    The ``{C≡0}`` (CGOMSM1) state smoother: **reweighting**. Because the future informs
    the state only through the regimes (p(x_n | r_{1:n}, y_{1:N}) =
    p(x_n | r_{1:n}, y_{1:n}) when C≡0), the smoothed law is the *filtered*
    per-regime summaries reweighted by the smoothed regime posterior — no
    backward state correction at all. Exact (mean and variance) iff C≡0.

``constant_gain_smoother(params, ys)``
    The AB (CGOMSM2) state smoother: **one-step constant-gain correction**. Under AB the
    fresh state noise ξ_n influences the future only through Y_{n+1}, so the
    exact backward correction is one step and pair-indexed, with gains

        W_{jk} = Γ_j C_kᵀ (C_k Γ_j C_kᵀ + Σ_V(k))⁻¹

    precomputed from the model blocks (no covariance recursion):

        X̂_{n|N} = Σ_{j,k} γ_n(j,k) [ M_j y_n + c_j + W_{jk} (y_{n+1} − m_{jk}(y_n)) ]

    with γ_n(j,k) the smoothed pairs and, at n = N, the filtered read-out.
    Exact iff AB holds (uniformly over regimes).

``lag1_constant_gain_smoother(params, ys)``
    The slaving-(A) extension on ``{A≡MC}``: same one-step correction on the
    lag-1 chain, with read-out ``M_j y_n + (B_j − M_j D_j) y_{n−1} + c_j`` and
    the same gains. Reduces to ``constant_gain_smoother`` when B = MD too.

The two state mechanisms are *not* interchangeable: reweighting with the exact
smoothed γ fails under AB (the backward ξ-correction is the essential part,
not a refinement), and the constant-gain read-out has no meaning under C≡0.
Each smoother is exact exactly on its family — the same domains as filtering.

Pair-indexed models. ``regime_smoother(..., kernel="c0")``,
``chain_log_likelihood(..., kernel="c0")`` and ``reweight_smoother`` also accept a
:class:`~awesometmc.classes.PairGSSParams`, whose parameters depend on the pair
``(r_n, r_{n+1})``: when ``C(j, k) = 0`` for every pair, (R, Y) is still Markov, with
kernel ``P[j,k] N(y_{n+1}; D(j,k) y_n + bY(j,k), Σ_V(j,k))``, and reweighting is still
exact. The forward pass is then :class:`~awesometmc.filter.GSSFilter` in mode ``"cgo"``.
The AB kernels (``"ab"``, ``"lag1"``) are defined for arrival-indexed models only.

All smoothers are batch functions on ``(params, ys)`` mirroring
:mod:`awesometmc.experiments.reference_filters`; the observation model is the exact
read-out ``Y_n = H Z_n`` with ``H = [0, I_s]``. The first time slice uses the
initial per-regime law (no stationarity assumption). Exogenous inputs are not
supported: a model with ``params.p > 0`` raises a ``ValueError``. Off its family, a
smoother still runs but emits a ``RuntimeWarning``.
"""

from __future__ import annotations

import warnings

import numpy as np

from awesometmc.classes.PairGSSParams import PairGSSParams
from awesometmc.filter.gss_filter import AB_TOL, CGO_TOL, _collapse_log, _log0
from awesometmc.utils.ab_constraint import (
    ab_residual_max,
    channel_size,
    compute_ab_block_residuals,
)

__all__ = [
    "regime_smoother",
    "reweight_smoother",
    "constant_gain_smoother",
    "lag1_constant_gain_smoother",
    "chain_log_likelihood",
    "family_lrt",
    "SMOOTHER_KERNELS",
]

SMOOTHER_KERNELS = ("ab", "c0", "lag1")

_LOG_2PI = float(np.log(2.0 * np.pi))


def _reject_inputs(params) -> None:
    """The smoothers take no ``us``: a driven model would be smoothed as if u = 0."""
    if params.p > 0:
        raise ValueError(
            f"the smoothers do not support exogenous inputs (the model has p = {params.p})."
        )


def _warn_off_family(params, kernel: str) -> None:
    """RuntimeWarning when the model is not in the family on which ``kernel`` is exact
    (same residuals and tolerances as ``GSSFilter``)."""
    K, q = params.K, params.q
    if kernel == "c0":
        name, tol = "C = 0", CGO_TOL
        if isinstance(params, PairGSSParams):
            pairs = np.argwhere(params.P > 0.0)  # an impossible pair plays no part
            blocks = [(params.F(j, k), params.Sigma_W(j, k)) for j, k in pairs]
        else:
            blocks = [(params.f_matrix.F(k), params.noise_cov.Sigma_W(k)) for k in range(K)]
        resid = max(channel_size(F, SW, q) for F, SW in blocks)
    elif kernel == "ab":
        name, tol = "A = M C and B = M D (the AB constraint)", AB_TOL
        resid = ab_residual_max(params)[0]
    else:
        name, tol = "A = M C", AB_TOL
        fm, nc = params.f_matrix, params.noise_cov
        resid = max(
            float(np.linalg.norm(compute_ab_block_residuals(
                fm.A(k), fm.B(k), fm.C(k), fm.D(k), nc.Delta(k), nc.Sigma_V(k),
                relative=True, SU=nc.Sigma_U(k),
            )[0]))
            for k in range(K)
        )  # fmt: skip
    if resid > tol:
        warnings.warn(
            f"this smoother is exact only when {name} at every regime; the model has a "
            f"relative residual of {resid:.3g}: the result is an approximation.",
            RuntimeWarning,
            stacklevel=3,
        )


# ---------------------------------------------------------------------------
# Small local helpers (kept local: awesometmc.filter must not import awesometmc.experiments)
# ---------------------------------------------------------------------------
def _gauss_logpdf(nu: np.ndarray, S: np.ndarray) -> np.ndarray:
    """log N(nu[n]; 0, S) for the rows of nu (n, s) and one SPD S."""
    s = nu.shape[1]
    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0:
        S = S + 1e-12 * np.eye(s)
        sign, logdet = np.linalg.slogdet(S)
    quad = np.einsum("ns,sn->n", nu, np.linalg.solve(S, nu.T))
    return -0.5 * (s * _LOG_2PI + logdet + quad)


def _kalman_exact_y_update(z_pred, P_pred, y):
    """One exact-observation Kalman update per regime, (K, d, 1) and (K, d, d): the block
    Y of Z = [X; Y] is observed. Returns (z_post, P_post, log_lik (K,))."""
    s = len(y)
    nu = y - z_pred[:, -s:]
    S = P_pred[:, -s:, -s:]
    S_inv = np.linalg.inv(S)
    quad = (nu.swapaxes(-1, -2) @ S_inv @ nu)[:, 0, 0]
    log_lik = -0.5 * (s * _LOG_2PI + np.linalg.slogdet(S)[1] + quad)
    Kg = P_pred[:, :, -s:] @ S_inv
    P_post = P_pred - Kg @ P_pred[:, -s:, :]
    return z_pred + Kg @ nu, 0.5 * (P_post + P_post.swapaxes(-1, -2)), log_lik


_lse = np.logaddexp.reduce  # log-sum-exp along one axis; an all -inf slice gives -inf


def _pi0(params) -> np.ndarray:
    pi0 = params.pi0
    if pi0 is None:
        return params.stationary_distribution()
    return np.asarray(pi0, dtype=float).ravel()


def _blocks(params):
    """Per-regime blocks (A, B, C, D, Σ_V, bX, bY) as lists of arrays."""
    K, q, s = params.K, params.q, params.s
    A = [params.f_matrix.A(k) for k in range(K)]
    B = [params.f_matrix.B(k) for k in range(K)]
    C = [params.f_matrix.C(k) for k in range(K)]
    D = [params.f_matrix.D(k) for k in range(K)]
    SV = [params.noise_cov.Sigma_V(k) for k in range(K)]
    b = [params.b(k).reshape(q + s, 1) for k in range(K)]
    bX = [bk[:q] for bk in b]
    bY = [bk[q:] for bk in b]
    return A, B, C, D, SV, bX, bY


def _slaving(params):
    """Per-regime slaving quantities M_k = Δ_k Σ_V(k)⁻¹, Γ_k (Schur complement)
    and read-out offset c_k = bX_k − M_k bY_k."""
    K, q, s = params.K, params.q, params.s
    M, Gam, c = [], [], []
    for k in range(K):
        SV = params.noise_cov.Sigma_V(k)
        Dt = params.noise_cov.Delta(k)
        SU = params.noise_cov.Sigma_U(k)
        Mk = np.linalg.solve(SV.T, Dt.T).T  # Δ Σ_V⁻¹, via a solve
        bk = params.b(k).reshape(q + s, 1)
        M.append(Mk)
        Gam.append(SU - Mk @ SV @ Mk.T)
        c.append(bk[:q] - Mk @ bk[q:])
    return M, Gam, c


def _initial_update(params, ys_):
    """Initial law (μ_z0, Σ_z0) of each regime updated by y_1: moments of p(Z_1 | r_1 = k, y_1),
    (K, d, 1) and (K, d, d), and log π_0(k) + log p(y_1 | r_1 = k) (unnormalized log-forward)."""
    _reject_inputs(params)
    mu = np.array([params.mu_z0(k).reshape(-1, 1) for k in range(params.K)])
    Sig = np.array([params.Sigma_z0(k) for k in range(params.K)])
    z, P, ll = _kalman_exact_y_update(mu, Sig, ys_[0].reshape(-1, 1))
    return z, P, _log0(_pi0(params)) + ll


def _first_slice(params, ys_):
    """x-block of :func:`_initial_update`: ``(m0 (K,q,1), P0 (K,q,q), la (K,))``."""
    q = params.q
    z, P, la = _initial_update(params, ys_)
    return z[:, :q], P[:, :q, :q], la


# ---------------------------------------------------------------------------
# Scaled forward-backward on the observed chain
# ---------------------------------------------------------------------------
def _forward(la, log_ker):
    """Log forward variables, normalised at each step (N, K), and log p(y_{1:N})."""
    lalpha = np.empty((len(log_ker) + 1, len(la)))
    log_lik = _lse(la)
    lalpha[0] = la - log_lik
    for n, lk in enumerate(log_ker):
        lv = _lse(lalpha[n][:, None] + lk, axis=0)
        cn = _lse(lv)
        lalpha[n + 1] = lv - cn
        log_lik += cn
    return lalpha, float(log_lik)


def _forward_backward(la, log_ker):
    """Forward-backward from log α_1 (K,) and log kernels (N−1, K, K).

    Returns ``(gamma (N,K), gamma_pair (N−1,K,K), log_lik)`` with
    γ_n(k) = p(r_n = k | y_{1:N}), γ_n(j,k) = p(r_n = j, r_{n+1} = k | y_{1:N})
    and log_lik = log p(y_{1:N}). The recursions run in the log domain: a
    forbidden transition (log 0 = -inf) next to a likely one would underflow a
    rescaled linear pass to 0/0.
    """
    lalpha, log_lik = _forward(la, log_ker)
    lbeta = np.zeros_like(lalpha)
    for n in range(len(log_ker) - 1, -1, -1):
        lb = _lse(log_ker[n] + lbeta[n + 1], axis=1)
        lbeta[n] = lb - lb.max()
    lg = lalpha + lbeta
    gamma = np.exp(lg - _lse(lg, axis=1)[:, None])
    lp = lalpha[:-1, :, None] + log_ker + lbeta[1:, None, :]
    gamma_pair = np.exp(lp - _lse(_lse(lp, axis=2), axis=1)[:, None, None])
    return gamma, gamma_pair, log_lik


# ---------------------------------------------------------------------------
# Kernels of the observed chain, per family
# ---------------------------------------------------------------------------
def _log_kernel_c0(params, ys_):
    """{C≡0} kernel: Q0[n,j,k] = log P[j,k] + log N(y_{n+1}; D_k y_n + bY_k, Σ_V(k)).
    (R, Y) is Markov and its kernel does not involve the state — no read-out enters."""
    if isinstance(params, PairGSSParams):
        return _log_kernel_c0_pair(params, ys_)
    _, _, _, D, SV, _, bY = _blocks(params)
    log_g = [
        _gauss_logpdf(ys_[1:] - ys_[:-1] @ D[k].T - bY[k].T, SV[k]) for k in range(params.K)
    ]  # K arrays (N−1,)
    return _log0(params.P) + np.stack(log_g, axis=1)[:, None, :]


def _log_kernel_c0_pair(params, ys_):
    """{C≡0} kernel of a pair-indexed model, vectorised over time and pairs:
    Q0[n,j,k] = log P[j,k] + log N(y_{n+1}; D(j,k) y_n + bY(j,k), Σ_V(j,k))."""
    K, q, s = params.K, params.q, params.s
    pairs = [(j, k) for j in range(K) for k in range(K)]
    D = np.array([params.F(j, k)[q:, q:] for j, k in pairs]).reshape(K, K, s, s)
    bY = np.array([np.asarray(params.b(j, k)).reshape(-1)[q:] for j, k in pairs]).reshape(K, K, s)
    SV = np.array([params.Sigma_W(j, k)[q:, q:] for j, k in pairs]).reshape(K, K, s, s)
    chol = np.linalg.cholesky(SV)
    log_norm = -0.5 * s * _LOG_2PI - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    dev = ys_[1:, None, None, :] - (np.einsum("jkab,nb->njka", D, ys_[:-1]) + bY)
    white = np.linalg.solve(chol[None], dev[..., None])[..., 0]
    return _log0(params.P) + log_norm - 0.5 * np.sum(white**2, axis=-1)


def _readout_ab(params, ys_, m0):
    """AB read-out means (N,K,q): init-based at n = 0, then M_j y_n + c_j."""
    M, _, c = _slaving(params)
    m_read = np.stack([ys_ @ M[j].T + c[j].T for j in range(params.K)], axis=1)
    m_read[0] = m0[..., 0]
    return m_read


def _readout_lag1(params, ys_, m0):
    """Slaving-(A) read-out means: M_j y_n + (B_j − M_j D_j) y_{n−1} + c_j (n ≥ 1)."""
    m_read = _readout_ab(params, ys_, m0)
    M, _, _ = _slaving(params)
    _, B, _, D, _, _, _ = _blocks(params)
    for j in range(params.K):
        m_read[1:, j] += ys_[:-1] @ (B[j] - M[j] @ D[j]).T
    return m_read


def _pair_gains(params, P_slices):
    """Per (slice t, pair j→k): innovation covariance S, gain W and corrected
    covariance P_corr of the one-step ξ-regression, stacked as [t, j, k]. Slice 0 is the
    init-based read-out covariance, slice 1 the constant Γ_j — so for n ≥ 1 the gains
    are the paper's precomputed constants W_{jk}."""
    _, _, C, _, SV, _, _ = _blocks(params)
    C, P = np.array(C), np.array(P_slices)[:, :, None]  # (K,s,q), (T,K,1,q,q)
    PCt = P @ C.swapaxes(-1, -2)
    S = C @ PCt + np.array(SV)
    W = PCt @ np.linalg.inv(S)
    return S, W, P - W @ S @ W.swapaxes(-1, -2)


def _pair_innovation(params, ys_, m_read, j, k):
    """y_{n+1} − E[y_{n+1} | r_n = j, r_{n+1} = k, past], for n = 0..N−2: (N−1, s)."""
    f = params.f_matrix
    bY = params.b(k).reshape(-1)[params.q :]
    return ys_[1:] - m_read[:-1, j] @ f.C(k).T - ys_[:-1] @ f.D(k).T - bY


def _log_kernel_pairs(params, ys_, m_read, S):
    """Log kernels of the observed pair chain, from the per-regime read-out
    means ``m_read`` and the per-slice innovation covariances ``S``."""
    log_ker = np.empty((len(ys_) - 1, params.K, params.K))
    for j, k in np.ndindex(params.K, params.K):
        nu = _pair_innovation(params, ys_, m_read, j, k)
        log_ker[:1, j, k] = _gauss_logpdf(nu[:1], S[0, j, k])
        log_ker[1:, j, k] = _gauss_logpdf(nu[1:], S[1, j, k])
    return log_ker + _log0(params.P)


def _pair_smoother(params, ys_, m_read, P_slices, la):
    """Shared core of the constant-gain smoothers (AB and lag-1).

    ``m_read (N,K,q)`` are the per-regime read-out means, ``P_slices`` the
    read-out covariances per time slice (index min(n, 1)). Builds the observed
    chain kernel, runs the forward-backward, then applies the pair-indexed
    one-step correction. Returns ``(E_x, Var_x, gamma, log_lik)``.
    """
    K, q = params.K, params.q
    N = len(ys_)
    S, W, P_corr = _pair_gains(params, P_slices)
    log_ker = _log_kernel_pairs(params, ys_, m_read, S)
    gamma, gamma_pair, log_lik = _forward_backward(la, log_ker)
    t = np.minimum(np.arange(N - 1), 1)  # slice of each step

    def mean(j, k):  # corrected mean of X_n given the pair (j, k), all n at once
        nu = _pair_innovation(params, ys_, m_read, j, k)
        return m_read[:-1, j] + (W[t, j, k] @ nu[..., None])[..., 0]

    # Pair by pair: arrays (N, q, q) at most, as the result, not (N, K, K, q).
    E_x, Var_x = np.zeros((N, q)), np.zeros((N, q, q))
    for j, k in np.ndindex(K, K):
        E_x[:-1] += gamma_pair[:, j, k, None] * mean(j, k)
    for j, k in np.ndindex(K, K):
        d = mean(j, k) - E_x[:-1]
        Var_x[:-1] += gamma_pair[:, j, k, None, None] * (
            P_corr[t, j, k] + d[:, :, None] * d[:, None, :]
        )
    # n = N : no future — filtered read-out under the smoothed (= filtered) marginal
    E_x[-1:], Var_x[-1:] = _reweight(gamma[-1:], m_read[-1:], P_slices[1][None])
    return E_x, Var_x, gamma, log_lik


# ---------------------------------------------------------------------------
# Public smoothers
# ---------------------------------------------------------------------------
def _build_chain(params, ys_, kernel):
    """(log α_1 (K,), log kernels (N−1,K,K)) of the observed chain for a
    family kernel (``"ab"``, ``"c0"`` or ``"lag1"``)."""
    if kernel not in SMOOTHER_KERNELS:
        raise ValueError(f"unknown kernel {kernel!r}; expected one of {SMOOTHER_KERNELS}")
    if isinstance(params, PairGSSParams) and kernel != "c0":
        raise ValueError(
            f"kernel {kernel!r} is defined for arrival-indexed models only; a PairGSSParams "
            f'is smoothed with kernel="c0" (exact when C(j, k) = 0 for every pair).'
        )
    m0, P0, la = _first_slice(params, ys_)
    if ys_.shape[0] == 1:
        return la, np.zeros((0, params.K, params.K))
    if kernel == "c0":
        return la, _log_kernel_c0(params, ys_)
    _, Gam, _ = _slaving(params)
    P_slices = [P0, np.stack(Gam)]
    m_read = _readout_ab(params, ys_, m0) if kernel == "ab" else _readout_lag1(params, ys_, m0)
    S, _, _ = _pair_gains(params, P_slices)
    return la, _log_kernel_pairs(params, ys_, m_read, S)


def regime_smoother(params, ys, kernel: str = "ab"):
    """Smoothed regime posteriors p(r_n | y_{1:N}) and pairs, O(N K²).

    ``kernel`` selects the observed-chain Markov structure: ``"ab"`` (pair
    (R, Y) Markov under AB), ``"c0"`` ((R, Y) Markov under C≡0, without the
    state) or ``"lag1"`` (lag-1 chain Markov under slaving (A)). Exact on the matching family.

    Returns ``(gamma (N,K), gamma_pair (N−1,K,K), log_lik)``.
    """
    ys_ = np.asarray(ys, dtype=float).reshape(-1, params.s)
    la, log_ker = _build_chain(params, ys_, kernel)
    if ys_.shape[0] == 1:
        gamma = np.exp(la - _lse(la))[None, :]
        gamma /= gamma.sum()
        return gamma, log_ker, _lse(la)
    _warn_off_family(params, kernel)
    return _forward_backward(la, log_ker)


def chain_log_likelihood(params, ys, kernel: str = "ab"):
    """Exact log p(y_{1:N}) on the matching family, by the O(N K²) forward
    pass of the observed chain (no backward pass, no state recursion).

    This is the likelihood the membership tests build on: on its family the
    value coincides with the true model evidence (e.g. with the GPB2 / exact
    filter likelihood), and it stays finite and cheap for long records.
    """
    ys_ = np.asarray(ys, dtype=float).reshape(-1, params.s)
    la, log_ker = _build_chain(params, ys_, kernel)
    if ys_.shape[0] == 1:
        return _lse(la)
    _warn_off_family(params, kernel)
    return _forward(la, log_ker)[1]


def family_lrt(params_h0, params_h1, ys, kernel_h0: str = "c0", kernel_h1: str = "lag1"):
    """Exact Neyman–Pearson log likelihood ratio between two family models.

    Both hypotheses lying in exactness domains, their evidences are exactly
    computable in O(N K²): the returned statistic is

        λ(y) = log p(y_{1:N} | H1) − log p(y_{1:N} | H0),

    the log of the NP ratio (twice λ is the usual deviance scaling). Defaults
    match the map's family test: H0 in ``{C≡0}`` vs H1 in ``{A≡MC}``.
    """
    return chain_log_likelihood(params_h1, ys, kernel_h1) - chain_log_likelihood(
        params_h0, ys, kernel_h0
    )


def reweight_smoother(params, ys):
    """{C≡0} (CGOMSM1) fixed-interval smoother: smoothed-regime **reweighting** of the
    *filtered* per-regime summaries — no backward state correction.

    The forward pass is the (exact-under-C≡0) IMM bank keeping the per-regime
    posterior summaries; the backward pass only re-weights them with the
    smoothed regime posterior from the ``"c0"`` forward-backward. Exact (mean
    and variance) iff C≡0; fails under AB, where the ξ-correction of
    :func:`constant_gain_smoother` is the essential ingredient.

    Returns ``(E_x (N,q), Var_x (N,q,q), gamma (N,K), log_lik)``.
    """
    _reject_inputs(params)
    if isinstance(params, PairGSSParams):
        return _reweight_smoother_pair(params, ys)
    K, q, s = params.K, params.q, params.s
    ys_ = np.asarray(ys, dtype=float).reshape(-1, s)
    N = ys_.shape[0]
    log_P = _log0(params.P)
    F = np.array([params.f_matrix.F(k) for k in range(K)])
    b = np.array([params.b(k).reshape(-1, 1) for k in range(K)])
    SW = np.array([params.noise_cov.Sigma_W(k) for k in range(K)])

    # forward: IMM bank of per-regime filtered summaries (exact under C≡0)
    z, P, la = _initial_update(params, ys_)
    lal = la - _lse(la)  # in log: a regime of probability exp(-1000) can come back
    xs, Pxs = np.zeros((N, K, q)), np.zeros((N, K, q, q))
    xs[0], Pxs[0] = z[:, :q, 0], P[:, :q, :q]
    for n in range(1, N):
        lcbar, mix = _collapse_log(lal[:, None] + log_P)
        z0 = np.einsum("jk,jab->kab", mix, z)
        d = z[:, None] - z0  # (j, k)
        P0 = np.einsum("jk,jkab->kab", mix, P[:, None] + d * d.swapaxes(-1, -2))
        P_pred = F @ P0 @ F.swapaxes(-1, -2) + SW
        z, P, ll = _kalman_exact_y_update(F @ z0 + b, P_pred, ys_[n].reshape(s, 1))
        nla = lcbar + ll
        lal = nla - _lse(nla)
        xs[n], Pxs[n] = z[:, :q, 0], P[:, :q, :q]

    # backward: smoothed regime posterior, then reweight
    if N == 1:
        gamma = np.exp(la - _lse(la))[None, :]
        gamma /= gamma.sum()
        log_lik = _lse(la)
    else:
        _warn_off_family(params, "c0")
        gamma, _, log_lik = _forward_backward(la, _log_kernel_c0(params, ys_))
    E_x, Var_x = _reweight(gamma, xs, Pxs)
    return E_x, Var_x, gamma, log_lik


def _reweight(gamma, xs, Pxs):
    """Moments of the mixture Σ_k γ_n(k) N(xs[n,k], Pxs[n,k]): (E_x (N,q), Var_x (N,q,q))."""
    E_x = np.einsum("nk,nkq->nq", gamma, xs)
    dev = xs - E_x[:, None, :]
    Var_x = np.einsum("nk,nkab->nab", gamma, Pxs + dev[..., :, None] * dev[..., None, :])
    return E_x, Var_x


def _reweight_smoother_pair(params, ys):
    """``reweight_smoother`` for a pair-indexed model: forward pass by ``GSSFilter`` in
    mode ``"cgo"``, backward pass on the pair kernel of (R, Y)."""
    from awesometmc.filter.gss_filter import GSSFilter

    K, q, s = params.K, params.q, params.s
    ys_ = np.asarray(ys, dtype=float).reshape(-1, s)
    N = ys_.shape[0]
    filt = GSSFilter(params, mode="cgo")
    xs = np.zeros((N, K, q))
    Pxs = np.zeros((N, K, q, q))
    for n in range(N):
        filt.step(ys_[n])
        _, xs[n], Pxs[n] = filt.regime_summaries()
    la, log_ker = _build_chain(params, ys_, "c0")  # GSSFilter has warned if C != 0
    if N == 1:
        log_lik = _lse(la)
        gamma = np.exp(la - log_lik)[None, :]
    else:
        gamma, _, log_lik = _forward_backward(la, log_ker)
    E_x, Var_x = _reweight(gamma, xs, Pxs)
    return E_x, Var_x, gamma, log_lik


def constant_gain_smoother(params, ys):
    """AB (CGOMSM2) fixed-interval smoother: pair-weighted one-step correction with
    precomputed constant gains W_{jk} — no covariance recursion, O(N K²).

    Mechanism: under AB the state is slaved to the current observation up to
    the fresh noise ξ_n ~ N(0, Γ_j), and ξ_n influences the future *only*
    through Y_{n+1}; the exact backward correction is therefore the one-step
    Gaussian regression of ξ_n on the pair innovation, weighted by the
    smoothed pair posterior. Exact (mean and variance) iff AB holds.

    Returns ``(E_x (N,q), Var_x (N,q,q), gamma (N,K), log_lik)``.
    """
    s = params.s
    ys_ = np.asarray(ys, dtype=float).reshape(-1, s)
    m0, P0, la = _first_slice(params, ys_)
    if ys_.shape[0] == 1:
        return _single_step_result(m0, P0, la)
    _warn_off_family(params, "ab")
    _, Gam, _ = _slaving(params)
    m_read = _readout_ab(params, ys_, m0)
    return _pair_smoother(params, ys_, m_read, [P0, np.stack(Gam)], la)


def lag1_constant_gain_smoother(params, ys):
    """Slaving-(A) fixed-interval smoother on ``{A≡MC}``: the lag-1 extension.

    Same pair-indexed one-step correction as :func:`constant_gain_smoother`,
    on the lag-1 observed chain (R_n, (Y_{n−1}, Y_n)) with read-out
    ``M_j y_n + (B_j − M_j D_j) y_{n−1} + c_j`` and the same gains W_{jk}.
    Exact on ``{A≡MC}`` (volet B free); coincides with the AB smoother when
    B = MD as well.

    Returns ``(E_x (N,q), Var_x (N,q,q), gamma (N,K), log_lik)``.
    """
    s = params.s
    ys_ = np.asarray(ys, dtype=float).reshape(-1, s)
    m0, P0, la = _first_slice(params, ys_)
    if ys_.shape[0] == 1:
        return _single_step_result(m0, P0, la)
    _warn_off_family(params, "lag1")
    _, Gam, _ = _slaving(params)
    m_read = _readout_lag1(params, ys_, m0)
    return _pair_smoother(params, ys_, m_read, [P0, np.stack(Gam)], la)


def _single_step_result(m0, P0, la):
    """N = 1 degenerate case: smoothing is filtering on the first slice."""
    gamma = np.exp(la - _lse(la))[None, :]
    gamma /= gamma.sum()
    E_x, Var_x = _reweight(gamma, m0[None, ..., 0], P0[None])
    return E_x, Var_x, gamma, float(_lse(la))
