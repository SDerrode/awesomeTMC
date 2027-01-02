#!/usr/bin/env python3
"""
awesometmc/learning/unsupervised.py
============================
Unsupervised (Y-only) EM for the ``{C≡0}`` family (CGOMSM1) — the *exact* EM of the
smoothing companion paper.

Setting
-------
Only the observations ``Y_{1:N}`` are available — neither the regimes ``R``
nor the hidden state ``X`` (contrast with :mod:`awesometmc.learning.semi_supervised`,
where the full couple ``Z = [X; Y]`` is observed). Under ``C≡0`` the Y-chain
is an autonomous switching vector AR(1):

    Y_{n+1} = D_{r_{n+1}} Y_n + b^Y_{r_{n+1}} + V_{n+1},   V ~ N(0, Σ_V(r_{n+1})),

so the identifiable parameters are exactly those of the observed (R, Y)
chain, θ = (P, D_r, b^Y_r, Σ_V(r)); the whole state block (A, B, b^X, Σ_U, Δ)
is a strict nuisance — the Y-likelihood is flat in it.

Exactness
---------
The E-step needs only the smoothed regime pair posteriors, computed *exactly*
in O(N K²) by the forward-backward on the observed chain (the same machinery
as :func:`awesometmc.filter.gss_smoother.regime_smoother` with the ``"c0"`` kernel).
Consequently this EM **is** the exact EM: its iterates coincide with those of
the EM whose E-step enumerates all Kᴺ regime paths (guarded by the tests).
The M-step is a closed-form weighted affine regression per arrival regime.

Conventions
-----------
The likelihood maximized is conditional on the first observation,
log p(y_{2:N} | y_1), and the regime law at n = 1, ω = p(r_1 | y_1), is a free
parameter updated by the smoothed posterior γ_1. The M-step is then the exact
maximizer of the EM auxiliary function, so that the likelihood never decreases.
(With an initial law tied to θ — the stationary one, or π(P) alone — a
closed-form M-step ignores that term and the likelihood can go down.) The
likelihood is linear in ω: its estimate tends to a vertex and carries no more
information than one observation.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
from scipy.cluster.vq import kmeans2

from awesometmc.classes.FMatrix import FMatrix
from awesometmc.classes.GSSParams import GSSParams
from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance
from awesometmc.filter.gss_filter import _log0, _stationary_moments
from awesometmc.filter.gss_smoother import _forward_backward
from awesometmc.learning.semi_supervised import _collapsed, _log_mvn_batch
from awesometmc.learning.supervised import _nearest_spd, _wls

__all__ = ["fit_em_c0", "c0_chain_to_gss", "EMC0Result"]

_log = logging.getLogger("exactIMM.learning.unsupervised")

_WEIGHT_FLOOR = 1e-12  # below this total weight a regime is left untouched


@dataclasses.dataclass(frozen=True)
class EMC0Result:
    """Fitted ``{C≡0}`` chain parameters and diagnostics.

    Attributes
    ----------
    params : GSSParams
        A valid GSS model carrying the fitted chain (P, D_r, b^Y_r, Σ_V(r))
        with a *declared-nuisance* state block (A = B = 0, b^X = 0, Σ_U = I,
        Δ = 0) and the stationary initial law — ready for ``GSSFilter``, the
        smoothers and the LRT. Because of that initial law,
        ``chain_log_likelihood(params, ys, "c0")`` is log p(y_{1:N}) and does not
        give back ``log_liks``.
    P, D, bY, SV : ndarray / lists
        The chain parameters themselves (transition matrix and per-regime
        AR blocks).
    log_liks : list of float
        Conditional log-likelihood log p(y_{2:N} | y_1) at the *start* of each
        iteration (non-decreasing).
    n_iter : int
        Number of EM iterations performed.
    converged : bool
        True when the last increment fell below ``tol``.
    omega : ndarray (K,)
        Fitted regime law at the first instant, p(r_1 | y_1).
    """

    params: GSSParams
    P: np.ndarray
    D: list
    bY: list
    SV: list
    log_liks: list
    n_iter: int
    converged: bool
    omega: np.ndarray


# ---------------------------------------------------------------------------
# Stationary law of the autonomous Y-chain
# ---------------------------------------------------------------------------
def _stationary_pi(P: np.ndarray) -> np.ndarray:
    K = P.shape[0]
    A = np.vstack([P.T - np.eye(K), np.ones((1, K))])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def _chain_stationary(P, D, bY, SV):
    """Per-regime stationary moments of the switching AR(1) Y-chain.

    Returns ``(pi (K,), muY (K,s,1), SigY (K,s,s))``; the moments are NaN when the
    chain has no stationary law.
    """
    K = P.shape[0]
    pi = _stationary_pi(P)
    W = np.zeros((K, K))  # W[j, k] = p(r_n = j | r_{n+1} = k)
    for k in range(K):
        col = pi * P[:, k]
        tot = col.sum()
        W[:, k] = col / tot if tot > 0 else pi
    SV = np.array(SV, dtype=float)
    D, bY = np.array(D, dtype=float), np.array(bY, dtype=float)
    _, m, S = _stationary_moments(W, D, bY.reshape(K, -1), SV)
    if m is None:
        return pi, np.full(bY.shape, np.nan), np.full(SV.shape, np.nan)
    return pi, m[..., None], S


# ---------------------------------------------------------------------------
# E- and M-steps
# ---------------------------------------------------------------------------
def _estep(ys_, omega, P, D, bY, SV):
    """Exact posteriors of the observed chain given y_1, with ω = p(r_1 | y_1):
    (gamma, xi, log p(y_{2:N} | y_1))."""
    N, s = ys_.shape
    K = P.shape[0]
    emis = np.zeros((N - 1, K))
    for k in range(K):
        resid = ys_[1:] - ys_[:-1] @ D[k].T - bY[k].ravel()[None, :]
        emis[:, k] = _log_mvn_batch(resid, np.zeros(s), SV[k])
    return _forward_backward(_log0(omega), _log0(P)[None, :, :] + emis[:, None, :])


def _mstep(ys_, gamma, xi, prev):
    """Closed-form weighted update of (P, D_r, b^Y_r, Σ_V(r)).

    A regime fitted on too few points (Σ_V(r) almost singular on the scale of the data)
    keeps its previous D_r, b^Y_r, Σ_V(r): its likelihood would blow up. The likelihood
    still never decreases (generalized EM)."""
    P_prev, D_prev, bY_prev, SV_prev = prev
    K = gamma.shape[1]
    s = ys_.shape[1]
    P = np.array(P_prev, dtype=float, copy=True)
    counts = xi.sum(axis=0)
    for j in range(K):
        row = counts[j]
        tot = row.sum()
        if tot > _WEIGHT_FLOOR:
            P[j] = row / tot
    D = [np.array(D_prev[k], dtype=float, copy=True) for k in range(K)]
    bY = [np.array(bY_prev[k], dtype=float, copy=True) for k in range(K)]
    SV = [np.array(SV_prev[k], dtype=float, copy=True) for k in range(K)]
    for k in range(K):
        w = xi[:, :, k].sum(axis=1)  # arrival weight of regime k at n+1
        tot = float(w.sum())
        if tot <= _WEIGHT_FLOOR:
            continue
        slope, b, cov = _wls(ys_[:-1], ys_[1:], w)
        if not _collapsed(cov, ys_):
            D[k], bY[k], SV[k] = slope, b.reshape(s, 1), _nearest_spd(cov)
    return P, D, bY, SV


# ---------------------------------------------------------------------------
# Initialisation and public API
# ---------------------------------------------------------------------------
def _kmeans_init(ys_, K, seed):
    """Hard-assignment start: k-means on the standardized lag pairs
    (y_n, y_{n+1}), then one M-step on the one-hot pair posteriors."""
    N = ys_.shape[0]
    feats = np.hstack([ys_[:-1], ys_[1:]])
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-12)
    for attempt in range(5):
        _, labels = kmeans2(feats, K, minit="++", seed=seed + attempt)
        if len(np.unique(labels)) == K:
            break
    # the label of (y_n, y_{n+1}) is the regime of the transition, i.e. r_{n+1}
    labels = np.concatenate([labels[:1], labels])  # length N
    gamma = np.zeros((N, K))
    gamma[np.arange(N), labels] = 1.0
    xi = np.zeros((N - 1, K, K))
    xi[np.arange(N - 1), labels[:-1], labels[1:]] = 1.0
    s = ys_.shape[1]
    prev = (  # kept by a regime with too few points: the law of the whole series
        np.full((K, K), 1.0 / K),
        [np.zeros((s, s)) for _ in range(K)],
        [ys_.mean(axis=0).reshape(s, 1) for _ in range(K)],
        [_nearest_spd(np.atleast_2d(np.cov(ys_, rowvar=False))) for _ in range(K)],
    )
    P, D, bY, SV = _mstep(ys_, gamma, xi, prev)
    P = 0.9 * P + 0.1 / K  # soften the hard counts (no zero transitions)
    P /= P.sum(axis=1, keepdims=True)
    return P, D, bY, SV


def c0_chain_to_gss(P, D, bY, SV, q: int = 1) -> GSSParams:
    """Embed fitted ``{C≡0}`` chain parameters into a valid :class:`GSSParams`.

    The state block is a **declared nuisance** (A = B = 0, b^X = 0, Σ_U = I_q,
    Δ = 0): any choice leaves the Y-likelihood unchanged. The initial law is
    the stationary one (X ⊥ Y at the nuisance block), or N(b^Y, Σ_V) if the chain
    has none.
    """
    K = P.shape[0]
    s = D[0].shape[0]
    _, muY, SigY = _chain_stationary(P, D, bY, SV)
    if np.isnan(muY).any():
        _log.warning("the fitted chain has no stationary law: initial law set to N(b^Y, Sigma_V).")
        muY, SigY = np.array(bY, dtype=float).reshape(muY.shape), np.array(SV, dtype=float)
    fm = FMatrix(
        K,
        q,
        s,
        [np.zeros((q, q)) for _ in range(K)],
        [np.zeros((q, s)) for _ in range(K)],
        [np.zeros((s, q)) for _ in range(K)],
        [np.asarray(D[k], dtype=float) for k in range(K)],
    )
    nc = GSSNoiseCovariance(
        K,
        q,
        s,
        [np.eye(q) for _ in range(K)],
        [np.zeros((q, s)) for _ in range(K)],
        [np.asarray(SV[k], dtype=float) for k in range(K)],
    )
    mu_z0 = [np.vstack([np.zeros((q, 1)), muY[k]]) for k in range(K)]
    Sig_z0 = [
        np.block([[np.eye(q), np.zeros((q, s))], [np.zeros((s, q)), SigY[k]]]) for k in range(K)
    ]
    b_list = [np.vstack([np.zeros((q, 1)), np.asarray(bY[k], dtype=float)]) for k in range(K)]
    return GSSParams(
        K=K,
        q=q,
        s=s,
        P=np.asarray(P, dtype=float),
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=mu_z0,
        Sigma_z0_list=Sig_z0,
        b_list=b_list,
    )


def fit_em_c0(
    ys,
    K: int,
    *,
    theta0=None,
    max_iter: int = 100,
    tol: float = 1e-6,
    seed: int = 0,
) -> EMC0Result:
    """Exact EM for the ``{C≡0}`` family from Y-only data, O(N K²) per pass.

    Parameters
    ----------
    ys : array-like (N, s)
        Observations, N >= 3.
    K : int
        Number of regimes.
    theta0 : tuple (P, D, bY, SV), optional
        Starting chain parameters (lists of per-regime arrays). Defaults to a
        k-means hard-assignment start on the lag pairs. The regime law ω at
        the first instant always starts uniform.
    max_iter, tol : EM stopping rule on the increment of log p(y_{2:N} | y_1).
    seed : int
        Seed of the k-means start (unused when ``theta0`` is given).

    Returns
    -------
    EMC0Result
        Fitted chain parameters, an embedding ``GSSParams`` and diagnostics.
    """
    ys_ = np.asarray(ys, dtype=float)
    ys_ = ys_.reshape(ys_.shape[0], -1)
    if len(ys_) < 3:
        raise ValueError(f"fit_em_c0 needs at least 3 observations, got {len(ys_)}.")
    theta = theta0 if theta0 is not None else _kmeans_init(ys_, K, seed)
    omega = np.full(K, 1.0 / K)
    log_liks: list[float] = []
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        gamma, xi, ll = _estep(ys_, omega, *theta)
        log_liks.append(float(ll))
        omega, theta = gamma[0], _mstep(ys_, gamma, xi, theta)
        if len(log_liks) >= 2 and abs(log_liks[-1] - log_liks[-2]) < tol:
            converged = True
            break
    P, D, bY, SV = theta
    return EMC0Result(
        params=c0_chain_to_gss(P, D, bY, SV),
        P=np.asarray(P, dtype=float),
        D=[np.asarray(d, dtype=float) for d in D],
        bY=[np.asarray(b, dtype=float) for b in bY],
        SV=[np.asarray(v, dtype=float) for v in SV],
        log_liks=log_liks,
        n_iter=n_iter,
        converged=converged,
        omega=omega,
    )
