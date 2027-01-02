#!/usr/bin/env python3
"""
awesometmc/learning/semi_supervised.py
================================
Semi-supervised estimation of a GSS model from (X, Y) data — *the regime
sequence R is unknown*.

Approach
--------
The model is treated as an HMM where:
  - hidden state                    : R_n  ∈ {0, …, K-1}
  - observation at step n+1         : the pair (Z_n, Z_{n+1})  (Z = [X; Y])
  - emission                        : N(F(k) Z_n + b(k), Σ_W(k))
  - transition                      : the Markov matrix P

Parameters are estimated by **Expectation-Maximisation** (Baum-Welch):

  E-step   forward / backward in log-domain → posteriors γ_n(k), ξ_n(j,k)
           and log-likelihood log p(Z_{0:N})

  M-step   closed-form weighted updates of P, π₀, F(k), b(k), Σ_W(k)
           (weighted OLS with weights γ_{n+1}(k))

By default the optional AB constraint (and Δ=0) is applied **only once**, at
the end of an unconstrained EM: each regime is refitted by weighted maximum
likelihood under the constraint, with the final posteriors γ_n(k) as weights.

With ``--constraint-each-iter`` this constrained fit is the M-step itself: the
constraint holds throughout the optimisation, and the result is a (local)
maximum of the likelihood under the constraint. The starting point satisfies the
constraint too, and the likelihood never decreases.

Initialisation
--------------
A hard regime assignment is fed to the supervised OLS to get F(k), b(k),
Σ_W(k), and P.  Multiple random restarts are run (`--n-inits`, default 10); the
one with the highest final log-likelihood is kept.  They use in turn two starts:
blocks of consecutive steps with random regimes, which suit regimes that last, and
k-means on the first differences ΔZ_n = Z_{n+1} − Z_n, which suits regimes that
alternate quickly.  Each start can miss the best solution where the other finds it.

After convergence regimes are reordered by the first diagonal entry of A
(descending) to mitigate label-switching across runs.

Usage
-----
    python -m awesometmc.learning.semi_supervised <csv> -K <K> [OPTIONS]

Options
-------
    csv                    Path to the CSV (columns n, x_*, y_*).  If 'r' is
                           present it is *ignored*.
    -K, --K                Number of regimes (required)
    --constraint ab   Fit under the AB constraint
    --delta-zero           Force Δ(k)=0
    --constraint-each-iter Apply the constraint at every M-step;
                           otherwise it is applied only once at the end of EM
    --n-inits              Number of random restarts (default 10)
    --max-iter             Maximum EM iterations per run (default 100)
    --tol                  Convergence tolerance on Δ log L (default 1e-5)
    --seed                 Random seed of the restarts
    --output PATH          Output .py path (default: <model name>.py in the current
                           directory; an existing file is then not overwritten)
    --model-name NAME      File / class base name
    -v, --verbose          Print per-iteration log-likelihood
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.linalg import solve_triangular

from awesometmc.filter.gss_smoother import _forward_backward
from awesometmc.learning.supervised import (
    _fit_ab,
    _fit_regime,
    _nearest_spd,
    _output_path,
    _read_csv,
    _save_model,
    _spd_noise_blocks,
    _wls,
)

__all__ = ["fit_semi_supervised"]

_log = logging.getLogger("awesomeTMC.learning.semi_supervised")

_LOG_FLOOR = 1e-300  # avoids log(0) in transition / initial probabilities


# ---------------------------------------------------------------------------
# Multivariate-normal log-pdf (vectorised, Cholesky-based)
# ---------------------------------------------------------------------------


def _log_mvn_batch(X: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """
    log N(x_i; mu, Sigma) for each row x_i of X.

    Parameters
    ----------
    X     : (N, d)
    mu    : (d,) or (d, 1)
    Sigma : (d, d)  symmetric positive-definite

    Returns
    -------
    (N,) array of log-densities.
    """
    N, d = X.shape
    mu = mu.reshape(-1)
    diff = X - mu[None, :]  # (N, d)
    try:
        L = np.linalg.cholesky(Sigma)
    except np.linalg.LinAlgError:
        # Tiny ridge as last resort
        L = np.linalg.cholesky(Sigma + 1e-8 * np.eye(d))
    # Solve L y = diff^T  →  y has shape (d, N)
    y = solve_triangular(L, diff.T, lower=True, check_finite=False)
    quad = (y * y).sum(axis=0)  # (N,)
    log_det = 2.0 * np.log(np.diag(L)).sum()
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)


# ---------------------------------------------------------------------------
# Forward / backward in log-domain
# ---------------------------------------------------------------------------


def _compute_log_emissions(
    Z: np.ndarray,  # (N, dim_z)
    F_list: list[np.ndarray],
    b_list: list[np.ndarray],
    SigW_list: list[np.ndarray],
) -> np.ndarray:
    """
    Compute ``log_emis[n-1, k] = log N(Z_n; F(k) Z_{n-1} + b(k), Σ_W(k))``
    for n = 1, …, N-1.

    Returns array of shape (N-1, K).
    """
    N, dim_z = Z.shape
    K = len(F_list)
    log_emis = np.empty((N - 1, K))
    Z_prev = Z[:-1]
    Z_curr = Z[1:]
    for k in range(K):
        # Predicted mean for each transition: F Z_{n-1} + b
        means = Z_prev @ F_list[k].T + b_list[k].reshape(-1)[None, :]  # (N-1, d)
        log_emis[:, k] = _log_mvn_batch(Z_curr - means, np.zeros(dim_z), SigW_list[k])
    return log_emis


# ---------------------------------------------------------------------------
# Constraint projection (delta_zero + AB) without data
# ---------------------------------------------------------------------------


def _apply_constraints(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    SU: np.ndarray,
    Dt: np.ndarray,
    SV: np.ndarray,
    q: int,
    s: int,
    constraint: str | None,
    delta_zero: bool,
    where: str = "M-step",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply optional Δ=0 and AB projection to one regime's blocks.

    The AB constraint is normally fitted from the data by :func:`_fit_ab`; this
    projection of given blocks is the fallback when a regime has too little
    data for it (b and Σ_U are then left as they are).

    Parameters
    ----------
    where : str — short tag inserted in warning messages ("M-step", "post-hoc").
    """
    if delta_zero:
        Dt = np.zeros((q, s))
    SU, Dt, SV = _spd_noise_blocks(SU, Dt, SV, delta_zero)

    if constraint == "ab":
        from awesometmc.utils.ab_constraint import compute_AB

        try:
            A, B = compute_AB(C, D, Dt, SV)
        except ValueError as exc:
            _log.warning(
                "AB projection failed in %s: %s — keeping unconstrained A, B.",
                where,
                exc,
            )
    return A, B, C, D, SU, Dt, SV


# ---------------------------------------------------------------------------
# Weighted M-step for one regime
# ---------------------------------------------------------------------------


def _collapsed(SigW: np.ndarray, Z: np.ndarray, rel: float = 1e-6) -> bool:
    """True when a regime noise covariance is (nearly) singular on the scale of
    the data (each component in units of its standard deviation): the regime was
    fitted on too few points and its likelihood blows up."""
    sd = Z.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return float(np.linalg.eigvalsh(0.5 * (SigW + SigW.T) / np.outer(sd, sd)).min()) < rel


def _weighted_fit(
    Z_curr: np.ndarray,  # (N-1, dim_z)  Z_n
    Z_next: np.ndarray,  # (N-1, dim_z)  Z_{n+1}
    w: np.ndarray,  # (N-1,)        γ_{n+1}(k)
    q: int,
    s: int,
    constraint: str | None,
    delta_zero: bool,
    floor_w: float = 1e-12,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,  # A, B, C, D
    np.ndarray,
    np.ndarray,
    np.ndarray,  # SigU, Delta, SigV
    np.ndarray,  # b
]:
    """
    Weighted maximum-likelihood fit for one regime: least squares, or :func:`_fit_ab`
    under the AB constraint.

    Returns the same 8-tuple as :func:`awesometmc.learning.supervised._fit_regime`.
    """
    dim_z = Z_curr.shape[1]
    Wsum = w.sum()
    if constraint == "ab" and Wsum >= floor_w:
        try:
            return _fit_ab(Z_curr, Z_next, np.clip(w, 0.0, None), q, s, delta_zero)
        except ValueError:
            pass  # singular Σ_V: unconstrained fit below, with a warning
    if Wsum < floor_w:
        # Degenerate regime — return identity dynamics with the variance of the data
        _log.warning("Regime has total weight ≈ 0; resetting to identity dynamics.")
        F = np.eye(dim_z)
        b = np.zeros((dim_z, 1))
        SigW = _nearest_spd(np.cov(Z_curr, rowvar=False))
    else:
        F, b, SigW = _wls(Z_curr, Z_next, np.clip(w, 0.0, None))
        b = b.reshape(dim_z, 1)

    A = F[:q, :q]
    B = F[:q, q:]
    C = F[q:, :q]
    D = F[q:, q:]
    SU = SigW[:q, :q]
    Dt = SigW[:q, q:]
    SV = SigW[q:, q:]

    A, B, C, D, SU, Dt, SV = _apply_constraints(
        A,
        B,
        C,
        D,
        SU,
        Dt,
        SV,
        q,
        s,
        constraint,
        delta_zero,
        where="M-step",
    )

    return A, B, C, D, SU, Dt, SV, b


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------


def _initialize_kmeans(
    Z: np.ndarray,
    K: int,
    seed: int,
) -> np.ndarray:
    """
    K-means on the first differences ΔZ_n = Z_{n+1} − Z_n.

    Returns
    -------
    R_init : (N,) int — hard regime assignment for each time step.
             R_init[n+1] = cluster of ΔZ_n; R_init[0] = R_init[1].
    """
    N, dim_z = Z.shape
    dZ = Z[1:] - Z[:-1]
    # kmeans2: k-means with k++ init for reproducibility across seeds
    try:
        _, labels = kmeans2(dZ, K, seed=seed, minit="++", missing="warn")
    except Exception:
        # Fallback to random init if k-means++ collapses
        _, labels = kmeans2(dZ, K, seed=seed, minit="random", missing="warn")

    R_init = np.empty(N, dtype=int)
    R_init[1:] = labels
    R_init[0] = int(labels[0])

    # If a regime ends up empty, randomly reassign one sample
    rng = np.random.default_rng(seed)
    for k in range(K):
        if (R_init == k).sum() == 0:
            j = rng.integers(N)
            R_init[j] = k
    return R_init


def _initialize_blocks(Z: np.ndarray, K: int, seed: int) -> np.ndarray:
    """Hard assignment (N,) of blocks of consecutive steps to regimes drawn at random,
    each regime getting the same number of blocks (up to one)."""
    N = len(Z)
    length = max(1, min(25, N // (4 * K)))  # 25 steps, less on a short series
    blocks = np.random.default_rng(seed).permutation(np.arange(-(-N // length)) % K)
    return np.repeat(blocks, length)[:N]


def _identity_start(Z, q, s, constraint=None, delta_zero=False):
    """(F, b, Σ_W) given to a regime with too few points for a fit: F = I, b = 0 and a
    noise as large as the data; with a constraint, its projection, centred on the data."""
    mean = Z.mean(axis=0).reshape(q + s, 1)
    F = np.eye(q + s)
    S = _nearest_spd(1.1 * np.cov(Z, rowvar=False))
    if constraint is not None or delta_zero:
        A, B, C, D, SU, Dt, SV = _apply_constraints(
            F[:q, :q], F[:q, q:], F[q:, :q], F[q:, q:], S[:q, :q], S[:q, q:], S[q:, q:],
            q, s, constraint, delta_zero, where="start",
        )  # fmt: skip
        F, S = np.block([[A, B], [C, D]]), np.block([[SU, Dt], [Dt.T, SV]])
    return F, mean - F @ mean, S


def _initialize_params_from_R(
    R: np.ndarray,
    Z: np.ndarray,
    K: int,
    q: int,
    s: int,
    constraint: str | None = None,
    delta_zero: bool = False,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],  # F, b, SigW
    np.ndarray,
    np.ndarray,  # P, pi0
    list[np.ndarray],
    list[np.ndarray],  # mu_z0, Sigma_z0
]:
    """
    Run a quick supervised OLS on the hard assignment R to seed EM.

    Falls back to :func:`_identity_start` for regimes that lack data.
    """
    dim_z = q + s
    N = Z.shape[0]
    xs = Z[:, :q]
    ys = Z[:, q:]

    # P from transition counts (with Laplace smoothing for missing rows)
    P = np.zeros((K, K))
    for n in range(N - 1):
        P[R[n], R[n + 1]] += 1
    row_sums = P.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    P = P / row_sums
    # Replace any all-zero row with uniform
    for k in range(K):
        if P[k].sum() == 0.0:
            P[k] = np.ones(K) / K

    # π_0: empirical regime frequencies (with mild smoothing)
    counts = np.array([(R == k).sum() for k in range(K)], dtype=float)
    pi0 = (counts + 1.0) / (counts.sum() + K)

    # F, b, Σ_W via supervised OLS per regime
    F_list, b_list, SigW_list = [], [], []
    mu_z0_list, Sigma_z0_list = [], []

    Z_global_mean = Z.mean(axis=0).reshape(dim_z, 1)
    Z_global_cov = _nearest_spd(np.cov(Z, rowvar=False))

    for k in range(K):
        mask = R[1:] == k
        idx = np.where(mask)[0]
        if idx.size >= dim_z + 1:
            Z_curr = Z[idx]
            Z_next = Z[idx + 1]
            A, B, C, D, SU, Dt, SV, b = _fit_regime(Z_curr, Z_next, q, s, constraint, delta_zero)
            F = np.block([[A, B], [C, D]])
            SigW = np.block([[SU, Dt], [Dt.T, SV]])
        if idx.size < dim_z + 1 or _collapsed(SigW, Z):  # a tiny cluster
            F, b, SigW = _identity_start(Z, q, s, constraint, delta_zero)
        F_list.append(F)
        b_list.append(b)
        SigW_list.append(SigW)

        # μ_z0, Σ_z0: per-regime sample moments, fallback to global
        in_k = R == k
        if in_k.sum() >= 2:
            Z_k = Z[in_k]
            mu_z0_list.append(Z_k.mean(axis=0).reshape(dim_z, 1))
            Sigma_z0_list.append(_nearest_spd(np.cov(Z_k, rowvar=False)))
        else:
            mu_z0_list.append(Z_global_mean.copy())
            Sigma_z0_list.append(Z_global_cov.copy())

    return F_list, b_list, SigW_list, P, pi0, mu_z0_list, Sigma_z0_list


# ---------------------------------------------------------------------------
# One EM run
# ---------------------------------------------------------------------------


def _e_step(Z, P, pi0, mu_z0_list, Sigma_z0_list, F_list, b_list, SigW_list):
    """Regime posteriors gamma (N, K), xi (N-1, K, K) and log L of the model on Z."""
    log_P = np.log(np.clip(P, _LOG_FLOOR, None))
    log_pi0 = np.log(np.clip(pi0, _LOG_FLOOR, None))
    # Initial-state emission term: log N(Z_0; μ_z0(k), Σ_z0(k))
    log_init = np.array(
        [float(_log_mvn_batch(Z[0:1], m, S)[0]) for m, S in zip(mu_z0_list, Sigma_z0_list)]
    )
    log_emis = _compute_log_emissions(Z, F_list, b_list, SigW_list)  # (N-1, K)
    return _forward_backward(log_pi0 + log_init, log_P[None, :, :] + log_emis[:, None, :])


def _em_run(
    Z: np.ndarray,
    K: int,
    q: int,
    s: int,
    init_seed: int,
    constraint: str | None,
    delta_zero: bool,
    max_iter: int,
    tol: float,
    verbose: bool,
    constraint_each_iter: bool = False,
    start: str = "kmeans",
) -> tuple[dict, dict]:
    """
    Single EM run from one initialisation.

    Parameters
    ----------
    constraint_each_iter : bool
        If True, apply the constraint (Δ=0 and/or AB) at every M-step.
        If False (default), run EM unconstrained and refit once under the
        constraint with the final posteriors.
    start : 'kmeans' | 'blocks'
        See "Initialisation" in the module docstring.

    Returns
    -------
    params : dict   — same keys as fit_supervised
    info   : dict   — {log_lik, log_lik_history, n_iter, converged, init_seed,
             n_unfitted (regimes left at the fallback start)};
             ``log_lik`` is that of the returned model, ``log_lik_history`` that of the
             EM iterates (before the final refit of the initial law and the constraint)
    """
    dim_z = q + s
    N = Z.shape[0]

    log_lik_history: list[float] = []
    converged = False
    # When constraint_each_iter is False, run unconstrained inside the EM loop; the
    # constraint is applied once at the end.
    ms_constraint = constraint if constraint_each_iter else None
    ms_delta_zero = delta_zero if constraint_each_iter else False

    # --- Init ---
    init = _initialize_blocks if start == "blocks" else _initialize_kmeans
    R_init = init(Z, K, seed=init_seed)
    (F_list, b_list, SigW_list, P, pi0, mu_z0_list, Sigma_z0_list) = _initialize_params_from_R(
        R_init, Z, K, q, s, ms_constraint, ms_delta_zero
    )

    for it in range(max_iter):
        gamma, xi, log_lik = _e_step(
            Z, P, pi0, mu_z0_list, Sigma_z0_list, F_list, b_list, SigW_list
        )

        log_lik_history.append(log_lik)
        if verbose:
            print(f"  iter {it:3d}   log L = {log_lik:.4f}")

        # Convergence check
        if it > 0:
            delta = log_lik - log_lik_history[-2]
            if abs(delta) < tol:
                converged = True
                break

        # M-step

        # P: row-normalised transition counts
        denom = gamma[:-1].sum(axis=0)  # (K,)
        denom_safe = np.where(denom > _LOG_FLOOR, denom, 1.0)
        P_new = xi.sum(axis=0) / denom_safe[:, None]
        # Sanitise
        P_new = np.clip(P_new, _LOG_FLOOR, 1.0)
        P_new = P_new / P_new.sum(axis=1, keepdims=True)
        # If a row had no support, replace with previous row
        for k in range(K):
            if denom[k] <= _LOG_FLOOR:
                P_new[k] = P[k]
        P = P_new

        # π_0
        pi0 = gamma[0] / gamma[0].sum()

        # F(k), b(k), Σ_W(k) — weighted per regime
        Z_curr = Z[:-1]
        Z_next = Z[1:]
        for k in range(K):
            w_k = gamma[1:, k]  # γ_{n+1}(k) for n=0..N-2
            A, B, C, D, SU, Dt, SV, b_k = _weighted_fit(
                Z_curr, Z_next, w_k, q, s, ms_constraint, ms_delta_zero
            )
            if _collapsed(np.block([[SU, Dt], [Dt.T, SV]]), Z):
                # too few points behind this regime: its near-singular Sigma_W would
                # inflate log L; keep its parameters (a generalized-EM step)
                continue
            F_list[k] = np.block([[A, B], [C, D]])
            SigW_list[k] = np.block([[SU, Dt], [Dt.T, SV]])
            b_list[k] = b_k

    # μ_z0(k), Σ_z0(k): regime moments of Z weighted by the final γ_n(k). Set once,
    # after the loop: they enter the likelihood only through the Z_0 term, so
    # refitting them inside the loop is not an M-step and could lower log L.
    for k in range(K):
        w = gamma[:, k]
        denom_k = w.sum()
        if denom_k > _LOG_FLOOR:
            mu = (w[:, None] * Z).sum(axis=0) / denom_k
            centered = Z - mu
            cov = (centered.T @ (w[:, None] * centered)) / denom_k
            if _collapsed(cov, Z):
                # the regime holds (almost) one point: its singular law would inflate
                # the Z_0 term of log L, on which the best run is chosen
                continue
            mu_z0_list[k] = mu.reshape(dim_z, 1)
            Sigma_z0_list[k] = _nearest_spd(cov)

    # regimes never fitted: they still have the parameters of the fallback start
    F_id, _, _ = _identity_start(Z, q, s, ms_constraint, ms_delta_zero)
    n_unfitted = sum(np.array_equal(F, F_id) for F in F_list)

    # ----- Decompose final F / Σ_W into A,B,C,D / Σ_U,Δ,Σ_V -----
    # When constraint_each_iter is False and (constraint or delta_zero) is
    # set, apply the constraint here, ONCE, with the final posteriors.
    apply_post_hoc = (not constraint_each_iter) and (constraint is not None or delta_zero)
    A_list, B_list, C_list, D_list = [], [], [], []
    SU_list, Dt_list, SV_list = [], [], []
    for k in range(K):
        F = F_list[k]
        S = SigW_list[k]
        A = F[:q, :q]
        B = F[:q, q:]
        C = F[q:, :q]
        D = F[q:, q:]
        SU = S[:q, :q]
        Dt = S[:q, q:]
        SV = S[q:, q:]
        if apply_post_hoc and constraint == "ab":
            fit = _weighted_fit(Z[:-1], Z[1:], gamma[1:, k], q, s, constraint, delta_zero)
            refitted = not _collapsed(np.block([[fit[4], fit[5]], [fit[5].T, fit[6]]]), Z)
        else:
            refitted = False
        if refitted:
            A, B, C, D, SU, Dt, SV, b_list[k] = fit
        elif apply_post_hoc:  # Δ = 0 only, or a regime with too few points to refit
            A, B, C, D, SU, Dt, SV = _apply_constraints(
                A,
                B,
                C,
                D,
                SU,
                Dt,
                SV,
                q,
                s,
                constraint,
                delta_zero,
                where="post-hoc",
            )
        A_list.append(A)
        B_list.append(B)
        C_list.append(C)
        D_list.append(D)
        SU_list.append(SU)
        Dt_list.append(Dt)
        SV_list.append(SV)
        F_list[k] = np.block([[A, B], [C, D]])
        SigW_list[k] = np.block([[SU, Dt], [Dt.T, SV]])

    # log L of the model returned: the steps after the loop have changed it
    log_lik = _e_step(Z, P, pi0, mu_z0_list, Sigma_z0_list, F_list, b_list, SigW_list)[2]

    params = {
        "K": K,
        "q": q,
        "s": s,
        "P": P,
        "A_list": A_list,
        "B_list": B_list,
        "C_list": C_list,
        "D_list": D_list,
        "Sigma_U_list": SU_list,
        "Delta_list": Dt_list,
        "Sigma_V_list": SV_list,
        "pi0": pi0,
        "mu_z0_list": mu_z0_list,
        "Sigma_z0_list": Sigma_z0_list,
        "b_list": b_list,
    }
    info = {
        "log_lik": log_lik,
        "log_lik_history": log_lik_history,
        "n_iter": len(log_lik_history),
        "converged": converged,
        "init_seed": init_seed,
        "n_unfitted": n_unfitted,
    }
    return params, info


# ---------------------------------------------------------------------------
# Label-switching mitigation
# ---------------------------------------------------------------------------


def _reorder_regimes(params: dict) -> dict:
    """Reorder regimes by A[0,0] (descending) for canonical labelling."""
    K = params["K"]
    keys_per_regime = [
        "A_list",
        "B_list",
        "C_list",
        "D_list",
        "Sigma_U_list",
        "Delta_list",
        "Sigma_V_list",
        "mu_z0_list",
        "Sigma_z0_list",
        "b_list",
    ]
    order = sorted(range(K), key=lambda k: -params["A_list"][k][0, 0])
    perm = np.array(order)

    new = dict(params)
    for key in keys_per_regime:
        new[key] = [params[key][order[k]] for k in range(K)]
    # P: rows and columns permuted
    P_old = params["P"]
    new["P"] = P_old[np.ix_(perm, perm)]
    # π_0
    new["pi0"] = params["pi0"][perm]
    return new


# ---------------------------------------------------------------------------
# Public API: multi-start fit
# ---------------------------------------------------------------------------


def fit_semi_supervised(
    xs: np.ndarray,
    ys: np.ndarray,
    K: int,
    *,
    constraint: str | None = None,
    delta_zero: bool = False,
    constraint_each_iter: bool = False,
    n_inits: int = 10,
    max_iter: int = 100,
    tol: float = 1e-5,
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[dict, dict]:
    """
    Estimate GSS parameters from (X, Y) data — the regime sequence is hidden.

    Parameters
    ----------
    xs, ys : ndarrays of shape (N, q) and (N, s)
    K      : int — number of regimes
    constraint : None | 'ab'
        If ``'ab'``, fit under A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D.
    delta_zero : if True, force Δ(k)=0.
    constraint_each_iter : bool, default False
        If True, apply ``constraint`` and ``delta_zero`` at *every* M-step.
        If False (default), EM runs unconstrained and each regime is refitted
        **once** under the constraint, with the final posteriors as weights.
    n_inits  : number of independent EM runs; they start in turn from random blocks
               of steps and from k-means (see the module docstring).  Use at least 2.
    max_iter : maximum EM iterations per run.
    tol      : convergence threshold on |Δ log L|.
    seed     : base random seed (the seed of each run is derived from it).
    verbose  : print per-iteration log-likelihood.

    Returns
    -------
    params : dict  — best-likelihood parameter set (regimes reordered)
    info   : dict  — {best_log_lik, best_init_seed, all_log_liks (list[float]),
                      all_n_iters (list[int]), all_converged (list[bool])}

    Notes
    -----
    Under ``constraint="ab"`` the M-step has a closed form (two regressions, see
    :func:`awesometmc.learning.supervised._fit_ab`), so that the log-likelihood
    is non-decreasing in both modes. ``best_log_lik`` and ``all_log_liks`` are those
    of the models each run would return (constraint and final initial law included), and
    the best run is chosen on them; ``log_lik_history`` is that of the EM iterates.
    """
    if constraint not in (None, "ab"):
        raise ValueError(f"constraint must be None or 'ab', got {constraint!r}")
    q = xs.shape[1]
    s = ys.shape[1]
    Z = np.hstack([xs, ys])

    rng = np.random.default_rng(seed)
    init_seeds = rng.integers(low=0, high=2**31 - 1, size=n_inits).tolist()

    best_params: dict | None = None
    best_info: dict | None = None
    all_logL = []
    all_iters = []
    all_conv = []

    for run, s_init in enumerate(init_seeds):
        if verbose:
            print(f"\n=== EM run {run + 1}/{n_inits}  (init_seed={s_init}) ===")
        try:
            params, info = _em_run(
                Z,
                K,
                q,
                s,
                s_init,
                constraint,
                delta_zero,
                max_iter,
                tol,
                verbose,
                constraint_each_iter=constraint_each_iter,
                start="kmeans" if run % 2 else "blocks",
            )
        except (np.linalg.LinAlgError, ValueError) as exc:
            _log.warning("EM run %d failed (%s) — skipping.", run + 1, exc)
            continue

        all_logL.append(info["log_lik"])
        all_iters.append(info["n_iter"])
        all_conv.append(info["converged"])

        if best_info is None or info["log_lik"] > best_info["log_lik"]:
            best_params = params
            best_info = info

    if best_params is None:
        raise RuntimeError("All EM runs failed.  Try lowering K, increasing N, or changing seed.")

    if best_info["n_unfitted"]:
        _log.warning(
            "%d of the %d regimes had too few points for a fit: F = I and the covariance of "
            "the data stand in for an estimate. Lower K or give more data.",
            best_info["n_unfitted"],
            K,
        )

    if not best_info["converged"]:
        _log.warning(
            "The best EM run had not converged after %d iterations: its estimate may be far "
            "from the maximum of the likelihood. Raise max_iter or n_inits.",
            best_info["n_iter"],
        )

    # Canonical regime ordering
    best_params = _reorder_regimes(best_params)

    return best_params, {
        "best_log_lik": best_info["log_lik"],
        "best_init_seed": best_info["init_seed"],
        "best_n_iter": best_info["n_iter"],
        "best_converged": best_info["converged"],
        "all_log_liks": all_logL,
        "all_n_iters": all_iters,
        "all_converged": all_conv,
        "log_lik_history": best_info["log_lik_history"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m awesometmc.learning.semi_supervised",
        description=(
            "Estimate a GSS model from (X, Y) data when the regime "
            "sequence R is unknown.  Uses Baum-Welch EM with multiple "
            "random restarts."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "csv",
        metavar="CSV",
        help="Path to the CSV (columns n, x_0, …, y_0, …; a column r is ignored).",
    )
    p.add_argument("-K", "--K", type=int, required=True, metavar="K", help="Number of regimes.")
    p.add_argument(
        "--constraint",
        choices=["ab"],
        default=None,
        metavar="TARGET",
        help="Fit under A = Δ Σ_V⁻¹ C, "
        "B = Δ Σ_V⁻¹ D.  By default applied once at the end of EM; "
        "with --constraint-each-iter applied at every M-step.",
    )
    p.add_argument(
        "--delta-zero",
        action="store_true",
        help="Force Δ(k)=0.",
    )
    p.add_argument(
        "--constraint-each-iter",
        action="store_true",
        dest="constraint_each_iter",
        help="Apply --constraint / --delta-zero at every M-step.  Default: apply once at the end.",
    )
    p.add_argument("--n-inits", type=int, default=10, metavar="N", help="Number of EM restarts.")
    p.add_argument(
        "--max-iter", type=int, default=100, metavar="N", help="Maximum EM iterations per run."
    )
    p.add_argument(
        "--tol", type=float, default=1e-5, metavar="EPS", help="Convergence threshold on |Δ log L|."
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="SEED",
        help="Base random seed of the restarts.",
    )
    p.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Output .py file (default: <model name>.py in the current directory).",
    )
    p.add_argument(
        "--model-name",
        default=None,
        metavar="NAME",
        help="File / class base name (default: model_em_K<K>_q<q>_s<s>).",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="Print per-iteration log-likelihood."
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-8s %(name)s — %(message)s",
        stream=sys.stdout,
    )

    csv_path = pathlib.Path(args.csv).resolve()
    if not csv_path.exists():
        print(f"Error: CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    try:
        _, xs, ys, _, q, s = _read_csv(csv_path, need_r=False)
    except ValueError as exc:
        print(f"Error reading CSV: {exc}", file=sys.stderr)
        sys.exit(1)

    N = xs.shape[0]
    K = args.K
    if args.verbose:
        print(f"Data: N={N}, q={q}, s={s}, K={K}")
    out_path = _output_path(args, f"model_em_K{K}_q{q}_s{s}")

    try:
        params, info = fit_semi_supervised(
            xs,
            ys,
            K,
            constraint=args.constraint,
            delta_zero=args.delta_zero,
            constraint_each_iter=args.constraint_each_iter,
            n_inits=args.n_inits,
            max_iter=args.max_iter,
            tol=args.tol,
            seed=args.seed,
            verbose=args.verbose,
        )
    except RuntimeError as exc:
        print(f"Estimation failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nBest log L     : {info['best_log_lik']:.4f}")
    print(f"Best init seed : {info['best_init_seed']}")
    print(
        f"Iterations     : {info['best_n_iter']} "
        f"({'converged' if info['best_converged'] else 'max-iter reached'})"
    )
    print(f"All log Ls     : {[f'{x:.2f}' for x in info['all_log_liks']]}")

    _save_model(
        params,
        args,
        out_path,
        csv_path,
        em_note=f"(semi-supervised EM, K={K}, log L={info['best_log_lik']:.4f}, "
        f"{info['best_n_iter']} iters)",
    )


if __name__ == "__main__":
    main()
