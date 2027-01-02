#!/usr/bin/env python3
"""
awesometmc/filter/gss_filter.py
========================
Switching filter for the GSS model, with three operating modes.

Modes
-----

``mode="ngh_kf"`` — exact constant-gain filter under the AB constraint
    Under the AB constraint A(k) = Δ(k) Σ_V(k)⁻¹ C(k), B(k) = Δ(k) Σ_V(k)⁻¹ D(k)
    (see :mod:`awesometmc.utils.ab_constraint`), the state is slaved to the current
    observation, so the mode-conditional posterior collapses on the current
    regime and observation alone:

        p(X_{n+1} | r_{n+1}, y_{1:n+1}) = p(X_{n+1} | r_{n+1}, y_{n+1})

    Consequently the per-regime moments

        µ(k) := E[Z_n | r_n = k]          (constant in n under stationarity)
        P(k) := Var[Z_n | r_n = k]        (constant in n under stationarity)

    are **observation-free** and depend only on the model parameters and on the
    **stationary distribution π_∞** of the regime chain. They are pre-computed
    once at construction, so the recursion propagates no covariance:

      Step (I)   regime moments = pre-computed constants;
      Step (II)  mode-probability update via pair-conditional likelihoods;
      Step (III) mode-conditional Kalman update against the constant
                 moments of regime k;
      Step (IV)  combination using π_{n+1}(k).

    Exact when the AB constraint holds **and** the stated Gaussian initial law
    has the stationary moments, i.e. ``pi0`` = π_∞ and Z_1 | r_1 = k ~
    N(µ(k), Σ(k)): the first step uses these moments and ignores ``pi0``,
    ``mu_z0`` and ``Sigma_z0``. (Under AB, the stationary law of Z_n given
    r_n = k is in general a Gaussian mixture over the regime history, with
    moments µ(k), Σ(k); it is not this Gaussian law.) For another initial law,
    use ``mode="gpb2"``, which is exact on AB models whatever the initial law.
    A ``RuntimeWarning`` is emitted at construction when the relative AB
    residual exceeds ``AB_TOL``.

``mode="gpb2"`` — generalised pseudo-Bayesian, order 2
    Keeps one Gaussian per current regime; each step expands to the K² regime
    pairs (previous, current), runs K² exact-observation Kalman updates, then
    collapses back to K by merging over the previous regime.

    Exact, whatever the initial law, when C(k) (A(j) − M(j) C(j)) = 0 for every
    ordered regime pair (j, k), with M(j) = Δ(j) Σ_V(j)⁻¹ (cross-annihilation),
    and only then under the non-degeneracy assumption (G) of
    :mod:`awesometmc.utils.exactness`; this region contains the C = 0 models and the
    AB models. For a scalar state it reads "C = 0 at every regime, or
    A = M C at every regime": mixing the two conditions regime by regime is
    NOT exact. Elsewhere GPB2 is an approximation, the only loss being the
    depth-2 collapse. It carries K² Riccati updates per step, so unlike
    ``ngh_kf`` its cost grows with the state dimension.

    This is the mode to use on any model that violates AB. It mirrors, step for
    step, the batch reference implementation
    :func:`awesometmc.experiments.reference_filters.gpb2_filter`, against which it is
    validated to machine precision.

    It is also the only mode that accepts parameters indexed by the regime pair
    (r_n, r_{n+1}) (:class:`~awesometmc.classes.PairGSSParams.PairGSSParams`): the
    expansion to the K² pairs then reads F(j, k), b(j, k), G(j, k) and Σ_W(j, k)
    instead of the arrival-indexed F(k), b(k), G(k), Σ_W(k), at the same cost. On
    such a model it is exact when C(j, k) = 0 for every pair (the pair-dependent
    CGOMSM of Abbassi et al., 2015; ``PairGSSParams.is_cgo()``), whatever the
    initial law. The exactness region stated above for C ≠ 0 was established for
    arrival-indexed parameters only.

``mode="cgo"`` — exact filter of the models whose observation does not read the state
    For models with C = 0 (CGOMSM1; C(j, k) = 0 for every pair when the
    parameters are indexed by the regime pair), Y_{n+1} given (r_n, r_{n+1}, y_n)
    does not depend on X, so (R, Y) is a Markov chain and, with
    M = Δ Σ_V⁻¹ and the pair innovation ν = y_{n+1} − D y_n − b_Y − G_Y u_n,

        X_{n+1} = A X_n + B y_n + b_X + G_X u_n + M ν + ε,   ε ~ N(0, Σ_U − M Δᵀ).

    The filter carries, per regime, the mean and covariance of X_n given
    (r_n, y_{1:n}); a step weights the K² pairs by the likelihood of ν, moves
    the K means through the affine map above and merges them. Every gain and
    every covariance factor is computed once at construction: a step involves no
    matrix inversion and no Kalman update, and is vectorised over the pairs.

    Exact, whatever the initial law, for arrival-indexed and for pair-indexed
    parameters; on such models it returns the same estimates as ``"gpb2"``, which
    spends K² Kalman updates per step on the same quantities. A
    ``RuntimeWarning`` is emitted at construction when C is not zero (relative
    size above ``CGO_TOL``): the recursion then ignores C, i.e. it filters the
    model in which C has been set to zero.

Default mode (``mode=None``)
---------------------------
When ``mode`` is left ``None`` the filter dispatches on the *type* of
``params``: a :class:`~awesometmc.classes.GSSParams.NGHMSMParams` (a validated
CGOMSM2, where AB holds by construction) defaults to ``"ngh_kf"``; a
:class:`PairGSSParams` with C(j, k) = 0 for every pair defaults to ``"cgo"``; any
other :class:`GSSParams` or :class:`PairGSSParams` defaults to ``"gpb2"``. Pass
``mode`` explicitly to override; ``"ngh_kf"`` rejects a :class:`PairGSSParams`.

Joseph form (optional, ngh_kf only)
-------------------------------------
The mode-conditional posterior covariance admits the standard short form

    P_{n+1|n+1}^{(k)} = Σ_XX(k) - K_k S_k K_k^T,

or the numerically-preferable Joseph form (paper App. E)

    P_{n+1|n+1}^{(k)} = (I - K_k H_k) Σ_XX(k) (I - K_k H_k)^T
                       + K_k R_k K_k^T,

with H_k := Σ_YX(k) Σ_XX(k)^{-1} and R_k := S_k - H_k Σ_XX(k) H_k^T.
Both forms give the same constant covariance under stationarity; Joseph
preserves symmetry / PSD under finite-precision arithmetic. The Joseph
form is selected by passing ``joseph=True`` to the constructor (default
``joseph=False``). It only matters for a model that violates AB: under AB the
posterior covariance is read in closed form from the noise blocks.
"""

from __future__ import annotations

import csv
import dataclasses
import logging
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from awesometmc.classes.GSSParams import GSSParams
from awesometmc.classes.GSSSimulator import GSSSimulator
from awesometmc.classes.PairGSSParams import PairGSSParams
from awesometmc.utils.csv_checks import step_problem
from awesometmc.utils.input_signal import make_input

__all__ = ["GSSFilter", "FilterResult"]

FILTER_MODES = ("ngh_kf", "gpb2", "cgo")
# Relative block residual of the AB constraint, max over the regimes k of
# ‖A(k) − M(k) C(k)‖_F / max(‖A(k)‖_F, ‖M(k) C(k)‖_F) and the same for
# (B, D), with M(k) = Δ(k) Σ_V(k)⁻¹; below this → AB holds. 1e-6 is the
# practical floor for float64 matrix arithmetic.
AB_TOL = 1e-6

# Relative size of the C blocks above which mode="cgo" warns that it is not exact.
CGO_TOL = 1e-10

# log(2π), used by the fast Gaussian log-pdf (mirrors scipy's _LOG_2PI).
_LOG_2PI = float(np.log(2.0 * np.pi))

logger = logging.getLogger("awesomeTMC.filter")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FilterResult:
    """
    Filtered estimates returned by :meth:`GSSFilter.step` at time step n.

    Attributes
    ----------
    n : int
        Time index (0-based).
    E_x : ndarray (q, 1)
        E[X_n | y_{1:n}]
    E_xx : ndarray (q, q)
        E[X_n X_n^T | y_{1:n}]   (uncentred second moment)
    pi : ndarray (K,)
        p(r_n | y_{1:n})
    innovation : ndarray (s, 1)
        ν_n = y_n − ŷ_{n|n−1}  (prediction residual).
        For n=0 the prior predictive mean Σ_r π_0(r) μ_Y(r) is used.
    log_lik : float
        Incremental log-likelihood log p(y_n | y_{1:n-1}) (or log p(y_1) for n=0).
    """

    n: int
    E_x: np.ndarray  # (q, 1)
    E_xx: np.ndarray  # (q, q)
    pi: np.ndarray  # (K,)
    innovation: np.ndarray  # (s, 1)
    log_lik: float = 0.0
    var_x: np.ndarray | None = None  # (q, q) centred, mixed directly when the filter sets it

    @property
    def Var_x(self) -> np.ndarray:
        """Posterior variance Var[X_n | y_{1:n}]. The filters mix the centred
        per-regime covariances (E[XX^T] - E[X]E[X]^T cancels catastrophically when
        |E[X]| is large); the subtraction is only a fallback."""
        if self.var_x is not None:
            return self.var_x
        return self.E_xx - self.E_x @ self.E_x.T


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


class GSSFilter:
    """
    Switching filter for GSS models.

    Parameters
    ----------
    params : GSSParams or PairGSSParams
        Validated model parameters, indexed by the arrival regime or by the
        regime pair (the latter in mode ``"gpb2"`` only).
    joseph : bool, default False
        (Only used when ``mode="ngh_kf"``.) If True, the mode-conditional
        posterior covariance uses the Joseph form (paper App. E) instead of
        the short form. Mathematically equivalent under stationarity;
        numerically more stable. No effect on an AB-constrained model, whose
        posterior covariance has a closed form.
    mode : {"ngh_kf", "gpb2", "cgo"} or None, default None
        Filter recursion variant. When ``None`` the mode dispatches on the
        type of ``params``: a :class:`~awesometmc.classes.GSSParams.NGHMSMParams`
        (validated CGOMSM2) uses ``"ngh_kf"``, a ``PairGSSParams`` with
        C(j, k) = 0 for every pair uses ``"cgo"``, anything else uses
        ``"gpb2"``. An explicit value always overrides.

        * ``"ngh_kf"`` — exact constant-gain filter, with stationary
          pre-computed regime moments and no covariance recursion, so its
          per-step cost does not grow with the state dimension. Requires the
          AB constraint for every regime k and starts from the Gaussian law
          with the stationary moments, p(r_1) = π_∞ and Z_1 | r_1 = k ~
          N(µ(k), Σ(k)) (``pi0``, ``mu_z0``, ``Sigma_z0`` are ignored; use
          ``"gpb2"`` for another initial law); emits a ``RuntimeWarning`` at
          construction when the relative residual exceeds ``AB_TOL``. To
          enforce AB automatically, use
          :func:`awesometmc.utils.ab_constraint.apply_AB_constraint`, which
          recomputes A(k), B(k) from (C, D, Δ, Σ_V) via the closed form
          A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D.
        * ``"gpb2"`` — generalised pseudo-Bayesian order 2: K² regime-pair
          Kalman updates per step, then a collapse back to K. Exact,
          whatever the initial law, iff C(k) (A(j) − M(j) C(j)) = 0 for every
          ordered pair (j, k) (under assumption (G) of
          :mod:`awesometmc.utils.exactness`; for a scalar state: C = 0 at every
          regime, or A = M C at every regime, mixing the two is NOT exact);
          an approximation elsewhere. Use it on any model that violates AB.
        * ``"cgo"`` — exact filter of the models with C = 0 (the observation
          does not read the state), for arrival-indexed and for pair-indexed
          parameters and whatever the initial law. Same estimates as
          ``"gpb2"`` on these models, without Kalman updates: the gains are
          computed once and a step is vectorised over the K² pairs. Emits a
          ``RuntimeWarning`` at construction when C is not zero.

    Examples
    --------
    Step-by-step on an AB model::

        filt = GSSFilter(params)                    # default mode dispatches on type(params)
        for y in observations:
            res = filt.step(y)

    GPB2 for a model that violates AB::

        filt = GSSFilter(params, mode="gpb2")
        sim_path, df = filt.run(N=1000, seed=42)
    """

    def __init__(
        self,
        params: GSSParams | PairGSSParams,
        joseph: bool = False,
        mode: str | None = None,
    ) -> None:
        from awesometmc.classes.GSSParams import NGHMSMParams

        # Default mode dispatches on type: a validated CGOMSM2 uses the exact
        # constant-gain filter; a general GSSParams uses GPB2 (see module
        # docstring). An explicit mode always overrides.
        if mode is None:
            if isinstance(params, NGHMSMParams):
                mode = "ngh_kf"
            elif isinstance(params, PairGSSParams) and params.is_cgo():
                mode = "cgo"
            else:
                mode = "gpb2"
        if mode not in FILTER_MODES:
            raise ValueError(f"Unknown mode {mode!r}. Expected one of: {FILTER_MODES}.")
        if mode == "ngh_kf" and isinstance(params, PairGSSParams):
            raise ValueError(
                "mode='ngh_kf' needs arrival-indexed parameters (GSSParams). Use mode='gpb2', "
                "or params.to_arrival() if the parameters do not depend on the departure regime."
            )
        self._p = params
        self._joseph = bool(joseph)
        self._mode = mode

        if mode == "ngh_kf":
            # An NGHMSMParams already guarantees the AB / CNS precondition by
            # its type, so the residual recheck is redundant; only re-check
            # (and possibly warn) when handed a base GSSParams.
            ab = isinstance(params, NGHMSMParams) or self._check_ab()
            self._precompute(ab)  # calls _precompute_stationary() internally
            if not self._stationary_ok:
                self._precompute_gpb2()  # first step from the stated initial law
        else:
            # gpb2 / cgo: no AB pre-computation; joseph flag is ignored
            if self._joseph:
                logger.warning(
                    "joseph=True has no effect in mode=%r (it only concerns 'ngh_kf').", mode
                )
            self._precompute_gpb2()
            if mode == "cgo":
                self._check_cgo()
                self._precompute_cgo()
        self._reset_state()

    # ------------------------------------------------------------------
    # AB check
    # ------------------------------------------------------------------

    def _check_ab(self) -> bool:
        """Return True if AB holds (to ``AB_TOL``); emit a RuntimeWarning otherwise.

        AB — the Markovianity of (R, Y) for every joint law of (X_n, Y_n) —
        is the pair of block identities A(k) = M(k) C(k), B(k) = M(k) D(k),
        M(k) = Δ(k) Σ_V(k)⁻¹, at every regime k. We evaluate the relative
        block residuals

            ‖A(k) − M(k) C(k)‖_F / max(‖A(k)‖_F, ‖M(k) C(k)‖_F)
            ‖B(k) − M(k) D(k)‖_F / max(‖B(k)‖_F, ‖M(k) D(k)‖_F)

        over all regimes and warn if the largest exceeds AB_TOL. (The
        pairwise regression residual — pu_residual_max — is necessary but
        **not** sufficient: it vanishes on models this filter is biased on.)
        """
        from awesometmc.utils.ab_constraint import ab_residual_max

        max_rel, (worst_k, worst_block) = ab_residual_max(self._p, relative=True)

        if not np.isfinite(max_rel):
            warnings.warn(
                f"mode='ngh_kf': could not evaluate the AB residual for "
                f"regime k={worst_k} — Σ_V is singular or ill-conditioned. "
                f"The filter may be biased. Use mode='gpb2' if in doubt.",
                RuntimeWarning,
                stacklevel=3,
            )
            return False

        if max_rel > AB_TOL:
            warnings.warn(
                f"mode='ngh_kf' assumes AB — the Markovianity of (R, Y), "
                f"i.e. A = Δ Σ_V⁻¹ C and B = Δ Σ_V⁻¹ D at every regime — "
                f"but the model has max relative block residual = "
                f"{max_rel:.3g} (worst: regime k={worst_k}, block "
                f"{worst_block}). The filter will be biased. Use "
                f"mode='gpb2' for models violating AB, or apply "
                f"awesometmc.utils.ab_constraint.apply_AB_constraint to enforce AB "
                f"by recomputing A(k), B(k) via the closed form "
                f"A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D.",
                RuntimeWarning,
                stacklevel=3,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Pre-computation of stationary moments and IMM constants
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Pre-computation of stationary moments (shared by both modes)
    # ------------------------------------------------------------------

    def _precompute_stationary(self) -> None:
        """
        Pre-compute and cache the stationary regime moments µ(k), Σ(k) and
        related quantities.  Called once at construction for **both** filter
        modes so that the initial step can start at the stationary distribution.

        Stores
        ------
        self._pi_inf   : (K,)                  stationary regime distribution
        self._p_rev    : (K, K)                time-reversed transition
                                               p_rev[j,k] = p(r_n=j | r_{n+1}=k)
        self._mu_z     : list[K] of (dim_z,1)  E[Z_n | r_n=k] at stationarity
        self._Sigma    : list[K] of (dim_z,dim_z)  Var[Z_n | r_n=k] (centred)
        self._mu_X     : list[K] of (q,1)      E[X_n | r_n=k]
        self._mu_Y     : list[K] of (s,1)      E[Y_n | r_n=k]
        self._S_XX     : list[K] of (q,q)      Σ_XX(k)
        self._S_XY     : list[K] of (q,s)      Σ_XY(k)
        self._S_YY     : list[K] of (s,s)      Σ_YY(k)
        """
        p = self._p
        K, q = p.K, p.q

        # --- Stationary distribution and time-reversed transition ----------
        self._pi_inf = p.stationary_distribution()  # (K,)
        joint_inf = self._pi_inf[:, None] * p.P  # p(r_n=j, r_{n+1}=k)
        marg_rnp1 = joint_inf.sum(axis=0)  # = π_∞ again
        safe_marg = np.where(marg_rnp1 > 0, marg_rnp1, 1.0)
        # p_rev[j, k] = p(r_n=j | r_{n+1}=k)  under stationarity
        self._p_rev = joint_inf / safe_marg[None, :]  # (K, K)

        radius, mu, Sig = _stationary_moments(
            self._p_rev,
            np.array([p.f_matrix.F(k) for k in range(K)]),
            np.array([p.b(k)[:, 0] for k in range(K)]),
            np.array([p.noise_cov.Sigma_W(k) for k in range(K)]),
        )
        self._stationary_ok = mu is not None
        if mu is None:
            mu = np.array([p.mu_z0(k)[:, 0] for k in range(K)], dtype=float)
            Sig = np.array([p.Sigma_z0(k) for k in range(K)], dtype=float)
            logger.warning(
                "No stationary law (spectral radius of the second moments %.6g): "
                "mode='ngh_kf' starts from the model's stated initial law instead.",
                radius,
            )

        # Cache stationary moments and their X/Y blocks
        self._mu_z = [m.reshape(-1, 1) for m in mu]  # µ(k), (dim_z, 1)
        self._Sigma = [_psd_floor(S) for S in Sig]  # centred Σ(k), (dim_z, dim_z)
        self._mu_X = [self._mu_z[k][:q] for k in range(K)]
        self._mu_Y = [self._mu_z[k][q:] for k in range(K)]
        self._S_XX = [self._Sigma[k][:q, :q] for k in range(K)]
        self._S_XY = [self._Sigma[k][:q, q:] for k in range(K)]
        self._S_YY = [self._Sigma[k][q:, q:] for k in range(K)]

    # ------------------------------------------------------------------
    # Pre-computation of IMM constants (ngh_kf only)
    # ------------------------------------------------------------------

    def _precompute(self, ab: bool) -> None:
        """
        Pre-compute all IMM constants for mode='ngh_kf': stationary moments
        (via :meth:`_precompute_stationary`), per-regime Kalman gain, posterior
        covariance, and pair-conditional regime-update constants.

        All quantities computed here are time-invariant; the per-step
        recursion only manipulates the K-vector π_n and the previous
        observation y_{n-1}. *ab* tells whether the model satisfies AB, whatever
        its class: the gains then come from the blocks, not from the moments.
        """
        p = self._p
        K, q = p.K, p.q

        # --- Stationary distribution, p_rev, µ(k), Σ(k) and X/Y blocks ---
        self._precompute_stationary()

        # --- Per-regime Kalman gain and posterior covariance (constant) ----
        if ab:
            # Closed form for an AB-constrained model. Under the AB constraint the
            # regime-conditional posterior is *exactly* N(M_k y, Γ_k), constant in n
            # and independent of the stationary Σ(k): K_k ≡ M_k = Δ_k Σ_V_k⁻¹ and
            # P_post(k) ≡ Γ_k = Σ_U_k − Δ_k Σ_V_k⁻¹ Δ_k^T (Schur complement). The
            # Riccati machinery of Proposition 4 (the Kalman/Joseph route below) is
            # redundant here and skipped; the closed forms are exact regardless of the
            # fixed-point's convergence and need no Joseph / PSD-floor stabilisation.
            self._K_gain = [p.noise_cov.M(k) for k in range(K)]
            self._P_post = [p.noise_cov.Gamma(k) for k in range(K)]
            # Read-out offset c_k = bX_k - M_k bY_k, from the blocks: the
            # stationary mu_X(k) - M_k mu_Y(k) equals it but diverges when a
            # regime is explosive (e.g. integrated observations, D = 1).
            self._c = [p.b(k)[:q] - self._K_gain[k] @ p.b(k)[q:] for k in range(K)]
        else:
            # General route (no AB constraint): per-regime Kalman gain
            # K_k = Σ_XY(k) Σ_YY(k)^{-1} and posterior covariance, constant in n
            # under stationarity, via the short form or the Joseph form.
            self._K_gain = [
                _safe_solve(self._S_YY[k].T, self._S_XY[k].T).T  # (q, s)
                for k in range(K)
            ]
            self._P_post: list[np.ndarray] = []
            for k in range(K):
                Kg = self._K_gain[k]
                if self._joseph:
                    # H_k = Σ_YX(k) Σ_XX(k)^{-1}              (s, q)
                    # R_k = Σ_YY(k) - H_k Σ_XX(k) H_k^T       (s, s)
                    # P_post(k) = (I - K H) Σ_XX (I - K H)^T + K R K^T
                    H = _safe_solve(self._S_XX[k].T, self._S_XY[k]).T
                    R = _psd_floor(_sym(self._S_YY[k] - H @ self._S_XX[k] @ H.T))
                    IKH = np.eye(q) - Kg @ H
                    P_post_k = _psd_floor(_sym(IKH @ self._S_XX[k] @ IKH.T + Kg @ R @ Kg.T))
                else:
                    # Short form: P_post(k) = Σ_XX(k) - K_k Σ_YY(k) K_k^T
                    P_post_k = _psd_floor(_sym(self._S_XX[k] - Kg @ self._S_YY[k] @ Kg.T))
                self._P_post.append(P_post_k)
            self._c = [self._mu_X[k] - self._K_gain[k] @ self._mu_Y[k] for k in range(K)]

        # --- Pair-conditional regime-update constants ----------------------
        # For each (j, k), the transition moments are the Gaussian convolution of
        # the read-out law N(M_j y + N_j u, Γ_j) through the observation row
        # Y_{n+1} = C_k X_n + D_k Y_n + G^Y_k u_n + V_{n+1}:
        #   µ_Y(j, k) = [C_k, D_k] µ(j) + b_Y(k)               (s, 1)
        #   M̃_{j,k} = D_k + C_k M_j                            (s, s)  [mean matrix]
        #   Γ(j, k) = C_k P_post(j) C_k^T + Σ_V(k)             (s, s)
        # where M_j = _K_gain[j] and Γ_j = P_post(j) are the stored read-out gains.
        #
        # The pair-conditional predictive covariance Γ(j,k) is derived by
        # integrating out the filtered state X_n | (r_n=j, y_{1:n}) which,
        # under AB, is N(µ_X(j) + K_j(y_n − µ_Y(j)), P_post(j)):
        #
        #   Var(Y_{n+1} | r_n=j, r_{n+1}=k, y_n) = C_k P_post(j) C_k^T + Σ_V(k)
        #
        # where C_k = F_k[q:, :q] and Σ_V(k) = noise_cov[q:, q:].
        # Note: using Σ_YY(k) in place of this (the stationary *marginal*
        # variance of Y_{n+1} under regime k) introduces a systematic error
        # of F_k^Y [Σ_bar(k) − Σ(j)] F_k^{Y,T} that biases one regime to
        # always win when the regime covariances differ.
        self._mu_Y_jk: list[list[np.ndarray]] = [[None] * K for _ in range(K)]
        self._M_t: list[list[np.ndarray]] = [[None] * K for _ in range(K)]
        self._Gamma: list[list[np.ndarray]] = [[None] * K for _ in range(K)]
        # Pre-factorised Γ(j,k) for the fast per-step Gaussian log-pdf.
        # These are time-invariant under AB, so factorising them once here
        # avoids an eigen-decomposition on every (j,k) at every step.
        self._Gamma_prec: list[list[np.ndarray]] = [[None] * K for _ in range(K)]
        self._Gamma_lognorm: list[list[float]] = [[0.0] * K for _ in range(K)]
        for k in range(K):
            F = p.f_matrix.F(k)
            b_Y = p.b(k)[q:]
            C_k = F[q:, :q]  # C block of F_k  (s, q)
            D_k = F[q:, q:]  # D block of F_k  (s, s)
            SV_k = p.noise_cov.Sigma_V(k)  # Σ_V(k)          (s, s)
            for j in range(K):
                # = [C_k, D_k] mu(j) + b_Y(k) - M_t mu_Y(j), written with the offset c_j
                mu_Y_jk = C_k @ self._c[j] + b_Y
                # M̃_{j,k} = D_k + C_k M_j : convolution of the read-out law
                # (reuses the stored read-out gain M_j = _K_gain[j]).
                M_t = D_k + C_k @ self._K_gain[j]  # (s, s)
                Gamma = _psd_floor(_sym(C_k @ self._P_post[j] @ C_k.T + SV_k))  # (s, s)
                self._mu_Y_jk[j][k] = mu_Y_jk
                self._M_t[j][k] = M_t
                self._Gamma[j][k] = Gamma
                prec, log_norm = _precompute_gaussian_logpdf(Gamma)
                self._Gamma_prec[j][k] = prec
                self._Gamma_lognorm[j][k] = log_norm

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _reset_state(self) -> None:
        """Reset the per-step dynamic state (pre-computed constants stay cached)."""
        # Previous observation — needed from step 1 onward
        self._y_prev: np.ndarray | None = None
        # Previous exogenous inputs: u_{n-1} drives the step-n transition/read-out;
        # u_{n-2} enters the ngh_kf regime likelihood via the slaved state X_{n-1}.
        self._u_prev: np.ndarray | None = None
        self._u_prev2: np.ndarray | None = None
        self._n: int = 0
        self._initialized: bool = False

        # Regime posterior, kept in log too: a regime of probability exp(-1000) is 0 in
        # linear, and could never come back if the chain does not lead to it again.
        self._log_P = _log0(np.asarray(self._p.P, dtype=float))
        if self._mode == "ngh_kf":
            # Posterior regime weights start at the stationary distribution π_∞
            # (computed by _precompute_stationary(), called during __init__).
            self._set_pi(_log0(self._pi_inf))
        else:  # "gpb2" / "cgo": start from the model's stated initial law
            self._set_pi(_log0(self._pi_start))
            # "cgo": per-regime mean (K, q) and covariance (K, q, q) of X_n.
            self._m_x: np.ndarray | None = None
            self._V_x: np.ndarray | None = None
            # Per-regime couple summaries N(z[k], Pc[k]), seeded by _init_step_gpb2.
            self._z: list[np.ndarray] = []
            self._Pc: list[np.ndarray] = []
            # Observation pending in the current step, read by _kalman_y_update.
            self._y_now: np.ndarray | None = None

    def _set_pi(self, log_w: np.ndarray) -> float:
        """Store the regime posterior exp(log_w) normalised; return log Σ exp(log_w)."""
        lse = float(logsumexp(log_w))
        self._log_pi = log_w - lse
        pi = np.exp(self._log_pi)
        self._pi: np.ndarray = pi / pi.sum()
        return lse

    def _ignored_observation(self) -> float:
        """Warn that y_n is so far off that no regime gives it a positive floating
        likelihood; the caller then predicts without it. Returns its log-likelihood."""
        logger.warning(
            "Filter step %d: observation out of range for every regime; it is ignored "
            "(treated as missing).",
            self._n,
        )
        return -np.inf

    def reset(self) -> None:
        """Reset the filter to n = 0 (call before re-processing a sequence)."""
        self._reset_state()
        logger.debug("Filter reset.")

    # ------------------------------------------------------------------
    # Public step interface
    # ------------------------------------------------------------------

    def __iter__(self) -> GSSFilter:
        return self

    def step(self, y: np.ndarray, u: np.ndarray | None = None) -> FilterResult:
        """
        Process one observation and return filtered estimates.

        Parameters
        ----------
        y : ndarray, shape (s,) or (s, 1)
            Observation Y_n.
        u : ndarray, shape (p,) or (p, 1), or None, optional
            Exogenous input u_n at the current time step ("consigne").  The
            filter lags it internally: the estimate at step n uses the
            *previous* input u_{n-1}, consistent with the slaving read-out
            X_n = M_{r_n} y_n + N_{r_n} u_{n-1} and the input-driven
            transition.  None (default) → autonomous, identical to before.

        Returns
        -------
        FilterResult
        """
        y = np.asarray(y, dtype=float).reshape(-1, 1)  # (s, 1)
        u = self._reshape_u(u)  # (p, 1) or None
        self._y_used = y  # replaced by its prediction if mode "cgo" ignores y

        if self._mode == "ngh_kf":
            init_fn = self._init_step_ngh_kf if self._stationary_ok else self._init_step_gpb2
            step_fn = self._update_step_ngh_kf
            if self._n == 1 and not self._stationary_ok:
                # The stated initial law need not be slaved (X = M Y + c + e); the
                # state is, under AB, from the first transition on.
                step_fn = self._update_step_gpb2
        elif self._mode == "cgo":
            init_fn, step_fn = self._init_step_cgo, self._update_step_cgo
        else:  # "gpb2"
            init_fn, step_fn = self._init_step_gpb2, self._update_step_gpb2

        if not self._initialized:
            result = init_fn(y)
            self._initialized = True
        else:
            result = step_fn(y)

        self._y_prev = self._y_used
        self._u_prev2 = self._u_prev  # u_{n-2} for the next step
        self._u_prev = u
        self._n += 1
        return result

    def _reshape_u(self, u: np.ndarray | None) -> np.ndarray | None:
        """Normalise an input to a (p, 1) column, or None when absent."""
        if u is None:
            return None
        pdim = self._p.p
        if pdim == 0:
            raise ValueError(
                "step(u=...): an exogenous input was given but the model has "
                "no input gain (params.p == 0)."
            )
        return np.asarray(u, dtype=float).reshape(pdim, 1)

    # ==================================================================
    # MODE = "ngh_kf" — exact IMM under the AB constraint
    # ==================================================================
    #
    # The initial step uses the *stationary* prior (µ_z[r], Σ[r], π_∞[r]),
    # i.e. the same pre-computed moments that drive every subsequent step.
    # This ensures the filter starts in steady state and avoids the
    # transient that would arise from an arbitrary user-supplied π_0 / Σ_z0.
    # ------------------------------------------------------------------

    def _init_step_ngh_kf(self, y1: np.ndarray) -> FilterResult:
        p = self._p
        K, q = p.K, p.q

        log_w: np.ndarray = np.empty(K)
        E_x_r: list[np.ndarray] = []
        Var_x_r: list[np.ndarray] = []

        for r in range(K):
            # All moments are pre-computed at stationarity
            mu_Y_r = self._mu_Y[r]  # (s, 1)

            # log p(y_1 | r_1=r) = log π_∞(r) + log N(y_1; µ_Y(r), Σ_YY(r))
            log_w[r] = _log0(self._pi_inf[r]) + _fast_logpdf(
                (y1 - mu_Y_r).ravel(), *_precompute_gaussian_logpdf(self._S_YY[r])
            )

            # Kalman update using pre-computed gain and posterior covariance
            e_x = self._mu_X[r] + self._K_gain[r] @ (y1 - mu_Y_r)  # (q, 1)
            var_x = self._P_post[r]  # constant

            E_x_r.append(e_x)
            Var_x_r.append(var_x)

        # Incremental log-likelihood and posterior weights π_1
        if np.isfinite(log_w.max()):
            log_lik = self._set_pi(log_w)
        else:
            log_lik = -np.inf
            self._set_pi(_log0(self._pi_inf))
            logger.warning("Filter init: log-weights all -inf; falling back to π_∞.")
        pi1 = self._pi

        # Marginal filtered estimates
        E_x, E_xx, V = _mix(pi1, E_x_r, Var_x_r, K)

        # Innovation: ν_1 = y_1 − Σ_r π_∞(r) µ_Y(r)
        y_pred = sum(self._pi_inf[r] * self._mu_Y[r] for r in range(K))
        innov = y1 - y_pred

        return FilterResult(
            n=self._n, E_x=E_x, E_xx=E_xx, pi=pi1, innovation=innov, log_lik=log_lik, var_x=V
        )

    # ------------------------------------------------------------------
    # Recursion  n → n+1   (paper §3 — IMM steps II, III, IV)
    # ------------------------------------------------------------------

    def _update_step_ngh_kf(self, y_new: np.ndarray) -> FilterResult:
        p = self._p
        K, q = p.K, p.q
        y_prev = self._y_prev  # (s, 1) — previous observation
        # Exogenous input shifts (covariances Γ(j,k), P_post(k) are unchanged —
        # u is deterministic).  The predictive mean of Y_n gains
        #   G^Y_k u_{n-1}            (input driving the transition n-1 → n)
        #   C_k N_j u_{n-2}          (input slaving the state X_{n-1}, via N_j)
        # and the read-out X_n gains N_k u_{n-1}.
        u_prev = self._u_prev  # u_{n-1}
        u_prev2 = self._u_prev2  # u_{n-2}
        has_u = p.p > 0 and u_prev is not None
        has_u2 = p.p > 0 and u_prev2 is not None
        Nu2 = [p.N(j) @ u_prev2 for j in range(K)] if has_u2 else None

        # ---- Step (II): mode-probability update ---------------------------
        # Joint p(r_n=j, r_{n+1}=k | y_{1:n}) = π_n(j) · P(j, k)
        joint = self._pi[:, None] * p.P  # (K, K)
        log_joint = self._log_pi[:, None] + self._log_P

        # Pair-conditional likelihoods Λ(j, k) using *constant* moments
        log_alpha = np.full(K, -np.inf)
        y_pred_acc = np.zeros_like(y_new)  # for marginal innovation

        for k in range(K):
            # Deterministic input shift G^Y_k u_{n-1} (target regime k only).
            dY_k = p.G(k)[q:] @ u_prev if has_u else None
            C_k = p.f_matrix.C(k) if has_u2 else None  # (s, q)
            log_terms: list[float] = []
            for j in range(K):
                if log_joint[j, k] == -np.inf:
                    continue
                # Pair-conditional predictive mean (eq. y_pred_jk)
                mean_jk = self._mu_Y_jk[j][k] + self._M_t[j][k] @ y_prev
                if has_u:
                    mean_jk = mean_jk + dY_k  # G^Y_k u_{n-1}
                if has_u2:
                    mean_jk = mean_jk + C_k @ Nu2[j]  # C_k N_j u_{n-2}

                # Accumulate marginal predicted observation
                y_pred_acc += joint[j, k] * mean_jk

                # Fast log N(y_new; mean_jk, Γ(j,k)) using the pre-factorised
                # Γ(j,k) (identical to multivariate_normal.logpdf, no per-step
                # factorisation).
                log_lik_c = _fast_logpdf(
                    (y_new - mean_jk).ravel(),
                    self._Gamma_prec[j][k],
                    self._Gamma_lognorm[j][k],
                )
                log_terms.append(log_joint[j, k] + log_lik_c)

            if log_terms:
                log_alpha[k] = float(logsumexp(log_terms))

        # Incremental log-likelihood log p(y_{n+1} | y_{1:n}), and π_{n+1}
        if np.isfinite(log_alpha.max()):
            log_lik = self._set_pi(log_alpha)
        else:
            log_lik = -np.inf
            self._set_pi(logsumexp(log_joint, axis=0))
            logger.warning(
                "Filter step %d: log_alpha all -inf; falling back to marginal p(r_{n+1}|y_{1:n}).",
                self._n,
            )
        pi_np1 = self._pi

        # ---- Step (III): mode-conditional Kalman update --------------------
        # Uses ONLY single-regime stationary moments. Per-regime posterior
        # covariance is constant (pre-computed in self._P_post).
        E_x_r: list[np.ndarray] = []
        Var_x_r: list[np.ndarray] = []
        for k in range(K):
            e_x = self._c[k] + self._K_gain[k] @ y_new  # (q, 1)
            if has_u:
                e_x = e_x + p.N(k) @ u_prev  # slaving input read-out N_k u_{n-1}
            E_x_r.append(e_x)
            Var_x_r.append(self._P_post[k])  # constant!

        # ---- Step (IV): combination ---------------------------------------
        E_x, E_xx, V = _mix(pi_np1, E_x_r, Var_x_r, K)
        innov = y_new - y_pred_acc

        return FilterResult(
            n=self._n, E_x=E_x, E_xx=E_xx, pi=pi_np1, innovation=innov, log_lik=log_lik, var_x=V
        )

    # ==================================================================
    # MODE = "gpb2" — generalised pseudo-Bayesian, order 2
    # ==================================================================
    #
    # Keeps one Gaussian per current regime; each step expands to the K^2
    # regime pairs (previous, current), runs K^2 exact-observation Kalman
    # updates, then collapses back to K by merging over the previous regime.
    # Exact iff C_k (A_j - M_j C_j) = 0 for every ordered regime pair (j, k)
    # (cross-annihilation; see awesometmc.utils.exactness) -- for a scalar state this
    # is "C = 0 at every regime, or A = M C at every regime"; elsewhere the
    # depth-2 collapse is an approximation. This mirrors, step for step, the batch reference
    # implementation in awesometmc.experiments.reference_filters.gpb2_filter (which
    # cannot be imported here: it already imports GSSFilter).
    # ------------------------------------------------------------------

    def _precompute_gpb2(self) -> None:
        """Cache the model arrays GPB2 needs, plus the stated initial law.

        The transition arrays are indexed by the regime pair, ``self._F[j][k]`` being
        the matrix of the transition from ``j`` to ``k``. Arrival-indexed parameters
        fill every row ``j`` with the same per-arrival arrays.
        """
        p = self._p
        K, q, s = p.K, p.q, p.s
        dim = q + s
        rng = range(K)
        if isinstance(p, PairGSSParams):
            self._F = [[np.asarray(p.F(j, k), dtype=float) for k in rng] for j in rng]
            self._b = [
                [np.asarray(p.b(j, k), dtype=float).reshape(dim, 1) for k in rng] for j in rng
            ]
            self._SW = [[np.asarray(p.Sigma_W(j, k), dtype=float) for k in rng] for j in rng]
            G = [[np.asarray(p.G(j, k), dtype=float) for k in rng] for j in rng]
        else:
            F = [np.asarray(p.f_matrix.F(k), dtype=float) for k in rng]
            b = [np.asarray(p.b(k), dtype=float).reshape(dim, 1) for k in rng]
            SW = [np.asarray(p.noise_cov.Sigma_W(k), dtype=float) for k in rng]
            Gk = [np.asarray(p.G(k), dtype=float) for k in rng]
            self._F, self._b, self._SW, G = [F] * K, [b] * K, [SW] * K, [Gk] * K
        self._G = G if p.p > 0 else None
        # the same arrays stacked over the K² pairs (j, k), for the vectorised step
        self._Fa = np.array(self._F, dtype=float)  # (K, K, dim, dim)
        self._ba = np.array(self._b, dtype=float)  # (K, K, dim, 1)
        self._SWa = np.array(self._SW, dtype=float)
        self._Ga = np.array(G, dtype=float) if p.p > 0 else None  # (K, K, dim, p)
        self._mu_z0 = [np.asarray(p.mu_z0(k), dtype=float).reshape(dim, 1) for k in rng]
        self._Sigma_z0 = [np.asarray(p.Sigma_z0(k), dtype=float) for k in rng]
        self._H_obs = np.hstack([np.zeros((s, q)), np.eye(s)])
        pi0 = p.pi0
        self._pi_start = (
            np.asarray(pi0, dtype=float).ravel() if pi0 is not None else p.stationary_distribution()
        )

    def _kalman_y_update(self, z_pred, P_pred):
        """One exact-observation Kalman update against the pending y (self._y_now)."""
        # H = [0 I] selects the Y block: H P Hᵀ = P[q:, q:], P Hᵀ = P[:, q:].
        # One Cholesky per pair (scipy's logpdf did an eigen-decomposition plus
        # input checks, and the gain a second inversion): about 4x faster.
        q = P_pred.shape[0] - self._y_now.shape[0]
        nu = self._y_now - z_pred[q:]
        prec, log_norm = _precompute_gaussian_logpdf(_sym(P_pred[q:, q:]))
        a = prec @ nu
        log_lik = log_norm - 0.5 * float(np.sum(a * a))
        Kg = P_pred[:, q:] @ (prec.T @ prec)  # P Hᵀ S⁻¹ (pseudo-inverse if S is singular)
        z_post = z_pred + Kg @ nu
        P_post = P_pred - Kg @ P_pred[q:, :]
        return z_post, _sym(P_post), log_lik

    def _gpb2_result(self, log_lik: float, innov: np.ndarray) -> FilterResult:
        """Marginal X moments from the per-regime couple summaries."""
        q, K = self._p.q, self._p.K
        E_x_r = [self._z[k][:q] for k in range(K)]
        Var_x_r = [self._Pc[k][:q, :q] for k in range(K)]
        E_x, E_xx, V = _mix(self._pi, E_x_r, Var_x_r, K)
        return FilterResult(
            n=self._n, E_x=E_x, E_xx=E_xx, pi=self._pi, innovation=innov, log_lik=log_lik, var_x=V
        )

    def _init_step_gpb2(self, y1: np.ndarray) -> FilterResult:
        """Initial step: update the stated initial law p(Z_0 | r_0) against y_1."""
        K = self._p.K
        self._y_now = y1
        z, Pc, ll = [], [], np.empty(K)
        for k in range(K):
            zk, Pk, lk = self._kalman_y_update(self._mu_z0[k], self._Sigma_z0[k])
            z.append(zk)
            Pc.append(Pk)
            ll[k] = lk
        log_w = _log0(self._pi_start) + ll
        if log_w.max() == -np.inf:  # keep the initial law
            lse = self._ignored_observation()
            z, Pc = list(self._mu_z0), list(self._Sigma_z0)
        else:
            lse = self._set_pi(log_w)
        self._z, self._Pc = z, Pc
        y_pred = sum(self._pi_start[k] * (self._H_obs @ self._mu_z0[k]) for k in range(K))
        return self._gpb2_result(lse, y1 - y_pred)

    def _update_step_gpb2(self, y_new: np.ndarray) -> FilterResult:
        """Expand to the K^2 regime pairs, score, then collapse back to K."""
        p = self._p
        K = p.K
        self._y_now = y_new
        u_prev = self._u_prev
        has_u = self._G is not None and u_prev is not None

        # all K² pairs (j, k) at once: prediction through F_jk, then the exact y update
        q = p.q
        F, Z, Pc = self._Fa, np.asarray(self._z), np.asarray(self._Pc)
        z_pred = np.einsum("jkab,jbc->jkac", F, Z) + self._ba
        if has_u:
            z_pred = z_pred + self._Ga @ u_prev
        P_pred = F @ Pc[:, None] @ F.swapaxes(-1, -2) + self._SWa
        P_pred = 0.5 * (P_pred + P_pred.swapaxes(-1, -2))
        S = P_pred[..., q:, q:]
        nu = y_new - z_pred[..., q:, :]
        try:
            L = np.linalg.cholesky(S)
            a = np.linalg.solve(L, nu)
            log_det = 2.0 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)
            lk = -0.5 * (S.shape[-1] * _LOG_2PI + log_det + (a * a).sum((-2, -1)))
            Kg = np.linalg.solve(S, P_pred[..., q:, :]).swapaxes(-1, -2)  # P Hᵀ S⁻¹
            z_post = z_pred + Kg @ nu
            P_post = P_pred - Kg @ P_pred[..., q:, :]
            P_post = 0.5 * (P_post + P_post.swapaxes(-1, -2))
        except np.linalg.LinAlgError:  # a singular S: pair by pair, pseudo-inverse
            z_post, P_post, lk = np.empty_like(z_pred), np.empty_like(P_pred), np.empty((K, K))
            for j in range(K):
                for k in range(K):
                    z_post[j, k], P_post[j, k], lk[j, k] = self._kalman_y_update(
                        z_pred[j, k], P_pred[j, k]
                    )

        log_prior = self._log_pi[:, None] + self._log_P
        log_w = log_prior + lk
        y_pred = np.einsum("jk,jkab->ab", self._pi[:, None] * p.P, z_pred[..., q:, :])
        ignored = log_w.max() == -np.inf
        if ignored:
            log_w, z_post, P_post = log_prior, z_pred, P_pred

        log_col, wn = _collapse_log(log_w)
        log_lik = self._set_pi(log_col)  # collapsed current-mode probabilities
        if ignored:
            log_lik = self._ignored_observation()
        z_bar = np.einsum("jk,jkab->kab", wn, z_post)
        d = z_post - z_bar[None]
        P_bar = np.einsum("jk,jkab->kab", wn, P_post + d @ d.swapaxes(-1, -2))
        self._z = list(z_bar)
        self._Pc = list(0.5 * (P_bar + P_bar.swapaxes(-1, -2)))

        return self._gpb2_result(log_lik, y_new - y_pred)

    # ==================================================================
    # MODE = "cgo" — exact filter when the observation does not read the state
    # ==================================================================
    #
    # With C = 0, Y_{n+1} | (r_n, r_{n+1}, y_n) ~ N(D y_n + b_Y + G_Y u_n, Σ_V) is free
    # of X, and X_{n+1} = A X_n + B y_n + b_X + G_X u_n + M ν + ε with M = Δ Σ_V⁻¹,
    # ν the pair innovation and ε ~ N(0, Σ_U − M Δᵀ). The recursion carries the mean
    # m[k] and covariance V[k] of X_n given (r_n = k, y_{1:n}); all the arrays below
    # are indexed [j, k] = (departure, arrival) and computed once.
    # ------------------------------------------------------------------

    def _check_cgo(self) -> None:
        """Emit a RuntimeWarning if some C block is not zero (the recursion ignores C)."""
        from awesometmc.utils.ab_constraint import channel_size

        q, K = self._p.q, self._p.K
        worst = 0.0
        for j in range(K):
            for k in range(K):
                if self._p.P[j, k] > 0.0:  # an impossible pair plays no part
                    worst = max(worst, channel_size(self._F[j][k], self._SW[j][k], q))
        if worst > CGO_TOL:
            warnings.warn(
                f"mode='cgo' assumes C = 0 (the observation does not read the state), but a "
                f"C block has size {worst:.3e} > CGO_TOL={CGO_TOL:.1e} in noise units. The filter "
                f"ignores C: it is exact for the model with C set to zero, not for this one. "
                f"Use mode='gpb2' for the model as given.",
                RuntimeWarning,
                stacklevel=3,
            )

    def _precompute_cgo(self) -> None:
        """Stack the per-pair blocks and pre-factorise every Gaussian of the recursion."""
        p = self._p
        K, q, s = p.K, p.q, p.s
        F = np.array(self._F)  # (K, K, dim, dim)
        SW = np.array(self._SW)
        bias = np.array(self._b)[..., 0]  # (K, K, dim)
        self._cA, self._cB, self._cD = F[..., :q, :q], F[..., :q, q:], F[..., q:, q:]
        self._cbx, self._cby = bias[..., :q], bias[..., q:]
        if self._G is not None:
            G = np.array(self._G)  # (K, K, dim, p)
            self._cGx, self._cGy = G[..., :q, :], G[..., q:, :]
        Delta, Sv = SW[..., :q, q:], SW[..., q:, q:]
        self._cM = Delta @ np.linalg.inv(Sv)  # (K, K, q, s)
        Qx = SW[..., :q, :q] - self._cM @ np.swapaxes(Delta, -1, -2)
        self._cQx = 0.5 * (Qx + np.swapaxes(Qx, -1, -2))
        prec, log_norm = np.zeros((K, K, s, s)), np.empty((K, K))
        for j in range(K):
            for k in range(K):
                pr, log_norm[j, k] = _precompute_gaussian_logpdf(Sv[j, k])
                prec[j, k, : pr.shape[0]] = pr  # fewer rows only for a singular Σ_V
        self._cprec, self._clog_norm = prec, log_norm

        # initial law: Z_0 | r_0 = k ~ N(mu_z0(k), Sigma_z0(k))
        mu0 = np.array(self._mu_z0)[..., 0]  # (K, dim)
        S0 = np.array(self._Sigma_z0)
        self._c0_mx, self._c0_my = mu0[:, :q], mu0[:, q:]
        self._c0_gain = S0[:, :q, q:] @ np.linalg.inv(S0[:, q:, q:])  # (K, q, s)
        V0 = S0[:, :q, :q] - self._c0_gain @ np.swapaxes(S0[:, :q, q:], -1, -2)
        self._c0_V = 0.5 * (V0 + np.swapaxes(V0, -1, -2))
        prec0, log_norm0 = np.zeros((K, s, s)), np.empty(K)
        for k in range(K):
            pr, log_norm0[k] = _precompute_gaussian_logpdf(S0[k, q:, q:])
            prec0[k, : pr.shape[0]] = pr
        self._c0_prec, self._c0_log_norm = prec0, log_norm0

    def _cgo_result(self, log_lik: float, innov: np.ndarray) -> FilterResult:
        """Marginal X moments from the per-regime means and covariances."""
        m, V, pi = self._m_x, self._V_x, self._pi
        E_x = (pi @ m).reshape(-1, 1)
        E_xx = np.einsum("k,kab->ab", pi, V + m[:, :, None] * m[:, None, :])
        d = m - E_x.T
        var_x = _sym(np.einsum("k,kab->ab", pi, V + d[:, :, None] * d[:, None, :]))
        return FilterResult(
            n=self._n,
            E_x=E_x,
            E_xx=_sym(E_xx),
            pi=pi,
            innovation=innov,
            log_lik=log_lik,
            var_x=var_x,
        )

    def regime_summaries(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mode ``"cgo"`` only: the per-regime filtered summaries after the last step,

            pi (K,)        p(r_n = k | y_{1:n})
            m_x (K, q)     E[X_n | r_n = k, y_{1:n}]
            V_x (K, q, q)  Var(X_n | r_n = k, y_{1:n})

        (copies). They are what the exact smoother of the family ``C = 0`` re-weights,
        see :func:`awesometmc.filter.reweight_smoother`.
        """
        if self._mode != "cgo":
            raise RuntimeError('regime_summaries() is available in mode "cgo" only.')
        if self._m_x is None:
            raise RuntimeError("regime_summaries() needs at least one call to step().")
        return self._pi.copy(), self._m_x.copy(), self._V_x.copy()

    def _init_step_cgo(self, y1: np.ndarray) -> FilterResult:
        """Initial step: condition the stated initial law p(Z_0 | r_0) on y_1."""
        dev = y1.ravel()[None, :] - self._c0_my  # (K, s)
        white = np.einsum("kab,kb->ka", self._c0_prec, dev)
        log_w = _log0(self._pi_start) + self._c0_log_norm - 0.5 * np.sum(white**2, axis=1)
        y_pred = (self._pi_start @ self._c0_my).reshape(-1, 1)
        if log_w.max() == -np.inf:  # keep the initial law
            lse = self._ignored_observation()
            q = self._p.q
            self._m_x = self._c0_mx.copy()
            self._V_x = np.array(self._Sigma_z0)[:, :q, :q]
            self._y_used = y_pred
        else:
            lse = self._set_pi(log_w)
            self._m_x = self._c0_mx + np.einsum("kab,kb->ka", self._c0_gain, dev)
            self._V_x = self._c0_V.copy()
        return self._cgo_result(lse, y1 - y_pred)

    def _update_step_cgo(self, y_new: np.ndarray) -> FilterResult:
        """Weight the K^2 pairs by their innovation, move the K means, merge."""
        p = self._p
        yp, y = self._y_prev.ravel(), y_new.ravel()
        u_prev = self._u_prev
        has_u = self._G is not None and u_prev is not None

        y_pred = self._cD @ yp + self._cby  # (K, K, s)
        x_drift = self._cB @ yp + self._cbx  # (K, K, q)
        if has_u:
            u = u_prev.ravel()
            y_pred = y_pred + self._cGy @ u
            x_drift = x_drift + self._cGx @ u
        nu = y[None, None, :] - y_pred
        white = np.einsum("jkab,jkb->jka", self._cprec, nu)
        log_prior = self._log_pi[:, None] + self._log_P
        log_w = log_prior + self._clog_norm - 0.5 * np.sum(white**2, axis=2)
        y_mean = np.einsum("j,jk,jka->a", self._pi, p.P, y_pred).reshape(-1, 1)
        innov = y_new - y_mean
        Qx = self._cQx
        ignored = log_w.max() == -np.inf
        if ignored:
            # shortcut: the recursion needs a value of y; its predicted mean stands in,
            # without its variance.
            log_w, nu, self._y_used = log_prior, np.zeros_like(nu), y_mean
            Qx = np.array(self._SW)[..., : p.q, : p.q]

        # pair-conditional moments of X_{n+1}
        m_pair = (
            np.einsum("jkab,jb->jka", self._cA, self._m_x)
            + x_drift
            + np.einsum("jkab,jkb->jka", self._cM, nu)
        )
        V_pair = np.einsum("jkab,jbc,jkdc->jkad", self._cA, self._V_x, self._cA) + Qx

        # merge over the departure regime
        log_col, cond = _collapse_log(log_w)
        log_lik = self._set_pi(log_col)
        if ignored:
            log_lik = self._ignored_observation()
        m_new = np.einsum("jk,jka->ka", cond, m_pair)
        d = m_pair - m_new[None, :, :]
        V_new = np.einsum("jk,jkab->kab", cond, V_pair + d[..., :, None] * d[..., None, :])
        self._m_x = m_new
        self._V_x = 0.5 * (V_new + np.swapaxes(V_new, -1, -2))
        return self._cgo_result(log_lik, innov)

    def run_csv(self, csv_path: str | pathlib.Path) -> pd.DataFrame:
        """
        Run the filter on observations stored in a CSV file.

        The file must have columns ``y_0, …, y_{s-1}`` (and optionally
        ``x_0, …, x_{q-1}`` to compute per-step squared error).  A missing or
        infinite observation or input is refused.  If there is a column ``n`` that
        does not go up by 1 at each row, a warning is logged.

        Returns
        -------
        pd.DataFrame
            One row per time step; columns defined in :meth:`run`.
        """
        df_in = pd.read_csv(pathlib.Path(csv_path))
        return self._filter_df(df_in)

    def run(
        self,
        N: int,
        seed: int | None = None,
        output_dir: str | pathlib.Path | None = None,
        model_name: str = "gss",
        u: np.ndarray | str | None = None,
    ) -> tuple[pathlib.Path | None, pd.DataFrame]:
        """
        Simulate N steps and run the filter jointly.

        ``u`` is the optional exogenous input ("consigne"): an ``(N, p)`` array
        or a :func:`awesometmc.utils.input_signal.make_input` spec string.  It is fed
        to both the simulator and the filter (which lags it internally).

        Returns
        -------
        (sim_path, filter_df)
            sim_path  : Path to the simulation CSV, or None.
            filter_df : DataFrame with columns
                n, E_x_*, V_x_*, p_r_*, sq_err.
        """
        p = self._p
        q, s = p.q, p.s
        self.reset()

        if u is not None and p.p == 0:
            raise ValueError("an input u was given but the model has no input gain (p = 0)")
        if u is not None:
            u = (
                make_input(u, N, p.p, seed=seed)
                if isinstance(u, str)
                else np.asarray(u, dtype=float).reshape(N, p.p)
            )
        else:
            u = None
        has_u = u is not None

        sim = GSSSimulator(p, N=N, seed=seed, u=u)

        sim_rows: list[list] = []
        filter_rows: list[dict] = []
        t0 = time.perf_counter()

        for n, r, x, y in sim:
            result = self.step(y, u=(u[n] if has_u else None))
            e_x = result.E_x.ravel()
            var_x = result.Var_x.diagonal()

            row_sim = [n, r] + x.ravel().tolist() + y.ravel().tolist()
            if has_u:
                row_sim += u[n].tolist()
            sim_rows.append(row_sim)

            row: dict = {"n": n}
            row.update({f"E_x_{i}": float(e_x[i]) for i in range(q)})
            row.update({f"V_x_{i}": float(var_x[i]) for i in range(q)})
            row.update({f"p_r_{k}": float(result.pi[k]) for k in range(p.K)})
            row["sq_err"] = float(np.sum((x.ravel() - e_x) ** 2))
            filter_rows.append(row)

        logger.info("Filter complete: %d steps in %.3f s.", N, time.perf_counter() - t0)

        # Optionally save simulation CSV
        sim_path: pathlib.Path | None = None
        if output_dir is not None:
            output_dir = pathlib.Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            seed_str = str(seed) if seed is not None else "random"
            fname = f"simulated_{model_name}_N{N}_seed{seed_str}.csv"
            sim_path = output_dir / fname
            header = ["n", "r"] + [f"x_{i}" for i in range(q)] + [f"y_{i}" for i in range(s)]
            if has_u:
                header += [f"u_{i}" for i in range(p.p)]
            with sim_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                writer.writerows(sim_rows)
            logger.info("Simulation CSV: %s", sim_path)

        return sim_path, pd.DataFrame(filter_rows)

    def _filter_df(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """Internal helper: filter from an already-loaded DataFrame."""
        p = self._p
        q, s = p.q, p.s
        self.reset()

        y_cols = [f"y_{i}" for i in range(s)]
        x_cols = [f"x_{i}" for i in range(q)]
        u_cols = [f"u_{i}" for i in range(p.p)]
        has_x = all(c in df_in.columns for c in x_cols)
        missing_u = [c for c in u_cols if c not in df_in.columns]
        if missing_u:
            raise ValueError(
                f"the model has an input (p = {p.p}) but the data lack the columns {missing_u}"
            )
        has_u = p.p > 0
        finite = np.isfinite(df_in[y_cols + u_cols].to_numpy(dtype=float)).all(axis=1)
        if not finite.all():
            raise ValueError(
                "missing or infinite value in the observations or the input, "
                f"data row {int(np.argmin(finite)) + 1}"
            )
        if "n" in df_in.columns and (problem := step_problem(df_in["n"])):
            logger.warning("%s: the filter takes the rows as consecutive steps.", problem)

        rows: list[dict] = []
        for _, row_in in df_in.iterrows():
            y = row_in[y_cols].to_numpy(dtype=float).reshape(-1, 1)
            u = row_in[u_cols].to_numpy(dtype=float) if has_u else None
            result = self.step(y, u=u)
            e_x = result.E_x.ravel()
            var_x = result.Var_x.diagonal()

            row: dict = {"n": int(row_in["n"]) if "n" in row_in.index else result.n}
            row.update({f"E_x_{i}": float(e_x[i]) for i in range(q)})
            row.update({f"V_x_{i}": float(var_x[i]) for i in range(q)})
            row.update({f"p_r_{k}": float(result.pi[k]) for k in range(p.K)})
            if has_x:
                x_true = row_in[x_cols].to_numpy(dtype=float)
                row["sq_err"] = float(np.sum((x_true - e_x) ** 2))
            rows.append(row)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Properties / repr
    # ------------------------------------------------------------------

    @property
    def params(self) -> GSSParams | PairGSSParams:
        """Model parameters."""
        return self._p

    @property
    def joseph(self) -> bool:
        """Whether the Joseph-form covariance update is enabled (ngh_kf only)."""
        return self._joseph

    @property
    def mode(self) -> str:
        """Filter mode: ``'ngh_kf'``, ``'gpb2'`` or ``'cgo'``."""
        return self._mode

    @property
    def n(self) -> int:
        """Number of observations processed so far."""
        return self._n

    @property
    def stationary_distribution(self) -> np.ndarray:
        """Stationary distribution π_∞ of the regime chain."""
        if not hasattr(self, "_pi_inf"):  # only ngh_kf pre-computes it
            self._pi_inf = self._p.stationary_distribution()
        return self._pi_inf

    def __repr__(self) -> str:
        joseph_str = ", joseph=True" if self._joseph else ""
        return (
            f"<GSSFilter(K={self._p.K}, q={self._p.q}, "
            f"s={self._p.s}, mode={self._mode!r}, n={self._n}{joseph_str})>"
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _safe_solve(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Solve A X = B robustly.

    Tries :func:`numpy.linalg.solve` first (fast LU). If A is exactly singular,
    falls back to :func:`numpy.linalg.lstsq` (SVD-based pseudo-inverse). A matrix
    that is only ill-conditioned goes through the LU, without a message.
    """
    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        logger.warning("_safe_solve: singular matrix, falling back to lstsq.")
        X, *_ = np.linalg.lstsq(A, B, rcond=None)
        return X


def _log0(x):
    """Log of probabilities with log 0 = -inf: a forbidden transition or an
    impossible regime stays impossible (a 1e-300 floor made it merely rare)."""
    with np.errstate(divide="ignore"):
        return np.log(x)


def _collapse_log(log_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge the pair weights exp(log_w[j, k]) over the departure regime j.

    Returns the log of the column sums (K,) and the weights of j given k (K, K), exact
    also for a column whose sum underflows; an impossible k gets uniform weights.
    """
    m = log_w.max(axis=0)
    dead = m == -np.inf
    w = np.exp(np.where(dead, 0.0, log_w - np.where(dead, 0.0, m)))
    tot = w.sum(axis=0)
    return np.where(dead, -np.inf, m + np.log(tot)), w / tot


def _sym(M: np.ndarray) -> np.ndarray:
    """Symmetrise a square matrix to counteract floating-point drift."""
    return 0.5 * (M + M.T)


def _stationary_moments(p_rev, F, b, SW):
    """Regime means and centred covariances of Z_{n+1} = F_k Z_n + b_k + W at stationarity.

    Solves µ(k) = F_k µ̄_k + b_k, with µ̄_k = Σ_j p_rev[j,k] µ(j), then
    Σ(k) = F_k (Σ_j p_rev[j,k] [Σ(j) + (µ(j) − µ̄_k)(µ(j) − µ̄_k)^T]) F_k^T + Σ_W(k).
    Centred: with a large level, E[Z Z^T] − µ µ^T would lose all its digits.

    Returns ``(radius, mu (K, d), Sigma (K, d, d))``, where ``radius`` is the spectral
    radius of the second-moment recursion; ``mu`` and ``Sigma`` are None when it is not
    below 1 (no stationary law).
    """
    K, d = b.shape
    # Each component in units of its noise: no effect of the units of Z.
    sd = np.sqrt(np.diagonal(SW, axis1=1, axis2=2).mean(axis=0))  # (d,)
    SW, F, b = SW / np.outer(sd, sd), F * sd / sd[:, None], b / sd
    FF = np.einsum("kab,kcd->kacbd", F, F).reshape(K, d**2, d**2)  # F_k ⊗ F_k
    T2 = np.einsum("jk,kab->kajb", p_rev, FF).reshape(K * d**2, K * d**2)
    radius = float(np.abs(np.linalg.eigvals(T2)).max())
    # Margin: the eigenvalue 1 of an integrated model is computed up to ~1e-5.
    if radius >= 1.0 - 1e-4:
        return radius, None, None
    T1 = np.einsum("jk,kab->kajb", p_rev, F).reshape(K * d, K * d)
    mu = np.linalg.solve(np.eye(K * d) - T1, b.ravel()).reshape(K, d)
    dev = mu[:, None] - np.einsum("jk,ja->ka", p_rev, mu)  # (j, k): µ(j) − µ̄_k
    Q = F @ np.einsum("jk,jka,jkb->kab", p_rev, dev, dev) @ F.swapaxes(-1, -2) + SW
    Sig = np.linalg.solve(np.eye(K * d**2) - T2, Q.ravel()).reshape(K, d, d)
    return radius, mu * sd, _sym_stack(Sig) * np.outer(sd, sd)


def _precompute_gaussian_logpdf(cov: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Pre-factorise a covariance for fast, repeated Gaussian log-density.

    Returns ``(prec, log_norm)`` such that, for a deviation
    ``dev = (x − mean).ravel()``,

        log N(x; mean, cov) = log_norm − 0.5 · ‖prec @ dev‖².

    This is mathematically identical to
    :func:`scipy.stats.multivariate_normal.logpdf` with
    ``allow_singular=True`` (for a singular *cov*, on the support of the law only:
    scipy gives −∞ outside it, this function does not), but the expensive
    factorisation of *cov* is done **once** here instead of on every call. The hot per-step loop
    then only needs one small matrix–vector product (see
    :func:`_fast_logpdf`), which removes the O(N·K²) eigen-decompositions
    that ``multivariate_normal.logpdf`` would otherwise perform.

    The common path uses the Cholesky factor (``cov`` is positive definite
    here: Γ(j,k) = C_k P_post(j) C_kᵀ + Σ_V(k) with Σ_V ≻ 0). If Cholesky fails
    on a (near-)singular covariance, it falls back to an eigen-decomposition
    pseudo-inverse with the same tolerance scipy uses for
    ``allow_singular=True`` — so degenerate models keep the previous
    behaviour.
    """
    s = cov.shape[0]
    try:
        L = np.linalg.cholesky(cov)  # cov = L Lᵀ, lower-triangular
        prec = np.linalg.inv(L)  # ‖prec @ dev‖² = devᵀ cov⁻¹ dev
        log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_norm = -0.5 * (s * _LOG_2PI + log_det)
        return prec, log_norm
    except np.linalg.LinAlgError:
        # Pseudo-inverse fallback mirroring scipy's allow_singular=True.
        vals, vecs = np.linalg.eigh(_sym(cov))
        eps = 1e6 * np.finfo(np.float64).eps * max(float(vals.max()), 0.0)
        keep = vals > eps
        d = vals[keep]
        # prec = (vecs[:, keep] / sqrt(d))ᵀ  ⇒  ‖prec @ dev‖² = Mahalanobis.
        prec = (vecs[:, keep] / np.sqrt(d)).T
        log_norm = -0.5 * (int(keep.sum()) * _LOG_2PI + float(np.sum(np.log(d))))
        return prec, log_norm


def _fast_logpdf(dev: np.ndarray, prec: np.ndarray, log_norm: float) -> float:
    """
    Gaussian log-density from a pre-factorised covariance.

    Parameters
    ----------
    dev : ndarray (s,)
        Centred observation ``(x − mean).ravel()``.
    prec, log_norm
        Output of :func:`_precompute_gaussian_logpdf` for the covariance.
    """
    z = prec @ dev
    return log_norm - 0.5 * float(z @ z)


def _sym_stack(M: np.ndarray) -> np.ndarray:
    """Symmetric part of a stack of matrices."""
    return 0.5 * (M + M.swapaxes(-1, -2))


def _psd_floor(M: np.ndarray) -> np.ndarray:
    """
    Project M onto the PSD cone: negative eigenvalues (round-off) are set to 0.

    A small positive eigenvalue is kept whatever its size: it may only mean
    that the data are in small units.
    """
    if M.shape == (1, 1):
        return np.maximum(M, 0.0)
    vals, vecs = np.linalg.eigh(_sym(M))
    if vals.min() >= 0.0:
        return M  # already PSD — nothing to do
    return vecs @ np.diag(np.maximum(vals, 0.0)) @ vecs.T


def _mix(
    pi: np.ndarray,
    E_x_r: list[np.ndarray],
    Var_x_r: list[np.ndarray],
    K: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Marginalise over regimes.

    E[X|y]     = Σ_r π(r) E[X|r,y]
    E[XX^T|y]  = Σ_r π(r) (Var[X|r,y] + E[X|r,y] E[X|r,y]^T)
    """
    E_x = sum(pi[r] * E_x_r[r] for r in range(K))
    E_xx = sum(pi[r] * (Var_x_r[r] + E_x_r[r] @ E_x_r[r].T) for r in range(K))
    V = sum(pi[r] * (Var_x_r[r] + (E_x_r[r] - E_x) @ (E_x_r[r] - E_x).T) for r in range(K))
    return E_x, _sym(E_xx), _sym(V)
