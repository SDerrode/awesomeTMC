#!/usr/bin/env python3
"""
awesometmc/learning/supervised.py
==========================
Supervised estimation of a GSS model from fully-observed (R, X, Y) data.

Given a CSV produced by ``awesometmc-simulate`` (columns: n, r, x_0, …, x_{q-1},
y_0, …, y_{s-1}), this module estimates all model parameters by ordinary
least squares (OLS) per regime, or by maximum likelihood under the
AB constraint A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D when it is requested,
and saves the result as a ready-to-use model file.

Estimation approach
-------------------
For each regime k the model is

    Z_{n+1} = F(k) Z_n + b(k) + W_{n+1}   (W_{n+1} ~ N(0, Σ_W(k)))

Step 1 — free OLS
    Collect all pairs (Z_n, Z_{n+1}) for which r_{n+1} = k, augment with
    a constant column, and solve the least-squares problem.  This yields
    F(k), b(k), and the sample noise covariance Σ_W(k).

Step 2 — Δ = 0 (optional)
    Zero out the off-diagonal block Δ(k) of Σ_W(k).

With ``--constraint ab`` the fit is the maximum of the likelihood under
A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D, in closed form (two regressions, see
:func:`_fit_ab`), which makes AB hold uniformly in Σ(r₁) for every regime pair.

The Markov transition matrix P is estimated by maximum-likelihood
(transition frequency counts, then row-normalise).

Usage
-----
    python -m awesometmc.learning.supervised <csv> [OPTIONS]

Options
-------
    csv                    Path to the simulation CSV (required)
    --constraint ab   Apply the AB constraint
    --delta-zero           Force Δ(k)=0
    --output PATH          Output .py path (default: <model name>.py in the current
                           directory; an existing file is then not overwritten)
    --model-name NAME      File/class base name (default: model_learned_K…)
    -v, --verbose          Print per-regime fit summaries

Examples
--------
    python -m awesometmc.learning.supervised data/simulated/sim.csv
    python -m awesometmc.learning.supervised data/simulated/sim.csv --constraint ab -v
    python -m awesometmc.learning.supervised data/simulated/sim.csv \\
        --constraint ab --delta-zero --output awesometmc/models/my_model.py
"""

from __future__ import annotations

import argparse
import csv as _csv_mod
import keyword
import logging
import pathlib
import re
import shlex
import sys
from datetime import datetime

import numpy as np

from awesometmc.utils.csv_checks import step_problem

__all__ = ["fit_supervised"]

_log = logging.getLogger("awesomeTMC.learning.supervised")


# ---------------------------------------------------------------------------
# CSV reader
# ---------------------------------------------------------------------------


def _read_csv(
    path: pathlib.Path,
    need_r: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, int, int, int]:
    """
    Read a simulation CSV and return ``(rs, xs, ys, K, q, s)``.

    Expected header columns: ``n, r, x_0, …, x_{q-1}, y_0, …, y_{s-1}``
    (the format produced by :class:`awesometmc.classes.GSSSimulator`).

    Parameters
    ----------
    path : pathlib.Path
        Path to the CSV file.
    need_r : bool
        If False, the column ``r`` is neither required nor read: ``rs`` is None, K = 0.

    Returns
    -------
    rs : ndarray (N,)   int   — regime sequence
    xs : ndarray (N, q) float — hidden state
    ys : ndarray (N, s) float — observed state
    K  : int            — number of regimes (= max(r) + 1)
    q  : int            — hidden dimension
    s  : int            — observed dimension

    Raises
    ------
    ValueError
        If the CSV is empty, required columns are missing, data cannot be parsed or
        are not finite, or ``n`` does not go up by 1 at each row.
    """
    with path.open(newline="", encoding="utf-8-sig") as fh:  # Excel writes a BOM
        reader = _csv_mod.reader(fh)
        header = [h.strip() for h in next(reader, [])]
        # (line of the file, cells); a line with no value (often the last ones) is skipped
        rows = [(i, row) for i, row in enumerate(reader, 2) if any(c.strip() for c in row)]

    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    if len(header) == 1 and (";" in header[0] or "\t" in header[0]):
        raise ValueError(
            "the columns must be separated by commas (and numbers written with a decimal "
            f"point); the first line is {header[0]!r}"
        )

    # Mandatory columns
    if "n" not in header:
        raise ValueError("Missing required column 'n' in CSV header.")
    if need_r and "r" not in header:
        raise ValueError("Missing required column 'r' in CSV header.")

    idx_n = header.index("n")
    idx_r = header.index("r") if need_r else None

    # x_0, x_1, … and y_0, y_1, … in this order; any other column is ignored
    x_cols, y_cols, u_cols = (
        sorted((h for h in header if re.fullmatch(f"{v}_[0-9]+", h)), key=lambda h: int(h[2:]))
        for v in "xyu"
    )
    if u_cols:
        # shortcut: the fits have no input term (G); an input would be absorbed
        # into the noise covariances, so refuse rather than estimate it wrongly.
        raise ValueError(
            f"the CSV holds exogenous input columns {u_cols}: fitting a model with an "
            "input is not supported (the input would be absorbed into the noise)."
        )
    if not x_cols:
        raise ValueError("No 'x_*' columns found in CSV header.")
    if not y_cols:
        raise ValueError("No 'y_*' columns found in CSV header.")
    for v, cols in (("x", x_cols), ("y", y_cols)):
        if cols != [f"{v}_{i}" for i in range(len(cols))]:
            raise ValueError(f"the columns {cols} must be {v}_0, {v}_1, …, each one once")

    q = len(x_cols)
    s = len(y_cols)
    x_idx = [header.index(h) for h in x_cols]
    y_idx = [header.index(h) for h in y_cols]

    N = len(rows)
    ns = np.empty(N, dtype=float)
    rs = np.zeros(N, dtype=int)
    xs = np.empty((N, q), dtype=float)
    ys = np.empty((N, s), dtype=float)

    for i, (line, row) in enumerate(rows):
        try:
            ns[i] = float(row[idx_n])
            if need_r:
                r = float(row[idx_r])
                if r < 0 or not r.is_integer():
                    raise ValueError(f"regime r = {row[idx_r].strip()} is not an integer >= 0")
                rs[i] = int(r)
            for j, xi in enumerate(x_idx):
                xs[i, j] = float(row[xi])
            for j, yi in enumerate(y_idx):
                ys[i, j] = float(row[yi])
            if not (np.isfinite(xs[i]).all() and np.isfinite(ys[i]).all()):
                raise ValueError("missing or infinite value in the columns x_* or y_*")
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Error parsing CSV row {line}: {exc}") from exc

    problem = step_problem(ns)
    if problem:
        raise ValueError(problem)
    if not need_r:
        return None, xs, ys, 0, q, s
    if rs.min() > 0:
        raise ValueError(
            f"the regimes r must be numbered from 0, but the smallest one is {rs.min()}"
        )
    K = int(rs.max()) + 1
    return rs, xs, ys, K, q, s


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------


def _nearest_spd(M: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Return the nearest symmetric positive-definite matrix to *M*.

    Symmetrises M, then raises the eigenvalues of its correlation matrix to *eps*
    times the largest one: the floor does not depend on the unit of each component.
    A component without a positive variance takes the scale of the largest one
    (1 if there is none). This avoids degenerate covariance matrices due to
    limited data or near-collinear residuals.
    """
    M = (M + M.T) / 2.0
    var = np.diagonal(M)
    top = float(var.max())
    sd = np.sqrt(np.where(var > 0, var, top if top > 0 else 1.0))
    vals, vecs = np.linalg.eigh(M / np.outer(sd, sd))
    top = float(vals.max())
    vals = np.maximum(vals, eps * top if top > 0 else eps)
    R = (vecs * vals) @ vecs.T * np.outer(sd, sd)
    return (R + R.T) / 2.0


def _wls(X: np.ndarray, Y: np.ndarray, w: np.ndarray):
    """Weighted least squares of Y (N, t) on X (N, d) and a constant.

    Both sides are centred and the columns of X scaled, so that neither the level
    nor the units of the data make ``lstsq`` drop a direction. Returns the slope
    (t, d), the intercept (t,) and the weighted covariance (t, t) of the residuals.
    """
    wn = w / w.sum()
    mx, my = wn @ X, wn @ Y
    Xc, Yc = X - mx, Y - my
    sd = np.sqrt(wn @ Xc**2)
    sd = np.where(sd > 1e-13 * np.abs(mx), sd, np.inf)  # a constant column: slope 0
    rw = np.sqrt(wn)[:, None]
    slope = np.linalg.lstsq(rw * Xc / sd, rw * Yc, rcond=None)[0].T / sd
    res = Yc - Xc @ slope.T
    cov = res.T @ (wn[:, None] * res)
    # an exact fit leaves a round-off variance: keep it positive, far below the data
    i = np.arange(len(cov))
    cov[i, i] = np.maximum(cov[i, i], 1e-14 * (wn @ Yc**2))
    return slope, my - slope @ mx, cov


def _spd_noise_blocks(SU, Dt, SV, delta_zero=False):
    """Floor the whole Sigma_W = [[SU, Dt], [Dt^T, SV]] (flooring SU and SV
    separately can leave Sigma_W indefinite), then split it back."""
    q = SU.shape[0]
    S = _nearest_spd(np.block([[SU, Dt], [Dt.T, SV]]))
    Dt = np.zeros_like(Dt) if delta_zero else S[:q, q:]
    return S[:q, :q], Dt, S[q:, q:]


# ---------------------------------------------------------------------------
# Per-regime OLS
# ---------------------------------------------------------------------------


def _fit_ab(
    Z_curr: np.ndarray,  # (N, dim_z)  Z_n
    Z_next: np.ndarray,  # (N, dim_z)  Z_{n+1}
    w: np.ndarray,  # (N,)  nonnegative weights, positive sum
    q: int,
    s: int,
    delta_zero: bool,
):
    """
    Weighted maximum-likelihood fit of one regime under the AB constraint.

    Under AB, X_{n+1} = M Y_{n+1} + c + e with e independent of (Z_n, V_{n+1}):
    the likelihood splits into two free regressions,

        Y_{n+1} on (Z_n, 1)      → C, D, b_Y, Σ_V
        X_{n+1} on (Y_{n+1}, 1)  → M, c, Σ_e        (M = 0 if *delta_zero*)

    and A = M C, B = M D, b_X = c + M b_Y, Δ = M Σ_V, Σ_U = Σ_e + M Σ_V Mᵀ.
    Same 8-tuple as :func:`_fit_regime`.
    """
    from awesometmc.utils.ab_constraint import compute_AB

    X1, Y1 = Z_next[:, :q], Z_next[:, q:]
    CD, b_y, SV = _wls(Z_curr, Y1, w)
    C, D = CD[:, :q], CD[:, q:]
    M, c, Se = _wls(0.0 * Y1 if delta_zero else Y1, X1, w)
    SU, Dt, SV = _spd_noise_blocks(Se + M @ SV @ M.T, M @ SV, SV, delta_zero)
    A, B = compute_AB(C, D, Dt, SV)  # from the (possibly floored) Σ_W: AB exact
    return A, B, C, D, SU, Dt, SV, np.concatenate([c + M @ b_y, b_y])[:, None]


def _fit_regime(
    Z_curr: np.ndarray,  # (N_k, dim_z)  Z_n   for transitions arriving in k
    Z_next: np.ndarray,  # (N_k, dim_z)  Z_{n+1}
    q: int,
    s: int,
    constraint: str | None,
    delta_zero: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,  # A, B, C, D
    np.ndarray,
    np.ndarray,
    np.ndarray,  # Sigma_U, Delta, Sigma_V
    np.ndarray,  # b  (dim_z, 1)
]:
    """
    Estimate F(k), b(k), Σ_W(k) for one regime by OLS, with optional Δ=0
    post-processing; under the AB constraint, by :func:`_fit_ab` instead.

    OLS model
    ---------
    Z_{n+1} ≈ F Z_n + b, by :func:`_wls`.
    The noise covariance is estimated as the sample covariance of the
    residuals (MLE, divided by N_k).

    Post-processing order
    ---------------------
    1. If *delta_zero*: set Δ block of Σ_W to zero.
    2. Clamp Σ_U, Σ_V to nearest SPD (numerical safety).
    """
    N_k, dim_z = Z_curr.shape
    if constraint == "ab":
        return _fit_ab(Z_curr, Z_next, np.ones(N_k), q, s, delta_zero)

    # OLS — minimum-norm solution handles underdetermined cases
    F_full, b_full, SigW = _wls(Z_curr, Z_next, np.ones(N_k))
    b_full = b_full.reshape(dim_z, 1)

    # Extract blocks
    A = F_full[:q, :q]  # (q, q)
    B = F_full[:q, q:]  # (q, s)
    C = F_full[q:, :q]  # (s, q)
    D = F_full[q:, q:]  # (s, s)

    SU = SigW[:q, :q]  # (q, q)  Σ_U
    Dt = SigW[:q, q:]  # (q, s)  Δ
    SV = SigW[q:, q:]  # (s, s)  Σ_V

    # --- Step 1: enforce Δ = 0 ---
    if delta_zero:
        Dt = np.zeros((q, s))

    # --- Step 2: clamp covariance blocks to SPD ---
    SU, Dt, SV = _spd_noise_blocks(SU, Dt, SV, delta_zero)

    return A, B, C, D, SU, Dt, SV, b_full


# ---------------------------------------------------------------------------
# Full supervised fit
# ---------------------------------------------------------------------------


def fit_supervised(
    rs: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    K: int,
    q: int,
    s: int,
    constraint: str | None = None,
    delta_zero: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Estimate all GSS parameters from fully observed (R, X, Y) data.

    Parameters
    ----------
    rs : ndarray (N,) int
        Regime sequence.
    xs : ndarray (N, q) float
        Hidden-state sequence.
    ys : ndarray (N, s) float
        Observed-state sequence.
    K, q, s : int
        Model dimensions.
    constraint : None | 'ab'
        If ``'ab'``, maximum likelihood under A = Δ Σ_V⁻¹ C, B = Δ Σ_V⁻¹ D.
        ``None`` means no constraint.
    delta_zero : bool
        Force Δ(k) = 0 (zero cross-covariance) for all regimes.
    verbose : bool
        Print per-regime summaries to stdout.

    Returns
    -------
    dict with keys:
        K, q, s, P,
        A_list, B_list, C_list, D_list,
        Sigma_U_list, Delta_list, Sigma_V_list,
        pi0 (always None → stationary distribution),
        mu_z0_list, Sigma_z0_list,
        b_list

    Raises
    ------
    ValueError
        If any regime never appears as a *source* in the transition
        sequence (cannot estimate P row), or appears as a *destination* in no more
        than q + s + 1 transitions (cannot estimate F(k) and Σ_W(k)).
    """
    if constraint not in (None, "ab"):
        raise ValueError(f"constraint must be None or 'ab', got {constraint!r}")
    dim_z = q + s
    N = len(rs)

    # ------------------------------------------------------------------
    # Estimate Markov transition matrix P from frequency counts
    # ------------------------------------------------------------------
    P = np.zeros((K, K))
    for n in range(N - 1):
        P[rs[n], rs[n + 1]] += 1

    row_sums = P.sum(axis=1)
    missing_src = np.where(row_sums == 0)[0]
    if missing_src.size > 0:
        raise ValueError(
            f"Regime(s) {missing_src.tolist()} never appear as a transition source — "
            "cannot estimate the corresponding row(s) of P."
        )
    P = P / row_sums[:, np.newaxis]

    # ------------------------------------------------------------------
    # Stack Z = [X; Y]  — shape (N, dim_z)
    # ------------------------------------------------------------------
    Z = np.hstack([xs, ys])

    # ------------------------------------------------------------------
    # Per-regime OLS
    # ------------------------------------------------------------------
    A_list, B_list, C_list, D_list = [], [], [], []
    SU_list, Dt_list, SV_list, b_list = [], [], [], []
    mu_z0_list, Sigma_z0_list = [], []

    for k in range(K):
        # Indices n such that r_{n+1} = k  (transitions arriving at k)
        mask = rs[1:] == k  # length N-1
        idx = np.where(mask)[0]  # into 0 … N-2

        if idx.size == 0:
            raise ValueError(
                f"Regime k={k} never appears as a transition destination — "
                "cannot estimate F(k) by OLS."
            )

        Z_curr = Z[idx]  # Z_n
        Z_next = Z[idx + 1]  # Z_{n+1}
        N_k = idx.size

        _log.info("Regime k=%d: %d transitions (OLS)", k, N_k)
        if verbose:
            print(f"  Regime k={k}: {N_k} transitions for OLS")
        if N_k <= dim_z + 1:
            raise ValueError(
                f"Regime k={k}: {N_k} transition(s) for {dim_z + 1} coefficients per "
                "equation — the fit is exact and leaves no residual to estimate the noise."
            )
        if N_k < 2 * (dim_z + 1):
            _log.warning(
                "Regime k=%d: only %d transitions for %d coefficients per equation — "
                "its noise covariance is unreliable.",
                k,
                N_k,
                dim_z + 1,
            )

        try:
            A, B, C, D, SU, Dt, SV, b_vec = _fit_regime(
                Z_curr, Z_next, q, s, constraint, delta_zero
            )
        except ValueError as exc:
            raise ValueError(f"Regime k={k}: {exc}") from exc

        A_list.append(A)
        B_list.append(B)
        C_list.append(C)
        D_list.append(D)
        SU_list.append(SU)
        Dt_list.append(Dt)
        SV_list.append(SV)
        b_list.append(b_vec)

        # Initial conditions: sample moments over all Z in regime k
        in_k = rs == k
        n_in_k = in_k.sum()
        if n_in_k >= 2:
            Z_k = Z[in_k]
            mu_z0_list.append(Z_k.mean(axis=0).reshape(dim_z, 1))
            cov_k = np.cov(Z_k, rowvar=False)
            Sigma_z0_list.append(_nearest_spd(np.atleast_2d(cov_k)))
        else:
            _log.warning(
                "Regime k=%d has only %d time-step(s) — "
                "using zero mean and identity covariance for μ_z0, Σ_z0.",
                k,
                n_in_k,
            )
            mu_z0_list.append(np.zeros((dim_z, 1)))
            Sigma_z0_list.append(np.eye(dim_z))

    return {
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
        "pi0": None,
        "mu_z0_list": mu_z0_list,
        "Sigma_z0_list": Sigma_z0_list,
        "b_list": b_list,
    }


# ---------------------------------------------------------------------------
# Code generation
# ---------------------------------------------------------------------------


def _fmt_arr(arr: np.ndarray) -> str:
    """
    Format a 2-D numpy array as a compact ``np.array(…)`` literal.

    Continuation rows are aligned under the opening bracket, matching the
    style produced by the awesomeTMC GUI.  Values are written with the
    shortest repr that reads back to the same float, so a model file reloads
    exactly (10 digits broke the AB constraint of a fitted model at 5e-10).
    """
    prefix = "np.array(["
    align = " " * len(prefix)
    rows = []
    for r in range(arr.shape[0]):
        vals = ", ".join(repr(float(v)) for v in arr[r])
        rows.append(f"[{vals}]")
    inner = (",\n" + align).join(rows)
    return f"{prefix}{inner}])"


def _fmt_list(arrays: list[np.ndarray], field_indent: int = 4) -> str:
    """Format a list of arrays, one per line, aligned past the ``[``."""
    pad = " " * (field_indent + 1)
    items = [_fmt_arr(a) for a in arrays]
    if len(items) == 1:
        return f"[{items[0]}]"
    joined = (",\n" + pad).join(items)
    return f"[{joined}]"


def _generate_model_code(
    params: dict,
    class_name: str,
    file_stem: str,
    source_csv: str,
    constraint: str | None,
    delta_zero: bool,
) -> str:
    """
    Render the source code for a :class:`BaseGSSModel` subclass.

    The generated file is self-contained and importable with
    ``awesometmc-simulate --model <path of the file> …``.
    """
    K, q, s = params["K"], params["q"], params["s"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    constraint_line = f"Constraint : {constraint.upper()}" if constraint else "Constraint : none"
    delta_line = "Delta=0    : yes" if delta_zero else "Delta=0    : no"

    # A backslash (Windows path) or a quote would break the docstrings written below.
    source_csv, file_stem = (
        t.replace("\\", "/").replace('"', "'") for t in (source_csv, file_stem)
    )

    lines: list[str] = [
        "#!/usr/bin/env python3",
        "# -*- coding: utf-8 -*-",
        '"""',
        f"{file_stem}.py",
        "=" * (len(file_stem) + 3),
        f"GSS model: K={K} states, q={q} (hidden), s={s} (observed).",
        "",
        "Estimated by supervised OLS from fully-observed (R,X,Y) data.",
        f"Source CSV : {source_csv}",
        f"Estimated  : {timestamp}",
        constraint_line,
        delta_line,
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "",
        "from awesometmc.models.base_gss_model import BaseGSSModel",
        "",
        f'__all__ = ["{class_name}"]',
        "",
        "",
        f"class {class_name}(BaseGSSModel):",
        f'    """GSS model estimated from {pathlib.Path(source_csv).name} '
        f'(K={K}, q={q}, s={s})."""',
        "",
        f"    K: int = {K}",
        f"    q: int = {q}",
        f"    s: int = {s}",
        "",
        "    # --- Markov chain ---",
        f"    P: np.ndarray = {_fmt_arr(params['P'])}",
        "",
        "    # --- Dynamics: F(k) = [[A_k, B_k], [C_k, D_k]] ---",
        f"    A_list: list[np.ndarray] = {_fmt_list(params['A_list'])}",
        f"    B_list: list[np.ndarray] = {_fmt_list(params['B_list'])}",
        f"    C_list: list[np.ndarray] = {_fmt_list(params['C_list'])}",
        f"    D_list: list[np.ndarray] = {_fmt_list(params['D_list'])}",
        "",
        "    # --- Noise covariances: Σ_W(k) = [[Σ_U, Δ], [Δᵀ, Σ_V]] ---",
        f"    Sigma_U_list: list[np.ndarray] = {_fmt_list(params['Sigma_U_list'])}",
        f"    Delta_list:   list[np.ndarray] = {_fmt_list(params['Delta_list'])}",
        f"    Sigma_V_list: list[np.ndarray] = {_fmt_list(params['Sigma_V_list'])}",
        "",
        "    # --- Drift bias ---",
        f"    b_list: list[np.ndarray] = {_fmt_list(params['b_list'])}",
        "",
        "    # --- Initial conditions ---",
        "    pi0: np.ndarray | None = None   # None → stationary distribution",
        "",
        f"    mu_z0_list:    list[np.ndarray] = {_fmt_list(params['mu_z0_list'])}",
        f"    Sigma_z0_list: list[np.ndarray] = {_fmt_list(params['Sigma_z0_list'])}",
        "",
        "    # ------------------------------------------------------------------",
        "",
        "    def get_params(self) -> dict:",
        "        return {",
        '            "K": self.K, "q": self.q, "s": self.s, "P": self.P,',
        '            "A_list": self.A_list, "B_list": self.B_list,',
        '            "C_list": self.C_list, "D_list": self.D_list,',
        '            "Sigma_U_list": self.Sigma_U_list,',
        '            "Delta_list": self.Delta_list,',
        '            "Sigma_V_list": self.Sigma_V_list,',
        '            "pi0": self.pi0,',
        '            "mu_z0_list": self.mu_z0_list,',
        '            "Sigma_z0_list": self.Sigma_z0_list,',
        '            "b_list": self.b_list,',
        "        }",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


def _class_name_from_stem(stem: str) -> str:
    """Convert a file stem to a CamelCase class name, always a valid Python name."""
    name = "".join(word.capitalize() for word in re.split(r"[\W_]+", stem))
    return name if name.isidentifier() and not keyword.iskeyword(name) else f"Model{name}"


def _auto_model_stem(K: int, q: int, s: int) -> str:
    return f"model_learned_K{K}_q{q}_s{s}"


def _output_path(args: argparse.Namespace, auto_stem: str) -> pathlib.Path:
    """Where to write the model. Called before the fit: a default name that is already
    taken ends the program there, so that no earlier model is lost."""
    if args.output is not None:
        out = pathlib.Path(args.output).resolve()
        return out if out.suffix == ".py" else out.with_name(f"{out.name}.py")
    stem = auto_stem if args.model_name is None else pathlib.Path(args.model_name).stem
    out = pathlib.Path.cwd() / f"{stem}.py"
    if out.exists():
        print(f"Error: {out} exists. Give --output to choose the file.", file=sys.stderr)
        sys.exit(1)
    return out


def _save_model(
    params: dict,
    args: argparse.Namespace,
    out_path: pathlib.Path,
    csv_path: pathlib.Path,
    em_note: str | None = None,
) -> None:
    """Write the model file, and say how to use it."""
    stem = out_path.stem if args.model_name is None else pathlib.Path(args.model_name).stem
    class_name = _class_name_from_stem(stem)
    code = _generate_model_code(
        params=params,
        class_name=class_name,
        file_stem=stem,
        source_csv=str(csv_path),
        constraint=args.constraint,
        delta_zero=args.delta_zero,
    )
    if em_note is not None:
        code = code.replace(
            "Estimated by supervised OLS from fully-observed (R,X,Y) data.",
            f"Estimated by Baum-Welch EM from (X,Y) data — R hidden.  {em_note}",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")

    print(f"\nModel saved   : {out_path}")
    print(f"Class name    : {class_name}")
    print(
        f"Use with      : awesometmc-simulate --model {shlex.quote(str(out_path))} -N 1000 --seed 42"
    )


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m awesometmc.learning.supervised",
        description=(
            "Estimate a GSS model by supervised OLS from fully-observed "
            "(R, X, Y) data and write a ready-to-use model file."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "csv",
        metavar="CSV",
        help="Path to the simulation CSV (columns: n, r, x_0, …, y_0, …).",
    )
    parser.add_argument(
        "--constraint",
        choices=["ab"],
        default=None,
        metavar="TARGET",
        help=(
            "Maximum likelihood under the AB constraint: "
            "A(k) = Δ(k) Σ_V(k)⁻¹ C(k) and B(k) = Δ(k) Σ_V(k)⁻¹ D(k)."
        ),
    )
    parser.add_argument(
        "--delta-zero",
        action="store_true",
        help="Force Δ(k) = 0 (zero cross-covariance block).",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Destination .py file.  Default: <model name>.py in the current directory.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        metavar="NAME",
        help=(
            "Base name (file stem) for the generated model "
            "(e.g. model_my_gss).  "
            "Default: model_learned_K<K>_q<q>_s<s>."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print per-regime fit summaries.",
    )
    return parser


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-8s %(name)s — %(message)s",
        stream=sys.stdout,
    )

    csv_path = pathlib.Path(args.csv).resolve()
    if not csv_path.exists():
        print(f"Error: CSV file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    # --- Read data ---
    if args.verbose:
        print(f"Reading {csv_path} …")
    try:
        rs, xs, ys, K, q, s = _read_csv(csv_path)
    except ValueError as exc:
        print(f"Error reading CSV: {exc}", file=sys.stderr)
        sys.exit(1)

    N = len(rs)
    if args.verbose:
        print(f"Data loaded: N={N}, K={K}, q={q}, s={s}")
        for k in range(K):
            print(f"  Regime k={k}: {(rs == k).sum()} time steps")

    out_path = _output_path(args, _auto_model_stem(K, q, s))

    # --- Fit ---
    if args.verbose:
        print(f"\nFitting (constraint={args.constraint!r}, delta_zero={args.delta_zero}) …")
    try:
        params = fit_supervised(
            rs,
            xs,
            ys,
            K,
            q,
            s,
            constraint=args.constraint,
            delta_zero=args.delta_zero,
            verbose=args.verbose,
        )
    except ValueError as exc:
        print(f"Error during fitting: {exc}", file=sys.stderr)
        sys.exit(1)

    _save_model(params, args, out_path, csv_path)

    if args.verbose:
        print("\nEstimated P:")
        print(params["P"])
        for k in range(K):
            print(f"\nRegime k={k}:")
            print(f"  A =\n{params['A_list'][k]}")
            print(f"  B =\n{params['B_list'][k]}")
            print(f"  C =\n{params['C_list'][k]}")
            print(f"  D =\n{params['D_list'][k]}")
            print(f"  Σ_U =\n{params['Sigma_U_list'][k]}")
            print(f"  Δ   =\n{params['Delta_list'][k]}")
            print(f"  Σ_V =\n{params['Sigma_V_list'][k]}")
            print(f"  b   = {params['b_list'][k].ravel()}")


if __name__ == "__main__":
    main()
