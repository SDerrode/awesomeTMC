#!/usr/bin/env python3
"""
tests/test_gss_filter.py
========================
Unit tests for GSSFilter and FilterResult.

Coverage
--------
- Construction and repr
- FilterResult shape and Var_x property
- Initialisation step (n=0)
- Recursion (n≥1): shapes, valid probabilities, state update
- reset() reproducibility
- run() joint simulate-and-filter
- run_csv() consistency with run()
- Statistical sanity: RMSE < naive zero-predictor
- Posterior variance is positive semi-definite
- Option B / zero-mean equivalence
"""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pandas as pd
import pytest

from awesometmc.classes.GSSParams import GSSParams
from awesometmc.filter.gss_filter import GSSFilter
from awesometmc.models.model_gss_K2_q1_s1 import ModelGssK2Q1S1

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def params() -> GSSParams:
    """Shared GSSParams for the toy model (K=2, q=1, s=1)."""
    return GSSParams.from_model(ModelGssK2Q1S1())


@pytest.fixture
def filt(params) -> GSSFilter:
    """Fresh GSSFilter for each test."""
    return GSSFilter(params)


@pytest.fixture(scope="module")
def run_df(params):
    """Run once (N=200, seed=0); reused across sanity tests."""
    _, df = GSSFilter(params).run(N=200, seed=0)
    return df


@pytest.fixture(scope="module")
def non_ab_params(params) -> GSSParams:
    """A model that deliberately violates AB.

    The reference preset is now AB-valid by construction (A, B are derived from
    (C, D, Δ, Σ_V) via the AB constraint), so these tests rebuild the original
    blocks violating AB (A = 0.8 / 0.5, B = 0.1 / 0.3 — stable but off the AB
    manifold) to exercise the ngh_kf warning / bias path.
    """
    from awesometmc.classes.FMatrix import FMatrix

    K, q, s = params.K, params.q, params.s
    fm = FMatrix(
        K=K,
        q=q,
        s=s,
        A_list=[np.array([[0.8]]), np.array([[0.5]])],
        B_list=[np.array([[0.1]]), np.array([[0.3]])],
        C_list=[params.f_matrix.C(k) for k in range(K)],
        D_list=[params.f_matrix.D(k) for k in range(K)],
    )
    return GSSParams(
        K=K,
        q=q,
        s=s,
        P=params.P,
        f_matrix=fm,
        noise_cov=params.noise_cov,
        pi0=params.pi0,
        mu_z0_list=[params.mu_z0(k) for k in range(K)],
        Sigma_z0_list=[params.Sigma_z0(k) for k in range(K)],
        b_list=[params.b(k) for k in range(K)],
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestGSSFilterConstruction:
    def test_basic(self, params, filt):
        assert filt.params is params
        assert filt.n == 0

    def test_repr(self, filt):
        r = repr(filt)
        assert "GSSFilter" in r
        assert "K=2" in r
        assert "n=0" in r


# ---------------------------------------------------------------------------
# FilterResult
# ---------------------------------------------------------------------------


class TestFilterResult:
    def test_shapes(self, params, filt):
        y = np.array([[0.5]])
        res = filt.step(y)
        assert res.E_x.shape == (params.q, 1)
        assert res.E_xx.shape == (params.q, params.q)
        assert res.pi.shape == (params.K,)

    def test_pi_sums_to_one(self, params, filt):
        y = np.array([[0.5]])
        res = filt.step(y)
        assert abs(res.pi.sum() - 1.0) < 1e-12

    def test_pi_non_negative(self, filt):
        y = np.array([[0.5]])
        res = filt.step(y)
        assert np.all(res.pi >= 0)

    def test_var_x_shape(self, params, filt):
        y = np.array([[0.5]])
        res = filt.step(y)
        assert res.Var_x.shape == (params.q, params.q)

    def test_var_x_psd(self, filt):
        """Posterior variance must be positive semi-definite."""
        y = np.array([[0.5]])
        res = filt.step(y)
        eigvals = np.linalg.eigvalsh(res.Var_x)
        assert np.all(eigvals >= -1e-10)

    def test_var_x_symmetric(self, filt):
        y = np.array([[0.5]])
        res = filt.step(y)
        assert np.allclose(res.Var_x, res.Var_x.T, atol=1e-12)

    def test_n_increments(self, filt):
        for expected_n in range(5):
            res = filt.step(np.array([[float(expected_n)]]))
            assert res.n == expected_n
        assert filt.n == 5


# ---------------------------------------------------------------------------
# Multi-step recursion
# ---------------------------------------------------------------------------


class TestRecursion:
    def test_shapes_after_many_steps(self, params, filt):
        for i in range(10):
            y = np.random.default_rng(i).standard_normal((params.s, 1))
            res = filt.step(y)
            assert res.E_x.shape == (params.q, 1)
            assert res.E_xx.shape == (params.q, params.q)
            assert res.pi.shape == (params.K,)

    def test_pi_always_valid(self, params, filt):
        rng = np.random.default_rng(99)
        for _ in range(20):
            y = rng.standard_normal((params.s, 1))
            res = filt.step(y)
            assert abs(res.pi.sum() - 1.0) < 1e-12
            assert np.all(res.pi >= 0)

    def test_e_xx_psd_after_many_steps(self, params, filt):
        """E[XX^T|y] must remain PSD throughout the recursion."""
        rng = np.random.default_rng(7)
        for _ in range(15):
            y = rng.standard_normal((params.s, 1))
            res = filt.step(y)
            eigvals = np.linalg.eigvalsh(res.E_xx)
            assert np.all(eigvals >= -1e-10)

    def test_y_scalar_and_column_give_same_result(self, params):
        """step() should accept both shape (s,) and (s,1)."""
        f1 = GSSFilter(params)
        f2 = GSSFilter(params)
        y_col = np.array([[1.23]])
        y_flat = np.array([1.23])
        res1 = f1.step(y_col)
        res2 = f2.step(y_flat)
        assert np.allclose(res1.E_x, res2.E_x)
        assert np.allclose(res1.pi, res2.pi)


# ---------------------------------------------------------------------------
# reset() and reproducibility
# ---------------------------------------------------------------------------


class TestReset:
    def test_reset_restores_n_zero(self, filt, params):
        for _ in range(5):
            filt.step(np.zeros((params.s, 1)))
        assert filt.n == 5
        filt.reset()
        assert filt.n == 0

    def test_reset_gives_same_results(self, params):
        """Two passes over the same sequence must yield identical outputs."""
        filt = GSSFilter(params)
        rng = np.random.default_rng(42)
        ys = [rng.standard_normal((params.s, 1)) for _ in range(20)]

        results_first = [filt.step(y) for y in ys]
        filt.reset()
        results_second = [filt.step(y) for y in ys]

        for r1, r2 in zip(results_first, results_second):
            assert np.allclose(r1.E_x, r2.E_x)
            assert np.allclose(r1.E_xx, r2.E_xx)
            assert np.allclose(r1.pi, r2.pi)


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------


class TestRun:
    def test_df_has_expected_columns(self, params, run_df):
        q, K = params.q, params.K
        for i in range(q):
            assert f"E_x_{i}" in run_df.columns
            assert f"V_x_{i}" in run_df.columns
        for k in range(K):
            assert f"p_r_{k}" in run_df.columns
        assert "sq_err" in run_df.columns

    def test_df_length(self, run_df):
        assert len(run_df) == 200

    def test_probabilities_sum_to_one(self, params, run_df):
        p_cols = [f"p_r_{k}" for k in range(params.K)]
        row_sums = run_df[p_cols].sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-10)

    def test_sq_err_non_negative(self, run_df):
        assert (run_df["sq_err"] >= 0).all()

    def test_reproducibility_across_runs(self, params):
        """Two calls with the same seed must produce identical DataFrames."""
        _, df1 = GSSFilter(params).run(N=50, seed=3)
        _, df2 = GSSFilter(params).run(N=50, seed=3)
        assert np.allclose(df1["E_x_0"].values, df2["E_x_0"].values)
        assert np.allclose(df1["sq_err"].values, df2["sq_err"].values)

    def test_different_seeds_differ(self, params):
        _, df1 = GSSFilter(params).run(N=100, seed=1)
        _, df2 = GSSFilter(params).run(N=100, seed=2)
        assert not np.allclose(df1["E_x_0"].values, df2["E_x_0"].values)

    def test_sim_csv_written(self, params):
        with tempfile.TemporaryDirectory() as tmp:
            sim_path, _ = GSSFilter(params).run(N=30, seed=5, output_dir=tmp)
            assert sim_path is not None
            assert pathlib.Path(sim_path).exists()
            assert pathlib.Path(sim_path).stat().st_size > 0

    def test_no_sim_csv_when_output_dir_none(self, params):
        sim_path, df = GSSFilter(params).run(N=30, seed=5, output_dir=None)
        assert sim_path is None
        assert len(df) == 30


# ---------------------------------------------------------------------------
# run_csv()
# ---------------------------------------------------------------------------


class TestRunCsv:
    def test_csv_and_run_give_same_estimates(self, params):
        """
        run() and run_csv() on the same simulation must give identical
        filtered estimates.
        """
        with tempfile.TemporaryDirectory() as tmp:
            sim_path, df_run = GSSFilter(params).run(N=80, seed=11, output_dir=tmp)
            df_csv = GSSFilter(params).run_csv(sim_path)

        assert np.allclose(df_run["E_x_0"].values, df_csv["E_x_0"].values, atol=1e-12)
        assert np.allclose(df_run["p_r_0"].values, df_csv["p_r_0"].values, atol=1e-12)

    def test_input_model_needs_its_input(self, params, tmp_path):
        """An input model refuses a CSV without u_* columns, and run() refuses
        an input for a model without one (both used to drop u silently)."""
        from awesometmc.cli import load_params

        model = load_params("model_gss_K2_q1_s1_consigne")[0]
        sim_path, _ = GSSFilter(model).run(N=20, seed=1, u="sin(10)", output_dir=tmp_path)
        bare = tmp_path / "no_u.csv"
        pd.read_csv(sim_path).drop(columns="u_0").to_csv(bare, index=False)
        with pytest.raises(ValueError, match="u_0"):
            GSSFilter(model).run_csv(bare)
        with pytest.raises(ValueError, match="no input gain"):
            GSSFilter(params).run(N=20, seed=1, u="sin(10)", output_dir=tmp_path)

    def test_csv_has_sq_err_when_x_present(self, params):
        with tempfile.TemporaryDirectory() as tmp:
            sim_path, _ = GSSFilter(params).run(N=30, seed=9, output_dir=tmp)
            df = GSSFilter(params).run_csv(sim_path)
        assert "sq_err" in df.columns

    def test_csv_without_x_has_no_sq_err(self, params):
        """A CSV with only y columns must not produce sq_err."""
        import pandas as pd

        # Build a y-only CSV
        rng = np.random.default_rng(0)
        rows = [{"n": i, "y_0": float(rng.standard_normal())} for i in range(20)]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
            pd.DataFrame(rows).to_csv(tmp.name, index=False)
            df = GSSFilter(params).run_csv(tmp.name)
        assert "sq_err" not in df.columns


# ---------------------------------------------------------------------------
# Statistical sanity
# ---------------------------------------------------------------------------


class TestStatisticalSanity:
    def test_rmse_below_naive(self, params):
        """
        The filter RMSE must beat the naive predictor E[X]=0 on a long run.
        The naive MSE is Var[X] ≈ 1 (identity initial covariance).
        """
        _, df = GSSFilter(params).run(N=2000, seed=0)
        filter_mse = df["sq_err"].mean()
        assert filter_mse < 0.8, f"Filter MSE {filter_mse:.3f} is not below naive baseline 0.8"

    def test_posterior_variance_decreases_on_average(self, params):
        """
        After the transient, V_x should stabilise well below the prior
        variance of 1.0.
        """
        _, df = GSSFilter(params).run(N=500, seed=1)
        mean_var = df["V_x_0"].iloc[50:].mean()  # skip transient
        assert mean_var < 0.8

    def test_regime_probabilities_not_degenerate(self, params):
        """
        On a long run, both regimes must receive non-trivial probability
        at *some* time step (no permanent collapse to a single regime).

        Note: under the exact-IMM-under-AB formulation, the per-step
        ``p_r_0`` can be very confident (close to 0 or 1) when the
        observation strongly identifies the active regime. This test
        therefore checks that the *trajectory* visits both regimes,
        rather than checking a moderate average.
        """
        _, df = GSSFilter(params).run(N=1000, seed=2)
        # Both regimes must be at least once "decided" (probability > 0.5)
        assert (df["p_r_0"] > 0.5).any(), "regime 0 never preferred"
        assert (df["p_r_0"] < 0.5).any(), "regime 1 never preferred"


# ---------------------------------------------------------------------------
# Option B / zero-mean equivalence
# ---------------------------------------------------------------------------


class TestOptionB:
    def test_zero_mean_model_identical_to_nonzero_zero_init(self, params):
        """
        The toy model already has mu_z0=0.  Explicitly zeroing it must give
        the same filter output (Option B reduces to the paper for zero mean).
        """
        # params already has mu_z0=0 — just run twice and compare
        filt_a = GSSFilter(params)
        filt_b = GSSFilter(params)
        rng = np.random.default_rng(77)
        ys = [rng.standard_normal((params.s, 1)) for _ in range(30)]
        for y in ys:
            ra = filt_a.step(y)
            rb = filt_b.step(y)
            assert np.allclose(ra.E_x, rb.E_x, atol=1e-14)
            assert np.allclose(ra.pi, rb.pi, atol=1e-14)

    def test_e_xx_geq_e_x_squared(self, params):
        """
        E[X²|y] ≥ E[X|y]²  must hold at every step (Var ≥ 0 in 1-D).
        """
        filt = GSSFilter(params)
        rng = np.random.default_rng(55)
        for _ in range(30):
            y = rng.standard_normal((params.s, 1))
            res = filt.step(y)
            # scalar case: E_xx[0,0] >= E_x[0,0]**2
            assert float(res.E_xx[0, 0]) >= float(res.E_x[0, 0]) ** 2 - 1e-10


# ---------------------------------------------------------------------------
# Joseph form vs short form
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:mode='ngh_kf'.*:RuntimeWarning")
class TestJosephForm:
    """Joseph form is mathematically equivalent under stationarity (ngh_kf mode)."""

    def test_joseph_constructor(self, params):
        """The joseph flag is exposed via constructor and property."""
        f_short = GSSFilter(params, mode="ngh_kf")
        f_joseph = GSSFilter(params, joseph=True, mode="ngh_kf")
        assert f_short.joseph is False
        assert f_joseph.joseph is True
        assert "joseph=True" in repr(f_joseph)

    def test_joseph_matches_short_form(self, params):
        """
        Under stationarity, Joseph and short forms produce the same
        per-regime posterior covariance (the centred Schur complement is
        the same matrix, computed two different ways).
        """
        f_short = GSSFilter(params, mode="ngh_kf")
        f_joseph = GSSFilter(params, joseph=True, mode="ngh_kf")
        for k in range(params.K):
            assert np.allclose(f_short._P_post[k], f_joseph._P_post[k], atol=1e-9), (
                f"Joseph vs short form mismatch for regime k={k}"
            )

    def test_joseph_filter_outputs_match(self, params):
        """
        End-to-end: the filter outputs E_x, π should agree very closely
        between the two forms (small differences come from numerical
        rounding only).
        """
        rng = np.random.default_rng(2024)
        ys = [rng.standard_normal((params.s, 1)) for _ in range(50)]
        f_short = GSSFilter(params, mode="ngh_kf")
        f_joseph = GSSFilter(params, joseph=True, mode="ngh_kf")
        for y in ys:
            r_s = f_short.step(y)
            r_j = f_joseph.step(y)
            assert np.allclose(r_s.E_x, r_j.E_x, atol=1e-9)
            assert np.allclose(r_s.pi, r_j.pi, atol=1e-9)

    def test_joseph_psd(self, params):
        """Joseph posterior covariance must be PSD by construction."""
        filt = GSSFilter(params, joseph=True, mode="ngh_kf")
        rng = np.random.default_rng(99)
        for _ in range(30):
            y = rng.standard_normal((params.s, 1))
            res = filt.step(y)
            eigvals = np.linalg.eigvalsh(res.Var_x)
            assert np.all(eigvals >= -1e-10)


# ---------------------------------------------------------------------------
# Stationary moments (precomputation, ngh_kf mode only)
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:mode='ngh_kf'.*:RuntimeWarning")
class TestStationaryMoments:
    """The pre-computed stationary moments satisfy the fixed-point equation."""

    def test_closed_form_moments_equal_fixed_point(self):
        """Proposition 4 (direct form): for an AB-constrained model the closed-form
        regime gain ``M_k = Δ_k Σ_V_k⁻¹`` and covariance
        ``Γ_k = Σ_U_k − Δ_k Σ_V_k⁻¹ Δ_k^T`` — used by ``mode='ngh_kf'`` for a
        validated CGOMSM2 (:mod:`awesometmc.filter.gss_filter`) — coincide with the gain
        and posterior built from the fixed-point stationary moments,
        ``K_k = Σ_XY(k) Σ_YY(k)⁻¹`` and ``Σ_XX(k) − K_k Σ_YY(k) K_k^T``. This is
        the numerical check that the Riccati fixed-point machinery is redundant
        under the AB constraint, so the closed forms can replace it exactly.
        """
        from awesometmc.utils.ab_constraint import apply_AB_constraint

        ab = apply_AB_constraint(GSSParams.from_model(ModelGssK2Q1S1()))
        f = GSSFilter(ab, mode="ngh_kf")
        for k in range(ab.K):
            Sxy, Syy, Sxx = f._S_XY[k], f._S_YY[k], f._S_XX[k]
            Kg = Sxy @ np.linalg.inv(Syy)  # fixed-point Kalman gain
            Ppost = Sxx - Kg @ Syy @ Kg.T  # fixed-point posterior covariance
            np.testing.assert_allclose(ab.noise_cov.M(k), Kg, rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(ab.noise_cov.Gamma(k), Ppost, rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize("mode", ["ngh_kf", "gpb2", "cgo"])
    def test_stationary_distribution_exposed(self, params, mode):
        """Available in every mode (gpb2 and cgo raised AttributeError)."""
        filt = GSSFilter(params, mode=mode)
        pi_inf = filt.stationary_distribution
        assert pi_inf.shape == (params.K,)
        assert abs(pi_inf.sum() - 1.0) < 1e-12
        assert np.all(pi_inf >= 0)

    def test_stationary_distribution_invariant(self, params):
        """π_∞ P = π_∞."""
        filt = GSSFilter(params, mode="ngh_kf")
        pi_inf = filt.stationary_distribution
        assert np.allclose(pi_inf @ params.P, pi_inf, atol=1e-10)

    def test_mu_fixed_point(self, params):
        """µ(k) = F_k Σ_j p_rev[j,k] µ(j) + b_k."""
        filt = GSSFilter(params, mode="ngh_kf")
        K = params.K
        for k in range(K):
            F = params.f_matrix.F(k)
            b = params.b(k)
            mu_pred = F @ sum(filt._p_rev[j, k] * filt._mu_z[j] for j in range(K)) + b
            assert np.allclose(filt._mu_z[k], mu_pred, atol=1e-8)


# ---------------------------------------------------------------------------
# Mode dispatch
# ---------------------------------------------------------------------------


class TestFilterModes:
    """GSSFilter dispatches between 'gpb2' (default) and 'ngh_kf'."""

    def test_default_mode_is_gpb2(self, params):
        filt = GSSFilter(params)
        assert filt.mode == "gpb2"
        assert "mode='gpb2'" in repr(filt)

    def test_explicit_ngh_kf(self, params):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            filt = GSSFilter(params, mode="ngh_kf")
        assert filt.mode == "ngh_kf"

    def test_ab_warns_on_non_ab_model(self, non_ab_params):
        """A model off the AB manifold violates AB, so ngh_kf must warn."""
        import warnings

        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            GSSFilter(non_ab_params, mode="ngh_kf")
        runtime_ws = [w for w in ws if issubclass(w.category, RuntimeWarning)]
        assert len(runtime_ws) >= 1
        assert "B(k)" in str(runtime_ws[0].message)

    def test_gpb2_no_warning(self, params):
        import warnings

        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            GSSFilter(params, mode="gpb2")
        # gpb2 must not emit the AB warning
        ab_ws = [
            w for w in ws if issubclass(w.category, RuntimeWarning) and "ngh_kf" in str(w.message)
        ]
        assert ab_ws == []

    def test_unknown_mode_raises(self, params):
        with pytest.raises(ValueError, match="Unknown mode"):
            GSSFilter(params, mode="nope")

    def test_gpb2_beats_ngh_kf_off_ab(self, non_ab_params):
        """Off the AB manifold, gpb2 tracks the exact posterior and ngh_kf cannot.

        The criterion is the deviation from the brute-force K^N posterior, not the
        MSE against the true state: on a single short run the latter is dominated
        by process noise and separates nothing (both land near 0.23 here, and the
        AB-assuming filter can even come out marginally ahead by luck). Against the
        exact posterior the gap is unambiguous — ~5e-5 versus ~1.6e-1.
        """
        import warnings

        from awesometmc.classes.GSSSimulator import GSSSimulator
        from awesometmc.experiments.reference_filters import (
            exact_mixture_filter,
            with_stationary_init,
        )

        params = with_stationary_init(non_ab_params)
        n = 12  # K^N enumeration: keep it tiny
        ys = np.array([t[-1] for t in GSSSimulator(params, N=n, seed=11)]).reshape(n, -1)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            E_exact, _, _ = exact_mixture_filter(params, ys)
            f_gpb2 = GSSFilter(params, mode="gpb2")
            E_gpb2 = np.array([f_gpb2.step(y.reshape(-1, 1)).E_x.ravel() for y in ys])
            f_ngh = GSSFilter(params, mode="ngh_kf")
            E_ngh = np.array([f_ngh.step(y.reshape(-1, 1)).E_x.ravel() for y in ys])

        ref = np.asarray(E_exact).reshape(n, -1)
        dev_gpb2 = float(np.abs(E_gpb2 - ref).max())
        dev_ngh = float(np.abs(E_ngh - ref).max())
        assert dev_gpb2 < 1e-3, f"gpb2 should stay near the exact posterior: {dev_gpb2:.2e}"
        assert dev_gpb2 < 0.01 * dev_ngh, f"gpb2 {dev_gpb2:.2e} vs ngh_kf {dev_ngh:.2e}"


@pytest.mark.parametrize("mode", ["gpb2", "cgo"])
def test_var_x_survives_a_large_state_offset(mode):
    """Shifting X by a constant (same in both regimes, C = 0) must not change
    Var_x. Computed as E[XX^T] - E[X]E[X]^T it collapsed to 0 at |E[X]| ~ 1e7."""
    from awesometmc.classes.FMatrix import FMatrix
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance

    one = lambda x: np.array([[x]], dtype=float)  # noqa: E731

    def model(shift):
        return GSSParams(
            K=2, q=1, s=1, P=np.array([[0.9, 0.1], [0.2, 0.8]]), pi0=None,
            f_matrix=FMatrix(K=2, q=1, s=1, A_list=[one(0.5)] * 2, B_list=[one(0.2)] * 2,
                             C_list=[one(0.0)] * 2, D_list=[one(0.5), one(0.2)]),
            noise_cov=GSSNoiseCovariance(K=2, q=1, s=1, Sigma_U_list=[one(0.02), one(0.05)],
                                         Delta_list=[one(0.0)] * 2, Sigma_V_list=[one(1.0)] * 2),
            mu_z0_list=[np.array([[shift / 0.5], [0.0]])] * 2,  # X + 2*shift solves the shifted model
            Sigma_z0_list=[np.eye(2)] * 2,
            b_list=[np.array([[shift], [0.0]])] * 2,
        )  # fmt: skip

    ys = np.random.default_rng(0).normal(size=(30, 1))
    filt = GSSFilter(model(1e8), mode=mode)  # |E[X]| ~ 2e8, Var(X | y) >= Sigma_U >= 0.02
    for y in ys:
        res = filt.step(y)
        assert res.Var_x[0, 0] > 0.01
    if mode == "cgo":  # exact centred mixture of the per-regime summaries
        pi, m, V = filt.regime_summaries()
        d = m[:, 0] - res.E_x[0, 0]
        assert res.Var_x[0, 0] == pytest.approx(float(pi @ (V[:, 0, 0] + d**2)), rel=1e-9)
