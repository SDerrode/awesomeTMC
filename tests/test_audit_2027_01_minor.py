"""Minor findings of the 2027-01 audit: a missing input, observations out of range,
regimes ruled out by an outlier, learning on very few points, validation of the
parameters and of the input signals."""

from __future__ import annotations

import logging
import subprocess
import sys

import numpy as np
import pytest

from awesometmc.classes.FMatrix import FMatrix
from awesometmc.classes.GSSParams import GSSParams, ParamError
from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance
from awesometmc.classes.PairGSSParams import PairGSSParams
from awesometmc.experiments.reference_filters import (
    exact_mixture_filter,
    gpb2_filter,
    imm_filter,
    with_stationary_init,
)
from awesometmc.experiments.reference_smoothers import exact_mixture_smoother
from awesometmc.experiments.smoothing_exactness import (
    collapsed_rts_smoother,
    fixed_lag_collapsed_smoother,
)
from awesometmc.filter import GSSFilter, reweight_smoother
from awesometmc.learning.semi_supervised import _em_run, fit_semi_supervised
from awesometmc.learning.supervised import _read_csv, fit_supervised
from awesometmc.learning.unsupervised import fit_em_c0
from awesometmc.utils.ab_constraint import compute_AB
from awesometmc.utils.input_signal import make_input

P = np.array([[0.9, 0.1], [0.2, 0.8]])


def _params(P=P, C=(0.4, 0.3), D=(0.5, -0.3), Dt=(0.5, 0.3), A=None, bY=(0.1, 0.3), G=None, **kw):
    """K = 2, q = s = 1, unit noises, AB unless A is given."""
    m = lambda v: np.array([[float(v)]])  # noqa: E731
    A = [Dt[k] * C[k] for k in range(2)] if A is None else A
    args = dict(
        K=2, q=1, s=1, P=P, pi0=None,
        f_matrix=FMatrix(2, 1, 1, [m(a) for a in A], [m(Dt[k] * D[k]) for k in range(2)],
                         [m(c) for c in C], [m(d) for d in D]),
        noise_cov=GSSNoiseCovariance(2, 1, 1, [m(1)] * 2, [m(d) for d in Dt], [m(1)] * 2),
        mu_z0_list=[np.zeros((2, 1))] * 2, Sigma_z0_list=[np.eye(2)] * 2,
        b_list=[np.array([[0.2], [b]]) for b in bY], G_list=G,
    )  # fmt: skip
    return GSSParams(**{**args, **kw})


def _run(p, ys, mode, us=None):
    f = GSSFilter(p, mode=mode)
    return [f.step([y], u=None if us is None else us[n]) for n, y in enumerate(ys)]


# ------------------------------------------------------------------ filters
def test_missing_input_is_a_zero_input_in_ngh_kf():
    p = _params(G=[np.array([[1.0], [0.5]]), np.array([[-1.0], [2.0]])])
    ys, us = [0.1, 0.5, -0.3, 0.8, 0.2, 0.4], [[1.0], [-2.0], [3.0], [0.0], [1.0], [1.0]]
    gap = [u if n != 3 else None for n, u in enumerate(us)]
    for a, b in zip(_run(p, ys, "ngh_kf", us), _run(p, ys, "ngh_kf", gap)):
        np.testing.assert_allclose(a.pi, b.pi, atol=1e-13)


@pytest.mark.filterwarnings("ignore:overflow")
@pytest.mark.parametrize("mode", ["gpb2", "cgo"])
@pytest.mark.parametrize("at", [0, 2])
def test_observation_out_of_range_is_ignored(mode, at, caplog):
    p = _params(C=(0.0, 0.0), A=(0.7, 0.4))
    ys = np.random.default_rng(0).standard_normal(30)
    bad = ys.copy()
    bad[at] = 1e200
    with caplog.at_level(logging.WARNING):
        res = _run(p, bad, mode)
    assert "ignored" in caplog.text
    assert res[at].log_lik == -np.inf
    for r in res:
        assert np.isfinite(r.pi).all() and np.isfinite(r.E_x).all() and np.isfinite(r.Var_x).all()
    # the filter forgets the missing observation
    ref = _run(p, ys, mode)[-1]
    np.testing.assert_allclose(res[-1].E_x, ref.E_x, atol=1e-3)
    np.testing.assert_allclose(res[-1].pi, ref.pi, atol=1e-3)


@pytest.mark.filterwarnings("ignore:overflow")
def test_ignored_observation_is_marginalised_in_gpb2():
    """One ignored observation: the law of X is the predicted one."""
    p = _params(C=(0.0, 0.0), A=(0.7, 0.4))
    first, res = _run(p, [0.3, 1e200], "gpb2")
    f = GSSFilter(p, mode="cgo")
    f.step([0.3])
    pi, m, _ = f.regime_summaries()
    w = pi[:, None] * P
    x = np.array([[p.f_matrix.A(k)[0, 0] * m[j, 0] + p.f_matrix.B(k)[0, 0] * 0.3 + 0.2
                   for k in range(2)] for j in range(2)])  # fmt: skip
    np.testing.assert_allclose(res.pi, w.sum(0), atol=1e-14)
    np.testing.assert_allclose(res.E_x.item(), (w * x).sum(), atol=1e-13)


OUTLIER = np.array([0.0, -30.0, 55.0, 0.0, 20.0])


def _no_return(**kw):
    """P = I and b^Y = (0, 20): OUTLIER puts the right regime below exp(-745), then back."""
    return _params(P=np.eye(2), C=(0, 0), D=(0, 0), A=(0.7, 0.4), bY=(0.0, 20.0),
                   pi0=np.array([0.5, 0.5]), **kw)  # fmt: skip


@pytest.mark.parametrize("mode", ["gpb2", "cgo"])
def test_regime_ruled_out_by_an_outlier_can_come_back(mode):
    p = _no_return()
    E_x, Var_x, pi = exact_mixture_filter(p, OUTLIER)
    res = _run(p, OUTLIER, mode)
    np.testing.assert_allclose([r.pi for r in res], pi, atol=1e-12)
    np.testing.assert_allclose([r.E_x.ravel() for r in res], E_x, atol=1e-10)
    np.testing.assert_allclose([r.Var_x for r in res], Var_x, atol=1e-10)


def test_regime_ruled_out_can_come_back_in_ngh_kf():
    """A cycle 0 -> 1 -> 2 -> 0: after y_2 regime 2 is only reached from itself."""
    K, o, e = 3, [np.zeros((1, 1))] * 3, [np.eye(1)] * 3
    p = with_stationary_init(GSSParams(
        K=K, q=1, s=1, P=np.array([[0.9, 0.1, 0], [0, 0.9, 0.1], [0.1, 0, 0.9]]), pi0=None,
        f_matrix=FMatrix(K, 1, 1, o, o, o, o),
        noise_cov=GSSNoiseCovariance(K, 1, 1, e, o, e),
        mu_z0_list=[np.zeros((2, 1))] * K, Sigma_z0_list=[np.eye(2)] * K,
        b_list=[np.array([[float(k)], [b]]) for k, b in enumerate((0.0, -600.0, 20.0))],
    ))  # fmt: skip
    ys = np.array([0.0, -30.0, 55.0, 20.0])
    E_x, _, pi = exact_mixture_filter(p, ys)
    res = _run(p, ys, "ngh_kf")
    assert pi[1, 2] == 0.0 and pi[-1, 2] > 0.99
    np.testing.assert_allclose([r.pi for r in res], pi, atol=1e-12)
    np.testing.assert_allclose([r.E_x.ravel() for r in res], E_x, atol=1e-12)


@pytest.mark.parametrize("bank", [gpb2_filter, imm_filter])
def test_regime_ruled_out_can_come_back_in_the_references(bank):
    p = _no_return()
    E_x, Var_x, pi = exact_mixture_filter(p, OUTLIER)
    got = bank(p, OUTLIER)
    np.testing.assert_allclose(got[0], E_x, atol=1e-10)
    np.testing.assert_allclose(got[1], Var_x, atol=1e-10)
    np.testing.assert_allclose(got[2], pi, atol=1e-12)


def test_smoothers_when_a_regime_ruled_out_comes_back():
    p = _no_return()
    ref = exact_mixture_smoother(p, OUTLIER)
    got = reweight_smoother(p, OUTLIER)
    np.testing.assert_allclose(got[0], ref[0], atol=1e-10)
    np.testing.assert_allclose(got[1], ref[1], atol=1e-10)
    pair = reweight_smoother(PairGSSParams.from_arrival(p), OUTLIER)
    np.testing.assert_allclose(pair[0], ref[0], atol=1e-10)
    for weights in ("pair", "kim"):  # P = I: no approximation in the regimes
        gam = collapsed_rts_smoother(p, OUTLIER, "gpb2", weights)[1]
        np.testing.assert_allclose(gam, got[2], atol=1e-10)
    np.testing.assert_allclose(fixed_lag_collapsed_smoother(p, OUTLIER, 1)[0], ref[0], atol=1e-10)


# ------------------------------------------------------------------ learning
@pytest.mark.parametrize("n", [1, 2])
def test_em_c0_refuses_a_series_without_enough_points(n):
    with pytest.raises(ValueError, match="at least 3"):
        fit_em_c0(np.arange(float(n)), 2)


def test_em_c0_keeps_a_regime_with_too_few_points():
    """Short series and too many regimes: no regime with a null variance is returned."""
    for seed in range(20):
        ys = np.random.default_rng(seed).standard_normal(4 + seed)
        fit = fit_em_c0(ys, 3, max_iter=50, seed=seed)
        assert min(v.item() for v in fit.SV) > 1e-6 * ys.var()
        assert np.diff(fit.log_liks).min() > -1e-9


def _series(n1, N=60, seed=0):
    """Regimes with n1 arrivals in regime 1, and independent (X, Y)."""
    rs = np.zeros(N, dtype=int)
    rs[2 : 2 + 2 * n1 : 2] = 1
    z = np.random.default_rng(seed).standard_normal((N, 2))
    return rs, z[:, :1], z[:, 1:]


def test_supervised_refuses_an_exact_fit_and_warns_on_a_short_one(caplog):
    for n1 in (1, 3):  # 3 coefficients per equation
        with pytest.raises(ValueError, match="k=1: . transition"):
            fit_supervised(*_series(n1), 2, 1, 1)
    with caplog.at_level(logging.WARNING):
        fit_supervised(*_series(5), 2, 1, 1)
    assert "unreliable" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fit_supervised(*_series(6), 2, 1, 1)
    assert "unreliable" not in caplog.text


@pytest.mark.parametrize("bad", ["-1", "1.7", "nan", "inf"])
def test_csv_refuses_a_regime_that_is_not_an_index(tmp_path, bad):
    f = tmp_path / "d.csv"
    f.write_text(f"n,r,x_0,y_0\n0,0,0.1,0.2\n1,{bad},0.1,0.2\n2,1.0,0.1,0.2\n")
    with pytest.raises(ValueError, match="row 3"):
        _read_csv(f)


def test_semi_supervised_says_when_a_regime_was_not_fitted(caplog):
    z = np.random.default_rng(0).standard_normal((60, 2))
    with caplog.at_level(logging.WARNING):
        fit_semi_supervised(z[:4, :1], z[:4, 1:], 2, n_inits=2, seed=0)
    assert "too few points for a fit" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        fit_semi_supervised(z[:, :1], z[:, 1:], 2, n_inits=2, seed=0)
    assert "too few points for a fit" not in caplog.text


def test_constraint_each_iter_holds_from_the_start():
    """Every regime is AB, a collapsed one included, and log L never decreases."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        Z = np.cumsum(rng.standard_normal((25, 2)), axis=0) * 0.5 + rng.standard_normal((25, 2))
        fit, info = _em_run(Z, 4, 1, 1, seed, "ab", False, 40, 1e-6, False, True)
        for k in range(4):
            A, B = compute_AB(
                *(fit[n][k] for n in ("C_list", "D_list", "Delta_list", "Sigma_V_list"))
            )
            np.testing.assert_allclose(fit["A_list"][k], A, atol=1e-9)
            np.testing.assert_allclose(fit["B_list"][k], B, atol=1e-9)
        h = info["log_lik_history"]
        assert len(h) < 2 or np.diff(h).min() > -1e-6, seed


# ------------------------------------------------------------------ parameters
def test_non_finite_parameters_are_refused():
    nan = float("nan")
    with pytest.raises(ParamError, match="A_list"):
        _params(A=(nan, 0.1))
    with pytest.raises(ParamError, match="C_list"):
        _params(C=(float("inf"), 0.1), A=(0, 0))
    with pytest.raises(ParamError, match="pi0"):
        _params(pi0=np.array([nan, nan]))
    with pytest.raises(ParamError, match="mu_z0_list"):
        _params(mu_z0_list=[np.full((2, 1), nan)] * 2)
    with pytest.raises(ParamError, match="G_list"):
        _params(G=[np.full((2, 1), nan)] * 2)
    p = _params()
    with pytest.raises(ParamError, match="G contains"):
        PairGSSParams(
            2, 1, 1, P, [[p.f_matrix.F(k) for k in range(2)]] * 2,
            [[p.noise_cov.Sigma_W(k) for k in range(2)]] * 2, None,
            [np.zeros((2, 1))] * 2, [np.eye(2)] * 2, G=np.full((2, 2, 2, 1), nan),
        )  # fmt: skip


def test_shapes_are_checked_under_python_O():
    code = (
        "import numpy as np\n"
        "from awesometmc.classes.FMatrix import FMatrix\n"
        "from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance\n"
        "o = [np.eye(1)] * 3\n"
        "for c, a in ((FMatrix, (o,) * 4), (GSSNoiseCovariance, (o, [0 * o[0]] * 3, o))):\n"
        "    try:\n        c(2, 1, 1, *a)\n"
        "    except Exception as e:\n        print(type(e).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert out.stdout.split() == ["ParamError", "ParamError"], out.stderr


# ------------------------------------------------------------------ inputs
def test_make_input_refuses_a_transposed_array():
    u = np.arange(10.0).reshape(2, 5)
    with pytest.raises(ValueError, match="shape"):
        make_input(u, 5, 2)
    np.testing.assert_array_equal(make_input(u.T, 5, 2), u.T)
    np.testing.assert_array_equal(make_input(u.ravel(), 10, 1).ravel(), u.ravel())


def test_waveforms():
    np.testing.assert_array_equal(
        make_input("square(4)", 9, 1).ravel(), [1, 1, -1, -1, 1, 1, -1, -1, 1]
    )
    for name in ("sin", "square"):
        assert np.ptp(make_input(name, 8, 1)) > 1.5
