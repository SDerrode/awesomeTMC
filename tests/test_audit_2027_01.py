"""Regressions found by the 2027-01 audit: units, explosive regimes, inputs in the
smoothers, maximum likelihood under AB, classification of a model, large levels,
forbidden transitions, off-family smoothers, EM start and reported likelihood."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from awesometmc.classes.FMatrix import FMatrix
from awesometmc.classes.GSSParams import GSSParams
from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance
from awesometmc.experiments.reference_filters import exact_mixture_filter, with_stationary_init
from awesometmc.experiments.reference_smoothers import exact_mixture_smoother
from awesometmc.filter import (
    GSSFilter,
    chain_log_likelihood,
    constant_gain_smoother,
    family_lrt,
    lag1_constant_gain_smoother,
    regime_smoother,
    reweight_smoother,
)
from awesometmc.learning.semi_supervised import _e_step, _em_run
from awesometmc.learning.supervised import _fit_regime
from awesometmc.learning.unsupervised import fit_em_c0
from awesometmc.utils.ab_constraint import validate_ngh_msm
from awesometmc.utils.exactness import (
    ab_residual_max,
    exactness_domains,
    gpb2_domain_residual,
    imm_domain_residual,
)
from awesometmc.utils.input_signal import make_input

P = np.array([[0.9, 0.1], [0.2, 0.8]])


def _model(
    C=(0.4, 0.3), D=(0.5, -0.3), Dt=(0.5, 0.3), A=None, B=None, scale=(1.0, 1.0), G=None, servo=False
):  # fmt: skip
    """K=2, q=s=1, Σ_U=Σ_V=1, AB unless A / B are given, with X and Y in units 1/scale."""
    cx, cy = scale
    A = [Dt[k] * C[k] for k in range(2)] if A is None else A
    B = [Dt[k] * D[k] for k in range(2)] if B is None else B
    m = lambda v: np.array([[float(v)]])  # noqa: E731
    U = np.diag([cx, cy])
    S0 = [np.array([[1.0, d], [d, 1.0]]) for d in Dt] if servo else [np.eye(2)] * 2
    b = [np.array([[0.2], [0.1]]), np.array([[-0.1], [0.3]])]
    # slaved initial law X = M Y + c + e, c = b_X - M b_Y
    mu = [np.array([[b[k][0, 0] - Dt[k] * b[k][1, 0]], [0.0]]) for k in range(2)]
    return GSSParams(
        K=2, q=1, s=1, P=P, pi0=None,
        f_matrix=FMatrix(
            K=2, q=1, s=1, A_list=[m(a) for a in A], B_list=[m(v * cx / cy) for v in B],
            C_list=[m(v * cy / cx) for v in C], D_list=[m(v) for v in D],
        ),
        noise_cov=GSSNoiseCovariance(
            K=2, q=1, s=1, Sigma_U_list=[m(cx**2)] * 2, Delta_list=[m(v * cx * cy) for v in Dt],
            Sigma_V_list=[m(cy**2)] * 2,
        ),
        mu_z0_list=[U @ v for v in mu] if servo else [np.zeros((2, 1))] * 2,
        Sigma_z0_list=[U @ S @ U for S in S0],
        b_list=[U @ v for v in b],
        G_list=G,
    )  # fmt: skip


def _shifted(p, level):
    """The same model for Z + level."""
    K, F = p.K, [p.f_matrix.F(k) for k in range(p.K)]
    one = np.full((2, 1), level)
    return GSSParams(
        K=K, q=1, s=1, P=p.P, pi0=None, f_matrix=p.f_matrix, noise_cov=p.noise_cov,
        mu_z0_list=[p.mu_z0(k) + one for k in range(K)],
        Sigma_z0_list=[p.Sigma_z0(k) for k in range(K)],
        b_list=[p.b(k) + one - F[k] @ one for k in range(K)],
    )  # fmt: skip


def _worst(params, ys, scale_x=1.0):
    """Largest errors of ngh_kf on E[X] (in units of the noise) and on p(r | y)."""
    f = GSSFilter(params, mode="ngh_kf")
    res = [f.step(y) for y in ys]
    E, _, pi = exact_mixture_filter(params, ys)[:3]
    e = np.abs(np.vstack([r.E_x.ravel() for r in res]) - np.reshape(E, (len(ys), -1))).max()
    return e / scale_x, np.abs(np.vstack([r.pi for r in res]) - pi).max()


# --- constant-gain filter ---------------------------------------------------
@pytest.mark.parametrize("scale", [(1e-5, 1e-5), (1e-7, 1e-7), (1.0, 1e-6), (1e6, 1.0)])
def test_ngh_kf_does_not_depend_on_the_units(scale):
    p = with_stationary_init(_model(scale=scale))
    ys = np.random.default_rng(0).normal(0, 1.3, (8, 1)) * scale[1]
    e, pi = _worst(p, ys, scale[0])
    assert e < 1e-9 and pi < 1e-9


@pytest.mark.parametrize("servo", [True, False])  # False: any initial law, not X = M Y + c + e
@pytest.mark.parametrize("d", [1.2, 1.5])
def test_ngh_kf_explosive_regime_on_a_plain_gssparams(d, servo):
    p = _model(D=(0.5, d), servo=servo)
    assert type(p) is GSSParams
    logging.disable(logging.WARNING)
    try:
        e, pi = _worst(p, np.random.default_rng(1).normal(0, 2, (8, 1)))
    finally:
        logging.disable(logging.NOTSET)
    assert e < 1e-10 and pi < 1e-10


@pytest.mark.parametrize("level", [1e4, 1e6, 1e8])
def test_ngh_kf_on_data_with_a_large_level(level):
    """Z' = Z + level is the same model: same stationary law, up to the round-off of level."""
    p = _model()
    q = _shifted(p, level)
    f, g = GSSFilter(p, mode="ngh_kf"), GSSFilter(q, mode="ngh_kf")
    assert f._stationary_ok and g._stationary_ok
    tol = 1e-11 + 1e-14 * level
    np.testing.assert_allclose(g._Sigma, f._Sigma, atol=tol)
    np.testing.assert_allclose(np.array(g._mu_z) - level, f._mu_z, atol=tol)
    for y in np.random.default_rng(0).normal(0, 1.3, 8):
        y_level = y + level
        np.testing.assert_allclose(g.step([y_level]).pi, f.step([y_level - level]).pi, atol=tol)


@pytest.mark.parametrize("rho", [0.5, 0.99, 0.999])
def test_stationary_moments_of_regimes_far_apart(rho):
    """Against the recursion on the raw moments E[Z], E[Z Z^T]. Slow models were left
    at the stated initial law, and no test covered the spread of the regime means."""
    p = _model(C=(0.1, 0.1), D=(0.2, 0.2), A=(rho, rho), B=(0.0, 0.0))
    p._b = [np.array([[2.0], [3.0]]), np.array([[-2.0], [-3.0]])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # not AB: only the moments matter here
        f = GSSFilter(p, mode="ngh_kf")
    assert f._stationary_ok
    R, F = f._p_rev, [p.f_matrix.F(k) for k in range(2)]
    m, S = np.zeros((2, 2)), np.zeros((2, 2, 2))
    for _ in range(40000):
        mb, Sb = R.T @ m, np.einsum("jk,jab->kab", R, S)
        m_new = np.array([F[k] @ mb[k] + p.b(k)[:, 0] for k in range(2)])
        S = np.array([
            F[k] @ Sb[k] @ F[k].T + p.noise_cov.Sigma_W(k) + np.outer(m_new[k], p.b(k)[:, 0])
            + np.outer(p.b(k)[:, 0], m_new[k] - p.b(k)[:, 0])
            for k in range(2)
        ])  # fmt: skip
        m = m_new
    cov = S - m[:, :, None] * m[:, None, :]
    np.testing.assert_allclose(np.array(f._mu_z)[..., 0], m, rtol=1e-8)
    np.testing.assert_allclose(f._Sigma, cov, rtol=1e-6)


def test_ngh_kf_first_step_with_mixed_units_in_y():
    """s = 2, second component of Y in a unit 1e5 times larger: log L was -inf."""

    def run(u):
        U = np.diag([1.0, u])
        C, D = [np.array([[0.4], [0.3]]), np.array([[-0.3], [0.5]])], np.diag([0.5, 0.2])
        M, SV = np.array([[0.5, 0.2]]), [np.eye(2), np.diag([2.0, 0.5])]
        p = GSSParams(
            K=2, q=1, s=2, P=P, pi0=None,
            f_matrix=FMatrix(
                K=2, q=1, s=2, A_list=[M @ c for c in C], B_list=[M @ D @ np.diag([1, 1 / u])] * 2,
                C_list=[U @ c for c in C], D_list=[D] * 2,
            ),
            noise_cov=GSSNoiseCovariance(
                K=2, q=1, s=2, Sigma_U_list=[np.eye(1) * 2] * 2,
                Delta_list=[M @ S @ U for S in SV], Sigma_V_list=[U @ S @ U for S in SV],
            ),
            mu_z0_list=[np.zeros((3, 1))] * 2, Sigma_z0_list=[np.diag([1.0, 1.0, u**2])] * 2,
        )  # fmt: skip
        f = GSSFilter(p, mode="ngh_kf")
        out = [f.step(U @ y) for y in np.random.default_rng(0).normal(size=(4, 2, 1))]
        return [r.pi for r in out], sum(r.log_lik for r in out) + 4 * np.log(u)

    (pi, ll), (pi_u, ll_u) = run(1.0), run(1e-5)
    np.testing.assert_allclose(pi_u, pi, atol=1e-10)
    assert ll_u == pytest.approx(ll, abs=1e-8)


def test_diffuse_initial_law_is_not_a_stationary_law():
    """A random walk with Sigma_z0 = 1e13 I was declared stationary."""
    p = _model(D=(1.0, 1.0), C=(0.0, 0.0))
    p._b = [np.zeros((2, 1))] * 2
    p._Sigma_z0 = [1e13 * np.eye(2)] * 2
    assert not GSSFilter(p, mode="ngh_kf")._stationary_ok


def test_c_block_is_measured_in_noise_units():
    """X in a unit 1e6 times smaller: C != 0 was declared "C = 0, exact filter"."""
    p = _model(A=(0.7, 0.2), B=(0.1, 0.2), scale=(1e6, 1.0))
    assert exactness_domains(p)["imm"] is False
    assert imm_domain_residual(p) == pytest.approx(0.4, rel=1e-6)
    with pytest.warns(RuntimeWarning, match="assumes C = 0"):
        GSSFilter(p, mode="cgo")
    with pytest.warns(RuntimeWarning, match="exact only when C = 0"):
        reweight_smoother(p, np.zeros((3, 1)))


def test_pair_model_warnings():
    """One warning per call when C != 0, none when the pair with C != 0 is impossible."""
    from awesometmc.classes.PairGSSParams import PairGSSParams

    def pair(P, c):
        F = np.tile(np.diag([0.6, 0.4]), (2, 2, 1, 1))
        F[1, 0, 1, 0] = c
        return PairGSSParams(
            K=2, q=1, s=1, P=np.array(P), pi0=np.array([0.5, 0.5]), F=F,
            Sigma_W=np.tile(np.eye(2), (2, 2, 1, 1)), mu_z0_list=[np.zeros((2, 1))] * 2,
            Sigma_z0_list=[np.eye(2)] * 2,
        )  # fmt: skip

    for P, c, n in (([[0.9, 0.1], [0.1, 0.9]], 0.5, 1), ([[0.9, 0.1], [0.0, 1.0]], 0.5, 0)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            reweight_smoother(pair(P, c), np.zeros((4, 1)))
        assert len([x for x in w if x.category is RuntimeWarning]) == n


# --- smoothers --------------------------------------------------------------
@pytest.mark.parametrize(
    "smoother",
    [regime_smoother, reweight_smoother, constant_gain_smoother, lag1_constant_gain_smoother],
)
def test_smoothers_reject_exogenous_inputs(smoother):
    p = _model(G=[np.ones((2, 1))] * 2)
    with pytest.raises(ValueError, match="exogenous"):
        smoother(p, np.zeros((5, 1)))


def _left_right(level):
    """C = 0, regime 1 (Y centred on ``level``) cannot be reached."""
    m = lambda v: np.array([[float(v)]])  # noqa: E731
    return GSSParams(
        K=2, q=1, s=1, P=np.array([[1.0, 0.0], [0.5, 0.5]]), pi0=np.array([1.0, 0.0]),
        f_matrix=FMatrix(2, 1, 1, [m(0.5)] * 2, [m(0)] * 2, [m(0)] * 2, [m(0)] * 2),
        noise_cov=GSSNoiseCovariance(2, 1, 1, [m(1)] * 2, [m(0.3)] * 2, [m(1)] * 2),
        mu_z0_list=[np.zeros((2, 1))] * 2, Sigma_z0_list=[np.eye(2)] * 2,
        b_list=[np.zeros((2, 1)), np.array([[0.0], [level]])],
    )  # fmt: skip


@pytest.mark.parametrize("level", [40.0, 60.0])
def test_forbidden_transition_with_an_outlier(level):
    p, ys = _left_right(level), np.array([[0.1], [-0.2], [level], [0.3]])
    # regime 0 throughout: Y is white noise N(0, 1)
    ll = float(-0.5 * (ys**2 + np.log(2 * np.pi)).sum())
    assert chain_log_likelihood(p, ys, "c0") == pytest.approx(ll, rel=1e-12)
    assert family_lrt(p, p, ys, "c0", "c0") == 0.0
    E, V, pi, _ = exact_mixture_smoother(p, ys)
    np.testing.assert_allclose(pi, [[1.0, 0.0]] * 4, atol=1e-12)
    Es, Vs, gamma, _ = reweight_smoother(p, ys)
    np.testing.assert_allclose(Es, E, atol=1e-10)
    np.testing.assert_allclose(Vs, V, atol=1e-10)
    np.testing.assert_allclose(exact_mixture_filter(p, ys)[2], [[1.0, 0.0]] * 4, atol=1e-12)


def test_smoothers_warn_off_their_family():
    ys = np.random.default_rng(0).normal(0, 1.3, (6, 1))
    ab = _model()
    c0 = _model(C=(0.0, 0.0), A=(0.8, 0.6), B=(0.1, 0.2))
    slaved = _model(B=(0.7, 0.2))  # A = M C, B free
    cases = [
        (constant_gain_smoother, {}, [ab], [c0, slaved]),
        (reweight_smoother, {}, [c0], [ab, slaved]),
        (lag1_constant_gain_smoother, {}, [ab, slaved], [c0]),
        (regime_smoother, {"kernel": "c0"}, [c0], [ab]),
        (chain_log_likelihood, {"kernel": "ab"}, [ab], [slaved]),
        (chain_log_likelihood, {"kernel": "lag1"}, [ab, slaved], [c0]),
    ]
    for fun, kw, inside, outside in cases:
        for p in inside:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                fun(p, ys, **kw)
        for p in outside:
            with pytest.warns(RuntimeWarning, match="exact only when") as rec:
                fun(p, ys, **kw)
            assert rec[0].filename == __file__


# --- learning under AB ------------------------------------------------------
def _ab_data(mean, n=500, seed=0):
    rng = np.random.default_rng(seed)
    C, D, M = 0.3, 0.5, 0.6
    Z = np.zeros((n + 1, 2))
    Z[0] = mean
    for t in range(n):
        y = (1 - C - D) * mean + C * Z[t, 0] + D * Z[t, 1] + rng.normal()
        Z[t + 1] = mean + M * (y - mean) + 0.8 * rng.normal(), y
    return Z


def _log_lik(fit, Z):
    A, B, C, D, SU, Dt, SV, b = fit
    res = Z[1:] - Z[:-1] @ np.block([[A, B], [C, D]]).T - b.ravel()
    return multivariate_normal([0, 0], np.block([[SU, Dt], [Dt.T, SV]])).logpdf(res).sum(), res


@pytest.mark.parametrize("delta_zero", [False, True])
@pytest.mark.parametrize("mean", [0.0, 120.0])
def test_supervised_ab_fit_is_the_constrained_maximum(mean, delta_zero):
    Z = _ab_data(mean)
    fit = _fit_regime(Z[:-1], Z[1:], 1, 1, "ab", delta_zero)
    best, res = _log_lik(fit, Z)
    assert np.abs(res.mean(axis=0)).max() < 1e-8  # the intercept matches the A, B returned
    _, _, C, D, SU, Dt, SV, b = (float(np.ravel(v)[0]) for v in fit)
    th = np.array([C, D, Dt / SV, SU - Dt**2 / SV, SV, *fit[7].ravel()])

    def ll(t):  # (C, D, M, Σ_e, Σ_V, b): every AB model near the fit
        c, d, m, se, sv = t[:5]
        blocks = [m * c, m * d, c, d, se + m * m * sv, m * sv, sv]
        return _log_lik([np.array([[v]]) for v in blocks] + [t[5:].reshape(2, 1)], Z)[0]

    assert abs(ll(th) - best) < 1e-6
    for i in range(len(th)):
        if delta_zero and i == 2:
            continue
        for h in (1e-3, -1e-3):
            t = th.copy()
            t[i] += h
            assert ll(t) < best


@pytest.mark.parametrize("each_iter", [False, True])
def test_semi_supervised_ab_fit_on_data_with_a_mean(each_iter):
    Z = _ab_data(120.0)
    params, info = _em_run(
        Z, K=1, q=1, s=1, init_seed=0, constraint="ab", delta_zero=False, max_iter=5, tol=1e-8,
        verbose=False, constraint_each_iter=each_iter,
    )  # fmt: skip
    ref = _fit_regime(Z[:-1], Z[1:], 1, 1, "ab", False)
    keys = ("A", "B", "C", "D", "Sigma_U", "Delta", "Sigma_V", "b")
    for key, val in zip(keys, ref):
        np.testing.assert_allclose(params[f"{key}_list"][0], val, rtol=1e-7)


def test_constrained_em_is_monotone():
    p = _model(D=(0.5, -0.6))
    from awesometmc.classes.GSSSimulator import GSSSimulator

    Z = np.vstack([np.r_[x.ravel(), y.ravel()] for _, _, x, y in GSSSimulator(p, N=400, seed=4)])
    _, info = _em_run(
        Z + 50.0, K=2, q=1, s=1, init_seed=0, constraint="ab", delta_zero=False, max_iter=60,
        tol=1e-10, verbose=False, constraint_each_iter=True,
    )  # fmt: skip
    assert len(info["log_lik_history"]) > 5
    assert np.diff(info["log_lik_history"]).min() >= -1e-7


@pytest.mark.parametrize("each_iter", [False, True])
@pytest.mark.parametrize("constraint,delta_zero", [(None, False), ("ab", False), (None, True)])
def test_reported_likelihood_is_that_of_the_returned_model(constraint, delta_zero, each_iter):
    from awesometmc.classes.GSSSimulator import GSSSimulator

    p = _model(A=(0.7, 0.2), B=(0.1, 0.2))  # not AB: the constraint costs likelihood
    Z = np.vstack([np.r_[x.ravel(), y.ravel()] for _, _, x, y in GSSSimulator(p, N=300, seed=1)])
    fit, info = _em_run(
        Z, K=2, q=1, s=1, init_seed=0, constraint=constraint, delta_zero=delta_zero, max_iter=5,
        tol=1e-8, verbose=False, constraint_each_iter=each_iter,
    )  # fmt: skip
    blocks = [
        [np.block([[fit[a][k], fit[b][k]], [fit[c][k] if c != "Dt" else fit[b][k].T, fit[d][k]]])
         for k in range(2)]
        for a, b, c, d in (
            ("A_list", "B_list", "C_list", "D_list"),
            ("Sigma_U_list", "Delta_list", "Dt", "Sigma_V_list"),
        )
    ]  # fmt: skip
    ll = _e_step(
        Z, fit["P"], fit["pi0"], fit["mu_z0_list"], fit["Sigma_z0_list"], blocks[0],
        fit["b_list"], blocks[1],
    )[2]  # fmt: skip
    assert info["log_lik"] == pytest.approx(ll, rel=1e-12)


@pytest.mark.parametrize("constraint", [None, "ab"])
@pytest.mark.parametrize(
    "level, unit", [(1e6, 1.0), (1e8, 1.0), (0.0, 1e-5), (0.0, 1e5), (1e6, 1e-4)]
)
def test_fit_does_not_depend_on_level_and_units(constraint, level, unit):
    """Z -> unit * Z + level (unit on X only): lstsq dropped a direction at a large
    level, and the covariance floor mixed the units of X and Y."""
    Z = np.zeros((4001, 2))
    rng = np.random.default_rng(0)
    for n in range(4000):
        y = 0.3 * Z[n, 0] + 0.5 * Z[n, 1] + rng.normal()
        Z[n + 1] = 0.6 * y + 0.8 * rng.normal(), y
    U = np.diag([unit, 1.0])

    def fit(data):
        A, B, C, D, SU, Dt, SV, _ = _fit_regime(data[:-1], data[1:], 1, 1, constraint, False)
        return np.block([[A, B], [C, D]]), np.block([[SU, Dt], [Dt.T, SV]])

    F, SW = fit(Z)
    F_u, SW_u = fit(Z @ U + level * np.diag(U))
    Ui = np.linalg.inv(U)
    np.testing.assert_allclose(Ui @ F_u @ U, F, atol=1e-6)
    np.testing.assert_allclose(Ui @ SW_u @ Ui, SW, atol=1e-6)


def test_em_does_not_depend_on_the_level():
    """fit_em_c0 and fit_semi_supervised on y and on y + 1e7."""
    from awesometmc.classes.GSSSimulator import GSSSimulator

    sim = GSSSimulator(_model(C=(0.0, 0.0)), N=300, seed=0)
    Z = np.vstack([np.r_[x.ravel(), y.ravel()] for _, _, x, y in sim])
    a, b = (fit_em_c0(Z[:, 1:] + lev, 2, max_iter=30) for lev in (0.0, 1e7))
    assert b.log_liks[-1] == pytest.approx(a.log_liks[-1], abs=1e-3)
    np.testing.assert_allclose(b.params.Sigma_z0(0), a.params.Sigma_z0(0), rtol=1e-4)
    a, b = (
        _em_run(
            Z + lev, K=2, q=1, s=1, init_seed=0, constraint="ab", delta_zero=False, max_iter=10,
            tol=1e-9, verbose=False,
        )[1]["log_lik"]
        for lev in (0.0, 1e7)
    )  # fmt: skip
    assert b == pytest.approx(a, abs=1e-3)


def test_em_initial_law_of_a_one_point_regime():
    """An atypical first point takes a regime alone: its singular initial law made the
    reported log L explode, and the best run was chosen on it."""
    gaps = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        Z = rng.normal(size=(60, 4))
        for n in range(1, 60):
            Z[n] += 0.6 * Z[n - 1]
        Z[0] += 8 * Z.std(axis=0)
        for init in range(4):
            _, info = _em_run(
                Z, K=3, q=2, s=2, init_seed=init, constraint=None, delta_zero=False,
                max_iter=30, tol=1e-6, verbose=False,
            )  # fmt: skip
            gaps.append(info["log_lik"] - info["log_lik_history"][-1])
    assert max(gaps) < 20


def test_em_c0_start_on_a_fast_switching_chain():
    """The k-means label of (y_n, y_{n+1}) is the regime of that transition, not of the next:
    shifted by one, the start mixed the regimes and the EM stopped 600 nats too low."""
    rng = np.random.default_rng(1)
    r, y = rng.integers(0, 2, 1000), np.zeros((1000, 1))
    for n in range(1, 1000):
        y[n] = 0.2 * y[n - 1] + (2.0 if r[n] else -2.0) + np.sqrt(0.3) * rng.normal()
    fit = fit_em_c0(y, 2, seed=0)
    assert fit.log_liks[-1] - fit.log_liks[0] < 5.0  # the start is next to the maximum
    assert sorted(float(b.item()) for b in fit.bY) == pytest.approx([-2.0, 2.0], abs=0.15)


# --- input files ---
@pytest.mark.parametrize("header", ["", "u\n", "u_0\n"])
def test_one_column_input_file(tmp_path, header):
    f = tmp_path / "u.csv"
    f.write_text(header + "\n".join(str(v / 10) for v in range(6)))
    np.testing.assert_allclose(make_input(str(f), 6, 1).ravel(), np.arange(6) / 10)


# --- classification ---------------------------------------------------------
@pytest.mark.parametrize("eps", [1e-12, 1e-9, 1e-7])
def test_constant_gain_domain_is_inside_the_gpb2_domain(eps):
    ab = _model()
    A = [ab.f_matrix.A(k).item() * (1 + eps) for k in range(2)]
    d = exactness_domains(_model(A=A))
    assert d["constant_gain"] and d["gpb2"]


@pytest.mark.parametrize("scale", [(1.0, 1.0), (1e-6, 1.0), (1.0, 1e-6)])
@pytest.mark.parametrize(
    "kw",
    [
        dict(Dt=(0.0, 0.0), A=(1e-15, 0.0)),
        dict(Dt=(0.0, 0.0), B=(1e-15, 0.0)),
        dict(D=(0.0, 0.0), B=(0.0, 1e-15)),
    ],
)
def test_round_off_block_stays_in_the_family(kw, scale):
    p = _model(**kw, scale=scale)
    assert ab_residual_max(p)[0] < 1e-10
    assert gpb2_domain_residual(p) < 1e-10
    assert validate_ngh_msm(p) == []


@pytest.mark.parametrize("scale", [(1.0, 1.0), (1e-6, 1.0), (1.0, 1e-6)])
def test_small_but_real_violation_is_still_rejected(scale):
    for kw in (dict(A=(1e-6, 0.0)), dict(B=(1e-6, 0.0))):
        p = _model(Dt=(0.0, 0.0), **kw, scale=scale)
        assert ab_residual_max(p)[0] > 1e-3
        assert not exactness_domains(p)["constant_gain"]


def test_round_off_channel_is_on_the_gpb2_domain():
    p = _model(C=(1e-16, 0.0), A=(0.8, 0.6), B=(0.1, 0.2))
    assert gpb2_domain_residual(p) < 1e-10
    assert exactness_domains(p)["imm"] and exactness_domains(p)["gpb2"]


def test_check_model_recognises_a_general_cgomsm1():
    from awesometmc.cli import check_model

    rep = check_model(_model(C=(0.0, 0.0), A=(0.8, 0.6), B=(0.1, 0.2)))
    assert rep["family"] == "CGOMSM1 (C = 0)"
    assert rep["exact_filter_available"] and not rep["ab_constraint"]
    rep = check_model(_model(A=(0.8, 0.6), B=(0.1, 0.2)))  # on no domain
    assert rep["family"] == "not AB-constrained" and not rep["exact_filter_available"]
