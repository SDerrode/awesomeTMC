#!/usr/bin/env python3
"""
tests/test_tac_rivers.py
========================
Checks of ``awesometmc/experiments/tac_rivers.py`` (Section V-D of the IEEE TAC paper, river discharge):

* the exact CGOMSM1 / CGOMSM2 filters with input against brute-force enumeration of the regime
  paths (means, log-likelihood increments) and against ``tac_simulations.cgo_filter_c``;
* the RBPF with one regime against the Kalman filter;
* the fits (family constraints, |A_k| <= amax for the constrained CGOMSM1);
* the diagnostics (residuals, transition density, simulation) under a known model;
* the parsing of the USGS RDB format (time zones) and the frame built from the cached data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from awesometmc.experiments import tac_rivers as R
from awesometmc.experiments import tac_simulations as T
from tests.test_tac_simulations import _brute_force, _random_c_model, _simulate_c


@pytest.mark.parametrize("family", ["cgomsm1", "cgomsm2"])
@pytest.mark.parametrize("K", [2, 3])
def test_cgo_filter_matches_enumeration_and_case_c(family, K):
    rng = np.random.default_rng(20 * K + (family == "cgomsm2"))
    m = _random_c_model(rng, K, family)
    y, u = _simulate_c(m, 6, rng)
    E, PI, inc = R.cgo_filter(m, y, u, family)
    Eb, _, LLb = _brute_force(m["reg"], m["P"], m["p1"], y, u)
    np.testing.assert_allclose(E, Eb, atol=1e-11)
    assert inc.sum() == pytest.approx(LLb, abs=1e-10)
    np.testing.assert_allclose(PI.sum(axis=1), 1.0, atol=1e-12)
    Ec, LLc = T.cgo_filter_c(m, y, u, family)
    np.testing.assert_allclose(E, Ec, atol=1e-13)
    assert inc.sum() == pytest.approx(LLc, abs=1e-11)


def test_rbpf_with_one_regime_is_the_kalman_filter():
    rng = np.random.default_rng(3)
    m = _random_c_model(rng, 1, "thgmsm")
    y, u = _simulate_c(m, 30, rng)
    E, PI, inc = R.rbpf(m, y, u, 1, np.random.default_rng(0))
    Eb, _, LLb = _brute_force(m["reg"], m["P"], m["p1"], y, u)
    np.testing.assert_allclose(E, Eb, atol=1e-11)
    assert inc.sum() == pytest.approx(LLb, abs=1e-9)
    np.testing.assert_allclose(PI, 1.0)


def _labelled_sequences(rng, n_seq=4, N=400):
    """Sequences of a random 2-regime THGMSM with input, in the format of ``tac_rivers.sequences``."""
    m = _random_c_model(rng, 2, "thgmsm")
    out = []
    for _ in range(n_seq):
        u = np.c_[rng.normal(size=N), np.ones(N)]
        r = np.empty(N, int)
        z = np.empty((N, 2))
        r[0] = rng.choice(2, p=m["p1"])
        z[0] = rng.multivariate_normal(np.zeros(2), m["reg"][r[0]]["S1"])
        for n in range(1, N):
            r[n] = rng.choice(2, p=m["P"][r[n - 1]])
            Q = m["reg"][r[n]]
            w = rng.multivariate_normal(np.zeros(2), [[Q["su"], Q["rho"]], [Q["rho"], Q["sv"]]])
            z[n] = [
                Q["a"] * z[n - 1, 0] + Q["b"] * z[n - 1, 1] + Q["lx"] @ u[n] + w[0],
                Q["c"] * z[n - 1, 0] + Q["d"] * z[n - 1, 1] + Q["ly"] @ u[n] + w[1],
            ]
        out.append(dict(x=z[:, 0], y=z[:, 1], u=u, r=r))
    return out


def test_fits_satisfy_the_family_constraints():
    seqs = _labelled_sequences(np.random.default_rng(5))
    m = R.fit(seqs, 2)
    for Q in m["cgomsm1"]["reg"]:
        assert Q["c"] == 0.0
    for Q in m["cgomsm2"]["reg"]:
        M = Q["rho"] / Q["sv"]
        assert Q["a"] == pytest.approx(M * Q["c"]) and Q["b"] == pytest.approx(M * Q["d"])
    for fam in ("cgomsm1", "cgomsm2"):  # same checks as case c
        T._check_family(m[fam], fam)
    mc = R.fit(seqs, 2, amax=0.1)
    assert all(abs(Q["a"]) <= 0.1 + 1e-12 for Q in mc["cgomsm1"]["reg"])
    np.testing.assert_allclose(m["thgmsm"]["P"], mc["thgmsm"]["P"])


def test_diagnostics_on_data_simulated_from_a_known_model():
    """Under the model the residuals are white with the stated variances; the THGMSM fits best."""
    rng = np.random.default_rng(8)
    G = _random_c_model(rng, 2, "thgmsm")
    u = np.c_[rng.normal(size=20_000), np.ones(20_000)]
    (s,) = R.simulate(G, [dict(x=u[:, 0], u=u)], rng)
    ey, ex, vy, vx = R.residuals(G["reg"], s)
    for e, v in ((ey, vy), (ex, vx)):
        assert np.mean(e**2 / v) == pytest.approx(1.0, abs=0.04)
    assert np.mean(ex * ey / np.sqrt(vx * vy)) == pytest.approx(0.0, abs=0.03)
    assert R.residual_correlation(G["reg"], [s]) == pytest.approx(0.0, abs=0.03)
    P = np.array([[np.mean(s["r"][1:][s["r"][:-1] == j] == k) for k in (0, 1)] for j in (0, 1)])
    np.testing.assert_allclose(P, G["P"], atol=0.03)
    m = R.fit([s], 2)
    ll = {f: R.transition_loglik(m[f]["reg"], [s]) for f in m}
    assert ll["thgmsm"] >= max(ll["cgomsm1"], ll["cgomsm2"])
    # log p(x', y' | .) is the bivariate Gaussian density
    from scipy.stats import multivariate_normal

    n, Q = 7, G["reg"][s["r"][7]]
    z = np.array([s["x"][n - 1], s["y"][n - 1]])
    mean = [
        Q["a"] * z[0] + Q["b"] * z[1] + Q["lx"] @ u[n],
        Q["c"] * z[0] + Q["d"] * z[1] + Q["ly"] @ u[n],
    ]
    want = multivariate_normal.logpdf(
        [s["x"][n], s["y"][n]], mean, [[Q["su"], Q["rho"]], [Q["rho"], Q["sv"]]]
    )
    one = {k: v[n - 1 : n + 1] for k, v in s.items()}
    assert R.transition_loglik(G["reg"], [one]) == pytest.approx(want, abs=1e-10)


@pytest.mark.skipif(not (R.CACHE / "01576000.csv.gz").exists(), reason="no cached USGS data")
def test_case_diagnostics_writes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "REACHES", {"Susquehanna": R.REACHES["Susquehanna"]})
    monkeypatch.setattr(R, "SPLITS", {"A": R.SPLITS["A"]})
    monkeypatch.setattr(R, "N_SIM", 1)
    monkeypatch.setattr(R, "N_PART", 50)
    (row,) = R.exp_d_diagnostics(tmp_path)["rows"]
    assert (tmp_path / "exp_d_diagnostics.json").exists()
    np.testing.assert_allclose(row["a_minus_Mc"], [0.923, 0.965], atol=1e-3)
    ll = row["loglik_transition"]
    np.testing.assert_allclose([ll["cgomsm1"], ll["cgomsm2"]], [5.02, 3.80], atol=0.01)
    assert row["residual_corr"] == pytest.approx(0.45, abs=0.01)


def test_parse_rdb_converts_to_utc():
    text = "\n".join(
        [
            "# comment",
            "agency_cd\tsite_no\tdatetime\ttz_cd\t1_00060\t1_00060_cd",
            "5s\t15s\t20d\t6s\t14n\t10s",
            "USGS\t0\t2020-01-01 00:00\tEST\t10\tA",
            "USGS\t0\t2020-07-01 00:00\tEDT\t20\tA",
            "USGS\t0\t2020-07-01 00:15\tEDT\tIce\tA",
        ]
    )
    s = R._parse_rdb(text)
    assert list(s.index.strftime("%Y-%m-%d %H:%M")) == [
        "2020-01-01 05:00",
        "2020-07-01 04:00",
        "2020-07-01 04:15",
    ]
    assert s.iloc[0] == 10 and s.iloc[1] == 20 and np.isnan(s.iloc[2])


@pytest.mark.skipif(not (R.CACHE / "01576000.csv.gz").exists(), reason="no cached USGS data")
def test_frame_of_the_cached_data():
    d, train, info = R.build_frame("Susquehanna", "A", Path(R.CACHE))
    assert info["tau_h"] == 11 and info["input_lag_h"] == 3
    assert train.sum() > 15000 and (~train).sum() > 11000
    assert set(np.unique(d["r"].dropna())) == {0.0, 1.0}
