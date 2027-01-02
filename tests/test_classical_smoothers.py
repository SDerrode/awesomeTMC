"""Exactness domains of the classical collapsed smoothers (experiment S13).

Short records (N = 6) against the exact K^N path smoother:

* the GPB2 pair-RTS of the generic collapsed smoother is the S7 pair-RTS;
* Kim's smoother and the IMM-RTS are exact on {C==0, A==0}; on {C==0} with
  state memory their regimes stay exact but their state is biased; on AB
  their regimes are biased, while the GPB2 pair-RTS is exact;
* the K^2 embedding of a slaved AB model transports the exact filter and
  the smoothed regimes, the K^2-mode IMM-RTS realizes the smoother of the
  embedded model, and that smoother is not the CGOMSM2 one;
* the one-step collapsed smoother is exact on the domain of its forward
  filter: the cross-annihilation family with the GPB2 bank, {C==0} with the
  IMM bank.
"""

import numpy as np
import pytest

from awesometmc.experiments.cns_exactness import (
    SEED0,
    _rel,
    ab_model,
    cgo_memory_model,
    cross_annihilation_model,
)
from awesometmc.experiments.reference_filters import exact_mixture_filter
from awesometmc.experiments.smoothing_exactness import (
    collapsed_rts_smoother,
    exact_path_smoother,
    exact_regime_smoother,
    fixed_lag_collapsed_smoother,
    gpb2_regime_smoother,
    imm_pair_bank,
    k2_embedding,
    memoryless_c0_model,
    onestep_collapsed_smoother,
    pair_rts_smoother,
    random_cross_annihilation_params,
    random_family_params,
    slaved_init,
)
from awesometmc.experiments.study import _simulate

N = 6
TOL = 1e-12


def _record(params, seed=0):
    _, _, ys = _simulate(params, N, seed=SEED0 + seed)
    return ys


def test_forbidden_transitions_stay_forbidden():
    """k2_embedding has zeros in P: with log(P + 1e-300) an outlier made forbidden
    paths win, and the smoothed regimes were wrong by 1.0."""
    p = slaved_init(random_family_params(np.random.default_rng(0), 2, 2, 1, "AB"))
    p2 = k2_embedding(p)
    assert (p2.P == 0).sum() == 8
    ys = _record(p)
    ys[3] = 100.0
    gam, gam2 = (exact_path_smoother(m, ys)[2] for m in (p, p2))
    np.testing.assert_allclose(gam2.reshape(-1, 2, 2).sum(axis=1), gam, atol=1e-9)
    np.testing.assert_allclose(exact_regime_smoother(p2, ys), gam2, atol=1e-9)


def test_collapsed_smoothers_with_a_forbidden_transition_and_an_outlier():
    """The linear backward recursion underflowed to 0 / 0 (NaN). The embedded model is
    in {C = 0, A = 0}, where these smoothers are exact. q = s = 2 (third S13c model)."""
    rng = np.random.default_rng(SEED0 + 13)
    for fam in ("C0A0", "C0mem", "AMC", "AB"):  # the draws that precede it in S13
        for K, q, s in ((2, 2, 1), (2, 2, 2), (3, 2, 1)):
            for _ in range(6):
                random_family_params(rng, K, q, s, fam)
    random_family_params(rng, 2, 2, 1, "AB")
    p = k2_embedding(slaved_init(random_family_params(rng, 2, 2, 2, "AB")))
    ys = _record(p, 1354)
    ys[3] = 100.0
    Ex, Vx, gam = exact_path_smoother(p, ys)
    for bank in ("gpb2", "imm"):
        E1, V1, g1 = collapsed_rts_smoother(p, ys, bank, "pair", with_cov=True)
        E2, V2, g2 = onestep_collapsed_smoother(p, ys, bank)
        for E, V in (
            (E1, V1),
            (E2, V2),
            *(fixed_lag_collapsed_smoother(p, ys, L, bank) for L in (1, 3)),
        ):
            assert _rel(E, Ex) < 1e-9 and _rel(V, Vx) < 1e-9
        for g in (g1, g2, gpb2_regime_smoother(p, ys)):
            np.testing.assert_allclose(g, gam, atol=1e-9)
    assert _rel(pair_rts_smoother(p, ys), Ex) < 1e-9


@pytest.mark.parametrize("make", [lambda: ab_model(0.4), cgo_memory_model])
def test_generic_gpb2_pair_rts_is_the_s7_pair_rts(make):
    p = make()
    ys = _record(p)
    Ex, _ = collapsed_rts_smoother(p, ys, "gpb2", "pair")
    assert _rel(Ex, pair_rts_smoother(p, ys)) < TOL


@pytest.mark.parametrize("bank", ["gpb2", "imm"])
def test_kim_weights_exact_on_the_intersection(bank):
    p = memoryless_c0_model()
    for sd in range(2):
        ys = _record(p, sd)
        Ex_s, Vx_s, gam_ex = exact_path_smoother(p, ys)
        Ex, Vx, gam = collapsed_rts_smoother(p, ys, bank, "kim", with_cov=True)
        assert _rel(Ex, Ex_s) < TOL
        assert _rel(Vx, Vx_s) < TOL
        assert _rel(gam, gam_ex) < TOL


@pytest.mark.parametrize("bank", ["gpb2", "imm"])
def test_kim_weights_on_c0_with_memory_regimes_exact_state_biased(bank):
    p = cgo_memory_model()
    ys = _record(p)
    Ex_s, _, gam_ex = exact_path_smoother(p, ys)
    Ex, gam = collapsed_rts_smoother(p, ys, bank, "kim")
    assert _rel(gam, gam_ex) < TOL
    assert _rel(Ex, Ex_s) > 1e-3


def test_on_ab_kim_is_biased_and_gpb2_pair_rts_exact():
    p = ab_model(0.4)
    ys = _record(p)
    Ex_s, Vx_s, gam_ex = exact_path_smoother(p, ys)
    Ex_k, gam_k = collapsed_rts_smoother(p, ys, "gpb2", "kim")
    assert _rel(gam_k, gam_ex) > 1e-3
    assert _rel(Ex_k, Ex_s) > 1e-3
    Ex_p, Vx_p, gam_p = collapsed_rts_smoother(p, ys, "gpb2", "pair", with_cov=True)
    assert _rel(Ex_p, Ex_s) < TOL
    assert _rel(Vx_p, Vx_s) < TOL
    assert _rel(gam_p, gam_ex) < TOL


def test_k2_embedding_transports_the_filter_not_the_smoother():
    p = slaved_init(ab_model(0.4))
    p2 = k2_embedding(p)
    ys = _record(p)
    Ex_f, _, _ = exact_mixture_filter(p, ys)
    zs2, _, al2, _ = imm_pair_bank(p2, ys)
    assert _rel(np.einsum("nk,nkq->nq", np.exp(al2), zs2[:, :, : p.q, 0]), Ex_f) < TOL
    Ex_s, _, gam = exact_path_smoother(p, ys)
    Ex_s2, _, gam2 = exact_path_smoother(p2, ys)
    assert _rel(gam2.reshape(-1, p.K, p.K).sum(axis=1), gam) < TOL
    assert _rel(collapsed_rts_smoother(p2, ys, "imm", "kim")[0], Ex_s2) < TOL
    assert _rel(Ex_s2, Ex_s) > 0.1


@pytest.mark.parametrize(
    "make, bank",
    [
        (lambda: ab_model(0.4), "gpb2"),
        (cgo_memory_model, "gpb2"),
        (lambda: cross_annihilation_model(annihilate=True), "gpb2"),
        (cgo_memory_model, "imm"),
    ],
)
def test_onestep_smoother_exact_on_the_domain_of_its_filter(make, bank):
    p = make()
    ys = _record(p)
    Ex_s, Vx_s, gam_ex = exact_path_smoother(p, ys)
    Ex, Vx, gam = onestep_collapsed_smoother(p, ys, bank)
    assert _rel(Ex, Ex_s) < TOL
    assert _rel(Vx, Vx_s) < TOL
    assert _rel(gam, gam_ex) < TOL


def test_onestep_smoother_exact_on_random_cross_annihilation_model():
    p = random_cross_annihilation_params(np.random.default_rng(3), 2, 3, 1)
    ys = _record(p)
    Ex_s, _, _ = exact_path_smoother(p, ys)
    assert _rel(onestep_collapsed_smoother(p, ys, "gpb2")[0], Ex_s) < TOL
    assert _rel(onestep_collapsed_smoother(p, ys, "imm")[0], Ex_s) > 1e-4


def test_onestep_smoother_biased_off_the_gpb2_domain():
    p = cross_annihilation_model(annihilate=False)
    ys = _record(p)
    Ex_s, _, _ = exact_path_smoother(p, ys)
    assert _rel(onestep_collapsed_smoother(p, ys, "gpb2")[0], Ex_s) > 1e-3


def test_fixed_lag_one_is_the_onestep_smoother():
    p = cross_annihilation_model(annihilate=True)
    ys = _record(p)
    Ex1, Vx1 = fixed_lag_collapsed_smoother(p, ys, 1)
    Ex, Vx, _ = onestep_collapsed_smoother(p, ys)
    assert _rel(Ex1, Ex) < TOL
    assert _rel(Vx1, Vx) < TOL


@pytest.mark.parametrize(
    "make", [lambda: ab_model(0.4), cgo_memory_model, lambda: cross_annihilation_model(True)]
)
def test_fixed_lag_smoother_exact_on_the_gpb2_domain(make):
    p = make()
    ys = _record(p)
    Ex_s, Vx_s, _ = exact_path_smoother(p, ys)
    Ex, Vx = fixed_lag_collapsed_smoother(p, ys, 3)
    assert _rel(Ex, Ex_s) < TOL
    assert _rel(Vx, Vx_s) < TOL


@pytest.mark.parametrize("bank, weights", [("gpb2", "kim"), ("imm", "kim"), ("gpb2", "pair")])
def test_covariance_pass_leaves_mean_and_regimes_unchanged(bank, weights):
    p = cgo_memory_model()
    ys = _record(p)
    Ex, Vx, gam = collapsed_rts_smoother(p, ys, bank, weights, with_cov=True)
    Ex0, gam0 = collapsed_rts_smoother(p, ys, bank, weights)
    assert np.array_equal(Ex, Ex0)
    assert np.array_equal(gam, gam0)
    assert np.all(np.linalg.eigvalsh(Vx) > 0)


@pytest.mark.parametrize("family", ["C0A0", "AMC", "AB"])
def test_covariance_pass_exact_on_random_models_of_the_domains(family):
    p = random_family_params(np.random.default_rng(11), 2, 2, 1, family)
    ys = _record(p)
    _, Vx_s, _ = exact_path_smoother(p, ys)
    _, Vx_p, _ = collapsed_rts_smoother(p, ys, "gpb2", "pair", with_cov=True)
    assert _rel(Vx_p, Vx_s) < TOL
    _, Vx_k, _ = collapsed_rts_smoother(p, ys, "gpb2", "kim", with_cov=True)
    if family == "C0A0":
        assert _rel(Vx_k, Vx_s) < TOL
    else:
        assert _rel(Vx_k, Vx_s) > 1e-4


def test_covariance_pass_biased_on_c0_with_memory():
    p = cgo_memory_model()
    ys = _record(p)
    _, Vx_s, _ = exact_path_smoother(p, ys)
    for bank, weights in (("gpb2", "kim"), ("imm", "kim"), ("gpb2", "pair")):
        _, Vx, _ = collapsed_rts_smoother(p, ys, bank, weights, with_cov=True)
        assert _rel(Vx, Vx_s) > 1e-4
