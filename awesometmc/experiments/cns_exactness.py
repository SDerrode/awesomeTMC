"""Machine-precision checks of the IMM/GPB2 exactness domains (TSP paper).

Twelve experiments back the numbers quoted in the exactness-domains paper
(manuscrits/papiers/CNS-exactness):

E1  IMM realizes the CGOMSM1 exact filter: on a genuine CGOMSM1 (C=0, state
    memory A_r != 0, regimes identifiable), IMM and GPB2 match the exact
    mixture filter to ~1e-15 -- mean, covariance and regime posterior.
E2  Slaving-(A)-only models (A=MC, C!=0, B!=MD): GPB2 stays exact (~1e-15)
    while the order-1 IMM drifts, with an error growing with the coupling C.
E3  Outside {C==0} U {A==MC} (perturb A = MC + eta at C!=0): GPB2 itself is
    biased, with an error growing as eta^3 for small eta. Second part: near
    {C==0} with the state memory of E1 retained, the state-mean gap of the IMM
    and of GPB2 is only of second order in C, the posterior gap of third order.
E4  Time profiles on fast-mixing gauges: off-domain errors rise over the
    first few steps, then stay on a plateau (late/early ratios close to 1 over
    1000 runs) -- they do not accumulate over the horizon tested.
E5  Mixed-branch models (paper indices: regime 1 has C=0 with memory A_1,
    regime 2 has C_2 != 0 with A_2 = M_2 C_2; the code uses the 0-indexed
    names A0/C1 for the same blocks): each regime passes the per-regime
    disjunction, yet GPB2 is biased as soon as the memory is nonzero -- the
    exactness domain is the union of the two *uniform* families.
E6  The constant-gain (CGOMSM2) filter: exact on AB, off by about a third of
    the signal one step off AB (B = MD + 0.15) while GPB2 stays at machine
    precision. Off AB it is run as the paper defines it, with the read-out
    M_k y + c_k (GSSFilter(mode="ngh_kf") switches there to the stationary
    regression gains, which is another filter).
E7  Beyond the scalar two-regime case: a q=2 instance where A=MC genuinely
    constrains the rank, and a K=3 mixed-branch instance of the uniformity
    requirement.
E8  Sharpness of the non-degeneracy assumption (G2): regime-free observation
    row + i.i.d. regime -> the IMM is exact although C != 0. Second line:
    distinct transition rows alone restore the theorem. Third line (vector
    observation, s=2): the regime is carried by an observation component the
    state never enters, the state-informed part of the observation row
    (Sigma_V^-1 C, C^T Sigma_V^-1 C, C^T Sigma_V^-1 D, C^T Sigma_V^-1 b) being
    regime-free -- the IMM is exact although the observation row itself is
    regime-dependent; coupling that component into the state-informed one
    (D_12 regime-dependent) restores the bias.
E9  (G3) and the initialization quantifier: a model outside the union whose
    second-order blocks (A, C, SU, Delta, SV) do not switch. Under a
    regime-common initialization every per-history covariance is equal and
    the gain step of the necessity proof is empty -- GPB2 is nevertheless
    measurably biased (the likelihood step carries a constraint of its own);
    with regime-dependent initial covariances (Lemma 'Reachable covariances'
    of the paper) the covariances spread and the bias grows.
E10 The matrix case (q=2, s=1): cross-annihilation C_k (A_j - M_j C_j) = 0
    for all regime pairs, with every memory A_j - M_j C_j singular and
    nonzero and every C_k nonzero -- outside {C==0} U {A==MC}, yet GPB2 is
    exact (the memory lives in the common kernel of the observation rows);
    rotating the observation rows out of that kernel (same memories)
    restores a measurable bias. The GPB2 domain is the cross-annihilation
    family, which reduces to the union of the two uniform families at q=1.
E11 The (R,Y)-Markov class: (R,Y) is a Markov chain iff the observation rows
    annihilate both the memories and the input residuals, C_k N_j = 0 and
    C_k (B_j - M_j D_j) = 0 for all pairs -- a sub-family of the GPB2 domain
    on which the regime posterior obeys the K-state constant-kernel recursion
    of the CGOMSM2 filter. On a q=2 model of that class outside CGOMSM1 and AB the
    CGOMSM2 regime posterior is exact while its state read-out is not; moving
    the input residual out of the kernel of the channel breaks the regime
    recursion.
E12 A classical jump Markov linear system (separate measurement equation,
    independent noises u and v, Sigma_v > 0) outside both branches on which
    GPB2 is exact: q=2, s=1, H = [1 0], A*_r = kappa_r [[0,1],[0,0]]. The
    measured coordinate is renewed at every step from the unmeasured one,
    which is white. The embedded blocks have C_r = H A*_r != 0 (not CGOMSM1)
    and N_r = (I - M_r H) A*_r != 0 (not AB), yet with a diagonal Sigma_u the
    cross-annihilation H A*_k (I - M_j H) A*_j = 0 holds for every pair:
    GPB2 is exact, the IMM is not. A full Sigma_u moves M_j off e_1, breaks
    the cross-annihilation and biases GPB2. The model also lies in the
    (R,Y)-Markov class (B = D = 0), so the CGOMSM2 regime recursion is exact
    on it while its constant read-out is not (Corollary (R,Y) (ii) with a
    JMLS). On the classical form the GPB2 domain is therefore not empty for
    q > s.

Numbering follows the order of the paper's Section VI (E1-E7), Remark
'(G2) is sharp' (E8) and Remark '(G3) and the initialization quantifier' (E9); before 2026-09-03 the time profiles were E8 and
E4-E7 were shifted down by one.

Ground truth is the exact K^N mixture filter on short horizons; errors are
normalized sup-norm deviations of the state mean, state variance and regime
posterior (median [min,max] over seeds off the domains, max on them).  All
models are stable (rho(F_r) < 1 and mean-square stability, both checked).

Run:  python -m awesometmc.experiments.cns_exactness
"""

from __future__ import annotations

import warnings

import numpy as np

from awesometmc.classes.FMatrix import FMatrix
from awesometmc.classes.GSSParams import GSSParams
from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance
from awesometmc.experiments.reference_filters import (
    _gauss_logpdf,
    _kalman_exact_y_update_batch,
    _obs_matrix,
    exact_mixture_filter,
    gpb2_filter,
    imm_filter,
)
from awesometmc.experiments.study import _simulate, with_stationary_init
from awesometmc.filter.gss_filter import GSSFilter

N_STEPS = 10  # exact filter cost is K^N -- keep short
N_SEEDS = 100
SEED0 = 100


# ---------------------------------------------------------------------------
# model builders (K=2, q=s=1 throughout; scalar blocks wrapped as 1x1)
# ---------------------------------------------------------------------------
def _stable_model(params):
    """``params`` started from its stationary law, after checking that the model is stable:
    rho(F_r) < 1 in every regime, and mean-square stability of the switching system
    (spectral radius below 1 of the recursion on the second moments)."""
    rho = max(np.abs(np.linalg.eigvals(params.f_matrix.F(k))).max() for k in range(params.K))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # off AB: only the moments matter here
        mean_square_stable = GSSFilter(params, mode="ngh_kf")._stationary_ok
    if not (rho < 1.0 and mean_square_stable):
        raise ValueError(
            f"unstable model (rho={rho:.3f}, mean-square stable: {mean_square_stable})"
        )
    return with_stationary_init(params)


def _params(A, B, C, D, SU, Dt, SV, p_switch, P=None):
    """Assemble a K=2, q=s=1 GSSParams from per-regime scalar block lists.
    ``P`` overrides the symmetric transition matrix built from ``p_switch``."""
    K, q, s = 2, 1, 1
    if P is None:
        P = np.array([[1 - p_switch, p_switch], [p_switch, 1 - p_switch]])
    P = np.asarray(P, dtype=float)
    as_mat = lambda v: [np.array([[x]], dtype=float) for x in v]
    fm = FMatrix(K, q, s, as_mat(A), as_mat(B), as_mat(C), as_mat(D))
    nc = GSSNoiseCovariance(K, q, s, as_mat(SU), as_mat(Dt), as_mat(SV))
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def cgo_memory_model(C=0.0):
    """E1: genuine CGOMSM1 -- C=0, state memory A_r != 0 (so outside AB),
    regimes identifiable through the observation volatility (SV 0.20/0.60).

    The volatility contrast matters: with SV=0.30/0.40 the exact regime
    posterior barely leaves its prior (MAP hit-rate ~0.51, i.e. chance), and
    the posterior comparison would be close to vacuous.

    C != 0 leaves the family {C==0} with the state memory retained (end of E3).
    """
    return _params(
        A=[0.7, 0.4],
        B=[0.10, 0.10],
        C=[C, C],
        D=[0.50, 0.50],
        SU=[0.40, 0.35],
        Dt=[0.15, -0.20],
        SV=[0.20, 0.60],
        p_switch=0.10,
    )


def slaving_A_model(C, dB=0.15, p_switch=0.02):
    """E2: slaving (A) at both regimes (A=MC), coupling C swept, volet B
    broken (B = MD + dB) so the model is *only* in {A==MC}; regimes
    identifiable (SV 0.20/0.60, slaved gains M = +0.6/-0.5)."""
    SV, M = [0.20, 0.60], [0.6, -0.5]
    D = [0.50, 0.50]
    Dt = [M[k] * SV[k] for k in range(2)]
    A = [M[k] * C for k in range(2)]  # condition (A)
    B = [M[k] * D[k] + dB for k in range(2)]  # condition (B) broken
    return _params(A=A, B=B, C=[C, C], D=D, SU=[0.25, 0.30], Dt=Dt, SV=SV, p_switch=p_switch)


def off_union_model(C, eps, p_switch=0.02):
    """E3: outside the union -- start from slaving_A_model(C) and perturb the
    state dynamics, A = MC + eps, so that C != 0 *and* A != MC."""
    SV, M = [0.20, 0.60], [0.6, -0.5]
    D = [0.50, 0.50]
    Dt = [M[k] * SV[k] for k in range(2)]
    A = [M[k] * C + eps for k in range(2)]  # violates (A) by eps
    B = [M[k] * D[k] for k in range(2)]
    return _params(A=A, B=B, C=[C, C], D=D, SU=[0.25, 0.30], Dt=Dt, SV=SV, p_switch=p_switch)


def mixed_branch_model(A0, C1):
    """E5: regime 0 satisfies C=0 (with memory A0, so (A) fails there as soon
    as A0 != 0); regime 1 satisfies (A) with an active channel (C1 != 0,
    A1 = M1*C1, volet B broken). Per-regime disjunction holds for any A0."""
    SV, M = [0.30, 0.40], [0.50, -0.50]
    D = [0.50, 0.50]
    Dt = [M[k] * SV[k] for k in range(2)]
    A1 = M[1] * C1
    B1 = M[1] * D[1] + 0.20
    return _params(
        A=[A0, A1], B=[0.10, B1], C=[0.0, C1], D=D, SU=[0.40, 0.35], Dt=Dt, SV=SV, p_switch=0.10
    )


# ---------------------------------------------------------------------------
# error metric
# ---------------------------------------------------------------------------
def ab_model(C, dB=0.0):
    """E6: same blocks as slaving_A_model but with condition (B) controlled by
    dB: dB=0 gives a full-AB model (the constant-gain filter is exact there),
    dB!=0 leaves the model in {A==MC} but outside AB."""
    return slaving_A_model(C, dB=dB)


def matrix_slaving_model(C_row=(0.5, 0.2), p_switch=0.02):
    """E2-bis: q=2, s=1 instance of {A==MC}. Here A_r = M_r C_r is a genuine
    structural constraint (rank(A_r) <= s = 1), which the scalar case cannot
    impose: at q=s=1 any (A,C) with C!=0 satisfies A=MC for M=A/C."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 2, 2, 1
    P = np.array([[1 - p_switch, p_switch], [p_switch, 1 - p_switch]])
    SV = [np.array([[0.20]]), np.array([[0.60]])]
    M = [np.array([[0.6], [-0.3]]), np.array([[-0.5], [0.4]])]  # q x s
    D = [np.array([[0.50]]), np.array([[0.50]])]
    C = [np.array([list(C_row)]), np.array([list(C_row)])]  # s x q
    A = [M[k] @ C[k] for k in range(K)]  # rank <= s
    B = [M[k] @ D[k] + 0.15 for k in range(K)]  # (B) broken
    Dt = [M[k] @ SV[k] for k in range(K)]  # q x s
    Gam = [np.diag([0.25, 0.30]), np.diag([0.30, 0.20])]
    SU = [Gam[k] + M[k] @ SV[k] @ M[k].T for k in range(K)]
    fm = _FM(K, q, s, A, B, C, D)
    nc = _NC(K, q, s, SU, Dt, SV)
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def three_regime_mixed_model(A0, C1):
    """E5-bis: K=3 mixed-branch model -- regime 0 has C=0 with memory A0, the
    other two satisfy A_r = M_r C_r with C_r != 0. Shows the uniformity
    requirement is not a two-regime artifact."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 3, 1, 1
    q_sw = 0.10
    P = np.full((K, K), q_sw / (K - 1))
    np.fill_diagonal(P, 1.0 - q_sw)
    SV = [0.30, 0.40, 0.25]
    M = [0.50, -0.50, 0.35]
    D = [0.50, 0.50, 0.50]
    C = [0.0, C1, 0.6 * C1]
    A = [A0] + [M[k] * C[k] for k in (1, 2)]
    B = [0.10, M[1] * D[1] + 0.20, M[2] * D[2] + 0.20]
    Dt = [M[k] * SV[k] for k in range(K)]
    SU = [0.40, 0.35, 0.30]
    m = lambda v: [np.array([[x]], float) for x in v]
    fm = _FM(K, q, s, m(A), m(B), m(C), m(D))
    nc = _NC(K, q, s, m(SU), m(Dt), m(SV))
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def g2_degenerate_model(C=0.5, distinct_rows=False):
    """E8 (sharpness of (G2), Remark 'Assumption (G2) is sharp'): the whole
    observation row is regime-free (common C, D, b^Y, SV) and the regime is
    i.i.d. (identical transition rows), so the one-step predictive law of Y
    does not depend on the arrival regime -- (G2) fails.  Condition (A) holds
    at both regimes (A_r = M_r C), so the state gain is component-independent;
    the IMM is then exact with C != 0, showing the 'only if' of Theorem 1
    cannot survive without (G2).  With ``distinct_rows=True`` the transition
    matrix gets distinct rows ([[.9,.1],[.2,.8]]) while the observation row
    stays regime-free: the second half of (G2) alone restores the theorem
    (the IMM regime posterior is biased again)."""
    SV = [0.30, 0.30]  # common observation noise
    M = [0.6, -0.5]
    D = [0.50, 0.50]  # common D
    Dt = [M[k] * SV[k] for k in range(2)]
    A = [M[k] * C for k in range(2)]  # condition (A) at both regimes
    B = [0.10, 0.40]  # state rows DO differ across regimes
    P = [[0.9, 0.1], [0.2, 0.8]] if distinct_rows else None
    p = _params(
        A=A, B=B, C=[C, C], D=D, SU=[0.25, 0.30], Dt=Dt, SV=SV, p_switch=0.5, P=P
    )  # p_switch=0.5: identical rows (i.i.d.)
    return p


def g2_vector_model(couple=False):
    """E8, vector case (q=1, s=2): the state enters y1 only (C=[c,0]^T,
    Sigma_V=I, first row of D and b regime-free), the regime is carried by the
    autonomous second component y2 (D_22 = 0.3 / -0.6), transition rows
    identical, A_r = M_r C_r. The observation row IS regime-dependent, but its
    state-informed part is not: the IMM regime posterior is exact. With
    ``couple=True`` D_12 becomes regime-dependent (0.2 / -0.3): y2 feeds y1,
    C^T Sigma_V^-1 D depends on the regime, and the IMM is biased."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 2, 1, 2
    P = np.full((K, K), 0.5)
    SV = [np.eye(2), np.eye(2)]
    M = [np.array([[0.6, 0.3]]), np.array([[-0.5, 0.2]])]
    C = [np.array([[0.5], [0.0]]) for _ in range(K)]
    e = (0.2, -0.3) if couple else (0.0, 0.0)
    D = [np.array([[0.5, e[k]], [0.0, (0.3, -0.6)[k]]]) for k in range(K)]
    A = [M[k] @ C[k] for k in range(K)]
    B = [np.array([[0.10, 0.20]]), np.array([[0.30, -0.10]])]
    Dt = [M[k] @ SV[k] for k in range(K)]
    Gam = [0.25, 0.30]
    SU = [np.array([[Gam[k]]]) + M[k] @ SV[k] @ M[k].T for k in range(K)]
    fm = _FM(K, q, s, A, B, C, D)
    nc = _NC(K, q, s, SU, Dt, SV)
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def constant_second_order_model(p_switch=0.10):
    """E9: outside the union (C=0.4, A=0.5 != M*C = 0.4/3) with *constant*
    second-order blocks A, C, SU, Delta, SV -- only B and D switch (the regime
    is identifiable through D). Under a regime-common initialization every
    per-history covariance is the same and the gain step of the necessity
    proof is empty; GPB2 is biased nonetheless (likelihood step)."""
    return _params(
        A=[0.5, 0.5],
        B=[0.10, 0.30],
        C=[0.4, 0.4],
        D=[0.2, 0.6],
        SU=[0.30, 0.30],
        Dt=[0.10, 0.10],
        SV=[0.30, 0.30],
        p_switch=p_switch,
    )


def cross_annihilation_model(annihilate=True, p_switch=0.10, c2=None):
    """E10: q=2, s=1, K=2. Memories N_j = A_j - M_j C_j = e_2 v_j^T (rank 1,
    nonzero) at both regimes. With ``annihilate=True`` the observation rows
    are C_k = [c_k, 0], so C_k N_j = 0 for every pair (j, k): the model is
    outside {C==0} U {A==MC} but inside the cross-annihilation family. With
    ``annihilate=False`` the rows become C_k = [c_k, 0.3] (same memories):
    C_k N_j != 0 and GPB2 is biased. ``c2`` overrides the second row entry
    (a continuous violation of the cross-annihilation, S13e)."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 2, 2, 1
    P = np.array([[1 - p_switch, p_switch], [p_switch, 1 - p_switch]])
    SV = [np.array([[0.20]]), np.array([[0.60]])]
    M = [np.array([[0.6], [-0.3]]), np.array([[-0.5], [0.4]])]
    D = [np.array([[0.50]]), np.array([[0.50]])]
    if c2 is None:
        c2 = 0.0 if annihilate else 0.3
    C = [np.array([[0.5, c2]]), np.array([[0.3, c2]])]
    N = [np.array([[0.0, 0.0], [0.4, 0.5]]), np.array([[0.0, 0.0], [-0.3, 0.6]])]
    A = [M[k] @ C[k] + N[k] for k in range(K)]
    B = [M[k] @ D[k] + 0.15 for k in range(K)]
    Dt = [M[k] @ SV[k] for k in range(K)]
    Gam = [np.diag([0.25, 0.30]), np.diag([0.30, 0.20])]
    SU = [Gam[k] + M[k] @ SV[k] @ M[k].T for k in range(K)]
    fm = _FM(K, q, s, A, B, C, D)
    nc = _NC(K, q, s, SU, Dt, SV)
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def jmls_cross_annihilation_model(kappa=(0.8, -0.5), p_switch=0.10):
    """A jump Markov linear system (JMLS) in the cross-annihilation family
    that is **not** AB (regression gauge of the block AB test). K=2, q=2, s=1,
    written in the pairwise form with H = [1, 0]: A_r = kappa_r e_1 e_2^T,
    B_r = 0, C_r = H A_r, D_r = 0, Sigma_U,r = Sigma_u,r (diagonal), Delta_r =
    Sigma_u,r H^T, Sigma_V,r = H Sigma_u,r H^T + Sigma_v,r. The memories
    N_r = A_r - M_r C_r = kappa_r (1 - Sigma_u,r[0,0] / Sigma_V,r) e_1 e_2^T are
    nonzero, yet C_k N_j = 0 for every pair since C_k is a multiple of e_2^T:
    GPB2 is exact and the constant-gain filter is biased (~2e-3 in normalized
    sup norm on 10-step records). The pairwise regression residuals of the
    (PU) property (``pu_residual_max``) vanish on it; only the block test
    (``ab_residual_max``) rejects it."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 2, 2, 1
    P = np.array([[1 - p_switch, p_switch], [p_switch, 1 - p_switch]])
    Ht = np.array([[1.0, 0.0]])
    Su = [np.diag([0.5, 1.0]), np.diag([0.8, 0.6])]
    Sv = [np.array([[0.3]]), np.array([[0.9]])]
    A = [kappa[r] * np.array([[0.0, 1.0], [0.0, 0.0]]) for r in range(K)]
    B = [np.zeros((q, s)) for _ in range(K)]
    C = [Ht @ A[r] for r in range(K)]
    D = [np.zeros((s, s)) for _ in range(K)]
    SU = [Su[r] for r in range(K)]
    Dt = [Su[r] @ Ht.T for r in range(K)]
    SV = [Ht @ Su[r] @ Ht.T + Sv[r] for r in range(K)]
    fm = _FM(K, q, s, A, B, C, D)
    nc = _NC(K, q, s, SU, Dt, SV)
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def ry_markov_model(residual_in_kernel=True, beta=(0.2, -0.15), p_switch=0.10):
    """E11: q=2, s=1, K=2. Rows C_k = [c_k, 0], memories N_j = e_2 v_j^T (so
    C_k N_j = 0), input residual B_j - M_j D_j = beta_j e_2 (in the kernel of
    the rows: (R,Y) Markov, class Y) or beta_j e_1 (seen by the rows: off Y).
    Outside CGOMSM1 (C != 0) and AB (N != 0) in both cases."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 2, 2, 1
    P = np.array([[1 - p_switch, p_switch], [p_switch, 1 - p_switch]])
    SV = [np.array([[0.20]]), np.array([[0.60]])]
    M = [np.array([[0.6], [-0.3]]), np.array([[-0.5], [0.4]])]
    D = [np.array([[0.50]]), np.array([[0.50]])]
    C = [np.array([[0.5, 0.0]]), np.array([[0.3, 0.0]])]
    N = [np.array([[0.0, 0.0], [0.4, 0.5]]), np.array([[0.0, 0.0], [-0.3, 0.6]])]
    e = np.array([[0.0], [1.0]]) if residual_in_kernel else np.array([[1.0], [0.0]])
    A = [M[k] @ C[k] + N[k] for k in range(K)]
    B = [M[k] @ D[k] + beta[k] * e for k in range(K)]
    Dt = [M[k] @ SV[k] for k in range(K)]
    Gam = [np.diag([0.25, 0.30]), np.diag([0.30, 0.20])]
    SU = [Gam[k] + M[k] @ SV[k] @ M[k].T for k in range(K)]
    fm = _FM(K, q, s, A, B, C, D)
    nc = _NC(K, q, s, SU, Dt, SV)
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def jmls_model(kappas=(0.8, -0.5), full_su=False, p_switch=0.10):
    """E12: a genuine jump Markov linear system, x_{n+1} = A*_r x_n + u_{n+1},
    y_n = H x_n + v_n, with independent noises and Sigma_v > 0, embedded as
    a pair model (C_r = H A*_r, B_r = D_r = 0, Delta_r = Sigma_u,r H^T,
    Sigma_V,r = H Sigma_u,r H^T + Sigma_v,r). Here q=2, s=1, H = [1 0] and
    A*_r = kappa_r [[0, 1], [0, 0]]: the measured coordinate is renewed at
    every step from the unmeasured one, which is white. Then C_r != 0 (not
    CGOMSM1) and N_r = (I - M_r H) A*_r != 0 (not AB) at both regimes. With
    diagonal Sigma_u (default) M_r is along e_1, so C_k N_j = H A*_k (I -
    M_j H) A*_j = 0 for every pair: a JMLS outside both branches inside the
    GPB2 domain. With ``full_su=True`` M_r acquires a second component and
    C_k N_j != 0."""
    from awesometmc.classes.FMatrix import FMatrix as _FM
    from awesometmc.classes.NoiseCovariance import GSSNoiseCovariance as _NC

    K, q, s = 2, 2, 1
    P = np.array([[1 - p_switch, p_switch], [p_switch, 1 - p_switch]])
    H = np.array([[1.0, 0.0]])
    if full_su:
        Su = [np.array([[0.5, 0.2], [0.2, 1.0]]), np.array([[0.8, -0.3], [-0.3, 0.6]])]
    else:
        Su = [np.diag([0.5, 1.0]), np.diag([0.8, 0.6])]
    Sv = [np.array([[0.3]]), np.array([[0.9]])]
    A = [kap * np.array([[0.0, 1.0], [0.0, 0.0]]) for kap in kappas]
    B = [np.zeros((q, s)) for _ in range(K)]
    C = [H @ A[k] for k in range(K)]
    D = [np.zeros((s, s)) for _ in range(K)]
    Dt = [Su[k] @ H.T for k in range(K)]
    SV = [H @ Su[k] @ H.T + Sv[k] for k in range(K)]
    fm = _FM(K, q, s, A, B, C, D)
    nc = _NC(K, q, s, Su, Dt, SV)
    p = GSSParams(
        K=K,
        q=q,
        s=s,
        P=P,
        f_matrix=fm,
        noise_cov=nc,
        pi0=None,
        mu_z0_list=[np.zeros((q + s, 1)) for _ in range(K)],
        Sigma_z0_list=[np.eye(q + s) for _ in range(K)],
    )
    return _stable_model(p)


def _with_init(params, mu_list, Sigma_list):
    """Copy of ``params`` with the given per-regime initial laws for Z_1."""
    K = params.K
    return GSSParams(
        K=K,
        q=params.q,
        s=params.s,
        P=params.P,
        f_matrix=params.f_matrix,
        noise_cov=params.noise_cov,
        pi0=params.pi0,
        mu_z0_list=[np.array(m, dtype=float) for m in mu_list],
        Sigma_z0_list=[0.5 * (np.array(S) + np.array(S).T) for S in Sigma_list],
        b_list=[params.b(k) for k in range(K)],
        G_list=[params.G(k) for k in range(K)] if params.p > 0 else None,
    )


# ---------------------------------------------------------------------------
# error metric
# ---------------------------------------------------------------------------
def _rel(a, b):
    """Normalized sup-norm deviation, eq. (metric) of the paper."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-12))


def _run_cg(params, ys):
    """Constant-gain (CGOMSM2) filter, the third filter of the map, as Section V-A
    of the paper defines it on any model: read-out M_k y_n + c_k and regime kernel
    N(y_{n+1}; C_k (M_j y_n + c_j) + D_k y_n + b^Y_k, C_k Gamma_j C_k^T + Sigma_V(k)).
    The first step, and the first transition, use the stated initial law.

    Returns (E_x, Var_x, pi), as the other reference filters.
    """
    K, q, s = params.K, params.q, params.s
    ys = np.asarray(ys, dtype=float).reshape(-1, s)
    nc, fm = params.noise_cov, params.f_matrix
    M = [nc.M(k) for k in range(K)]
    c = [params.b(k)[:q, 0] - M[k] @ params.b(k)[q:, 0] for k in range(K)]
    Gamma = np.array([nc.Gamma(k) for k in range(K)])

    mu0 = np.array([params.mu_z0(k).ravel() for k in range(K)])
    S0 = np.array([params.Sigma_z0(k) for k in range(K)])
    logw = np.log(params.pi0)
    m, V = np.zeros((K, q)), np.zeros((K, q, q))  # law of X_n given (r_n = k, y_{1:n})
    for k in range(K):
        gain = np.linalg.solve(S0[k][q:, q:], S0[k][q:, :q]).T
        dev = ys[0] - mu0[k, q:]
        logw[k] += _gauss_logpdf(dev, S0[k][q:, q:])
        m[k] = mu0[k, :q] + gain @ dev
        V[k] = S0[k][:q, :q] - gain @ S0[k][q:, :q]

    E_x, Var_x, pis = [], [], []
    for n, y in enumerate(ys):
        if n > 0:
            logs = np.empty((K, K))
            for j in range(K):
                for k in range(K):
                    C = fm.C(k)
                    nu = y - C @ m[j] - fm.D(k) @ ys[n - 1] - params.b(k)[q:, 0]
                    logs[j, k] = np.log(pis[-1][j] * params.P[j, k]) + _gauss_logpdf(
                        nu, C @ V[j] @ C.T + nc.Sigma_V(k)
                    )
            logw = np.logaddexp.reduce(logs, axis=0)
            m = np.array([M[k] @ y + c[k] for k in range(K)])
            V = Gamma
        pi = np.exp(logw - np.logaddexp.reduce(logw))
        mean = pi @ m
        d = m - mean
        E_x.append(mean)
        Var_x.append(np.einsum("k,kab->ab", pi, V) + np.einsum("k,ka,kb->ab", pi, d, d))
        pis.append(pi)
    return np.array(E_x), np.array(Var_x), np.array(pis)


def _exact_mean(params, ys):
    """E[X_n | y_{1:n}] of :func:`exact_mixture_filter`, all histories of a step in
    one batch: E4 needs 1000 runs of 2^13 histories."""
    K, q, s = params.K, params.q, params.s
    ys = np.asarray(ys, dtype=float).reshape(-1, s, 1)
    H = _obs_matrix(q, s)
    F = [params.f_matrix.F(k) for k in range(K)]
    z = np.array([params.mu_z0(k).reshape(-1, 1) for k in range(K)])
    Pc = np.array([params.Sigma_z0(k) for k in range(K)])
    logw, r = np.log(params.pi0), np.arange(K)
    out = []
    for n, y in enumerate(ys):
        if n > 0:
            logw = np.concatenate([logw + np.log(params.P[r, k]) for k in range(K)])
            SW = params.noise_cov.Sigma_W
            Pc = np.concatenate([F[k] @ Pc @ F[k].T + SW(k) for k in range(K)])
            z = np.concatenate([F[k] @ z + params.b(k).reshape(-1, 1) for k in range(K)])
            r = np.repeat(np.arange(K), len(r))
        z, Pc, ll = _kalman_exact_y_update_batch(z, Pc, y, H)
        logw = logw + ll
        w = np.exp(logw - logw.max())
        out.append(w @ z[:, :q, 0] / w.sum())
    return np.array(out)


class Gap:
    """Per-seed gaps for one (filter, quantity), summarized as median [min, max].

    The maximum alone is an order statistic on a small sample and grows with
    the number of runs; the median with its observed range is what a reader
    can reproduce. On the exactness domains all three coincide at machine
    precision, and we then quote the maximum as the conservative reading.
    """

    __slots__ = ("v",)

    def __init__(self, values):
        self.v = np.sort(np.asarray(values, dtype=float))

    @property
    def med(self):
        return float(np.median(self.v))

    @property
    def lo(self):
        return float(self.v[0])

    @property
    def hi(self):
        return float(self.v[-1])

    def __format__(self, spec):
        # machine precision: one number is enough
        if self.hi < 1e-10:
            return f"{self.hi:.1e}"
        return f"{self.med:.1e} [{self.lo:.0e},{self.hi:.0e}]"

    def __str__(self):
        return format(self, "")


def gaps(params, n_steps=N_STEPS, with_cg=False, n_seeds=N_SEEDS):
    """Normalized sup-norm deviations to the exact mixture filter, per seed.

    Returns {filter: (Gap_mean, Gap_var, Gap_posterior)}. The constant-gain
    filter is included only on request.
    """
    names = ["imm", "gpb2"] + (["cg"] if with_cg else [])
    acc = {k: [[], [], []] for k in names}
    for sd in range(n_seeds):
        _, _, ys = _simulate(params, n_steps, seed=SEED0 + sd)
        ex_e, v_e, pi_e = exact_mixture_filter(params, ys)
        runs = {
            "imm": lambda: imm_filter(params, ys)[:3],
            "gpb2": lambda: gpb2_filter(params, ys)[:3],
            "cg": lambda: _run_cg(params, ys),
        }
        for name in names:
            ex, v, pi = runs[name]()
            for i, g in enumerate((_rel(ex, ex_e), _rel(v, v_e), _rel(pi, pi_e))):
                acc[name][i].append(g)
    return {k: tuple(Gap(c) for c in cols) for k, cols in acc.items()}


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------
def exp1_imm_realizes_cgo():
    print("E1  CGOMSM1 with state memory (C=0, A=(0.7,0.4)):")
    g = gaps(cgo_memory_model())
    for name in ("imm", "gpb2"):
        e, v, p = g[name]
        print(f"    {name:4s}  E_x {e}   Var {v}   posterior {p}")
    return g


def exp2_slaving_A(Cs=(0.0, 0.2, 0.4, 0.55)):
    print("E2  slaving (A) only (A=MC, B!=MD), coupling C swept:")
    out = {}
    for C in Cs:
        g = gaps(slaving_A_model(C))
        out[C] = g
        print(
            f"    C={C:<5} IMM  E_x {g['imm'][0]:<22} post {g['imm'][2]:<22}"
            f"| GPB2 E_x {g['gpb2'][0]:<12} post {g['gpb2'][2]}"
        )
    return out


def exp3_off_union(C=0.4, epss=(0.05, 0.2, 0.5)):
    print(f"E3  outside the union (C={C}, A=MC+eps):")
    out = {}
    for eps in epss:
        g = gaps(off_union_model(C, eps))
        out[eps] = g
        print(
            f"    eta={eps:<5} GPB2 E_x {g['gpb2'][0]:<22} post {g['gpb2'][2]:<22}"
            f"| IMM E_x {g['imm'][0]}"
        )
    return out


def exp3_near_autonomy(Cs=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1)):
    """E3, second part: approach {C==0} with a full state memory (model of E1 with a
    coupling C != 0) and fit the log-log slopes of the median gaps."""
    print("E3  (second part) near C=0 with state memory A_r in {0.7, 0.4}:")
    meds = {(name, i): [] for name in ("imm", "gpb2") for i in (0, 2)}
    for C in Cs:
        g = gaps(cgo_memory_model(C))
        for (name, i), v in meds.items():
            v.append(g[name][i].med)
        print(
            f"    C={C:<6} IMM E_x {g['imm'][0]:<22} post {g['imm'][2]:<22}"
            f"| GPB2 E_x {g['gpb2'][0]:<22} post {g['gpb2'][2]}"
        )
    slopes = {key: float(np.polyfit(np.log(Cs), np.log(v), 1)[0]) for key, v in meds.items()}
    print(
        f"    log-log slopes: IMM E_x {slopes['imm', 0]:.2f} post {slopes['imm', 2]:.2f}"
        f" | GPB2 E_x {slopes['gpb2', 0]:.2f} post {slopes['gpb2', 2]:.2f}"
    )
    return slopes


def exp5_mixed_branch(A0s=(0.0, 0.4, 0.8), C1s=(0.3, 0.7)):
    print("E5  mixed branches (r0: C=0 memory A0; r1: C1!=0, A1=M1*C1):")
    out = {}
    for A0 in A0s:
        for C1 in C1s:
            g = gaps(mixed_branch_model(A0, C1))
            out[(A0, C1)] = g
            print(
                f"    A0={A0:<4} C1={C1:<4} GPB2 E_x {g['gpb2'][0]:<22}"
                f" post {g['gpb2'][2]:<22}| IMM E_x {g['imm'][0]}"
            )
    return out


def exp6_constant_gain(Cs=(0.4, 0.55)):
    """The third filter of the map: exact on AB, biased on {A==MC}\\AB."""
    print("E6  constant-gain filter (AB row: dB=0; off-AB row: dB=0.15):")
    out = {}
    for C in Cs:
        for dB in (0.0, 0.15):
            g = gaps(ab_model(C, dB=dB), with_cg=True)
            out[(C, dB)] = g
            tag = "AB    " if dB == 0.0 else "{A=MC}"
            print(
                f"    C={C:<5} {tag} CG {g['cg'][0]:<22}"
                f"| GPB2 {g['gpb2'][0]:<12} | IMM {g['imm'][0]}"
            )
    return out


def exp7_beyond_scalar():
    """Dimension and regime-count generalizations of E2 and E5."""
    print("E7  beyond the scalar two-regime case:")
    g = gaps(matrix_slaving_model())
    print(f"    q=2,s=1 {{A=MC}} (rank(A)<=s)  GPB2 {g['gpb2'][0]:<12}| IMM {g['imm'][0]}")
    out = {"q2": g}
    for A0 in (0.0, 0.8):
        g3 = gaps(three_regime_mixed_model(A0, 0.7), n_steps=8)
        out[f"K3_A0={A0}"] = g3
        print(f"    K=3,N=8 mixed A0={A0:<4}        GPB2 {g3['gpb2'][0]:<22}| IMM {g3['imm'][0]}")
    return out


def exp8_g2_sharpness():
    """Sharpness of (G2): with the observation row regime-free and an i.i.d.
    regime, the IMM is exact although C != 0 (Remark 'G2 is sharp')."""
    print("E8  sharpness of (G2) (regime-free observation row, i.i.d. regime, C=0.5):")
    g = gaps(g2_degenerate_model())
    print(
        f"    (G2) fails:  IMM  E_x {g['imm'][0]}   post {g['imm'][2]}   (GPB2 E_x {g['gpb2'][0]})"
    )
    g2 = gaps(g2_degenerate_model(distinct_rows=True))
    print(
        f"    rows distinct, observation row still regime-free:"
        f"  IMM  E_x {g2['imm'][0]}   post {g2['imm'][2]}"
        f"   (GPB2 E_x {g2['gpb2'][0]})"
    )
    g3 = gaps(g2_vector_model())
    print(
        f"    s=2, regime in the state-blind component y2, i.i.d. rows:"
        f"  IMM  E_x {g3['imm'][0]}   post {g3['imm'][2]}"
        f"   (GPB2 E_x {g3['gpb2'][0]})"
    )
    g4 = gaps(g2_vector_model(couple=True))
    print(
        f"    s=2, y2 coupled into y1 (D_12 regime-dependent):"
        f"  IMM  E_x {g4['imm'][0]}   post {g4['imm'][2]}"
        f"   (GPB2 E_x {g4['gpb2'][0]})"
    )
    return g, g2, g3, g4


def exp4_time_profile(n_steps=13, n_seeds=1000, p_fast=0.2):
    """E4: per-time error profiles on fast-mixing gauges -- does the error
    accumulate over time, or settle after the transient?  Reported: the median
    error level over steps 4-8 and over steps 9-13, and their ratio (steps 1-3,
    where the error is still building up, are left out; a ratio close to 1 means
    a plateau). On 25 runs the ratio ranges from about 0.5 to 2.5."""
    runners = {
        "GPB2": lambda p, ys: gpb2_filter(p, ys)[0],
        "IMM": lambda p, ys: imm_filter(p, ys)[0],
        "CG": lambda p, ys: _run_cg(p, ys)[0],
    }

    print(f"E4  time profiles (fast mixing p={p_fast}, N={n_steps}, {n_seeds} seeds): late/early")
    out = {}
    for par, builder, names in (
        ("eta", lambda v: off_union_model(0.4, v, p_switch=p_fast), ("GPB2", "IMM")),
        ("dB", lambda v: slaving_A_model(0.4, dB=v, p_switch=p_fast), ("CG",)),
    ):
        for v in (0.1, 0.3):
            p = builder(v)
            err = {name: [] for name in names}
            for sd in range(n_seeds):
                _, _, ys = _simulate(p, n_steps, seed=SEED0 + sd)
                ex_e = _exact_mean(p, ys)
                sc = np.max(np.abs(ex_e)) + 1e-12
                for name in names:
                    err[name].append(np.max(np.abs(runners[name](p, ys) - ex_e), axis=1) / sc)
            for name in names:
                med = np.median(err[name], axis=0)
                h1, h2 = float(np.median(med[3:8])), float(np.median(med[8:]))
                out[(name, v)] = h2 / h1
                print(
                    f"    {name:<4} {par:<3}={v:<4} steps 4-8 {h1:.2e}"
                    f"  steps 9-{n_steps} {h2:.2e}  ratio {h2 / h1:.2f}"
                )
    return out


def exp9_g3_initialization():
    """E9: (G3) versus the quantifier over admissible initializations.
    (a) regime-common initial law (stationary moments averaged over regimes):
        all per-history covariances equal, gain step empty, yet GPB2 is not
        exact (necessity carried by the likelihood step);
    (b) same means, initial covariances scaled by 0.5 / 2.0 per regime: the
        covariances spread (Lemma 'Reachable covariances'), the bias grows."""
    print(
        "E9  (G3) and the initialization quantifier (constant 2nd-order"
        " blocks, C=0.4, A=0.5 != MC):"
    )
    p = constant_second_order_model()
    K = p.K
    mu0 = sum(p.mu_z0(k) for k in range(K)) / K
    S0 = sum(p.Sigma_z0(k) for k in range(K)) / K
    out = {}
    pa = _with_init(p, [mu0] * K, [S0] * K)
    out["common"] = gaps(pa)
    print(
        f"    (a) common init, gain step empty  GPB2 E_x {out['common']['gpb2'][0]}"
        f"  post {out['common']['gpb2'][2]}| IMM E_x {out['common']['imm'][0]}"
    )
    pb = _with_init(p, [mu0] * K, [0.5 * S0, 2.0 * S0])
    out["spread"] = gaps(pb)
    print(
        f"    (b) Sigma0(r) x0.5/x2, spread  GPB2 E_x {out['spread']['gpb2'][0]}"
        f"  post {out['spread']['gpb2'][2]}| IMM E_x {out['spread']['imm'][0]}"
    )
    return out


def exp10_cross_annihilation():
    """E10: the matrix case -- GPB2 exact on the cross-annihilation family
    outside the union, biased once the observation rows leave the kernel of
    the memories."""
    print(
        "E10 matrix case q=2: cross-annihilation C_k N_j = 0 (all memories"
        " singular, nonzero; C_k != 0):"
    )
    out = {}
    for tag, ann in (("C_k N_j = 0 ", True), ("C_k N_j != 0", False)):
        g = gaps(cross_annihilation_model(annihilate=ann))
        out[ann] = g
        print(
            f"    {tag}  GPB2 E_x {g['gpb2'][0]:<22} var {g['gpb2'][1]:<22}"
            f" post {g['gpb2'][2]:<22}| IMM E_x {g['imm'][0]}"
        )
    return out


def exp11_ry_markov():
    """E11: the (R,Y)-Markov class -- CGOMSM2 regime recursion exact on it (state
    read-out not), biased off it; GPB2 exact on both (cross-annihilation)."""
    print("E11 (R,Y)-Markov class (q=2): C_k N_j = 0, input residual B-MD in / out of ker C:")
    out = {}
    for tag, inker in (
        ("B-MD in ker C  [(R,Y) Markov]", True),
        ("B-MD seen by C [not Markov]", False),
    ):
        g = gaps(ry_markov_model(residual_in_kernel=inker), with_cg=True)
        out[inker] = g
        print(
            f"    {tag}  CGOMSM2 post {g['cg'][2]:<22} CGOMSM2 E_x {g['cg'][0]:<22}"
            f"| GPB2 post {g['gpb2'][2]:<12} E_x {g['gpb2'][0]:<12}| IMM post {g['imm'][2]}"
        )
    return out


def exp12_jmls_outside_branches():
    """E12: a classical jump system (separate measurement equation, Sigma_v > 0)
    outside both branches on which GPB2 is exact and the IMM is not; a full
    state-noise covariance breaks the cross-annihilation and biases GPB2. The
    model is also (R,Y)-Markov, so the CGOMSM2 regime recursion is exact on
    it while its constant read-out is not."""
    from awesometmc.utils.exactness import gpb2_domain_residual, imm_domain_residual

    print(
        "E12 JMLS q=2, s=1, H=[1 0], A*_r = kappa_r e_1 e_2^T (H A*_r != 0, N_r != 0 at both regimes):"
    )
    out = {}
    for tag, full in (
        ("Sigma_u diagonal [C_k N_j = 0] ", False),
        ("Sigma_u full     [C_k N_j != 0]", True),
    ):
        p = jmls_model(full_su=full)
        g = gaps(p, with_cg=not full)
        out[full] = g
        n_ab = max(
            float(np.max(np.abs(p.f_matrix.A(k) - p.noise_cov.M(k) @ p.f_matrix.C(k))))
            for k in range(p.K)
        )
        print(
            f"    {tag}  residuals: IMM {imm_domain_residual(p):.2f}, GPB2 {gpb2_domain_residual(p):.1e},"
            f" max|A-MC| {n_ab:.2f}"
        )
        line = (
            f"      GPB2 E_x {g['gpb2'][0]:<22} post {g['gpb2'][2]:<22}"
            f"| IMM E_x {g['imm'][0]:<22} post {g['imm'][2]}"
        )
        if not full:
            line += f"\n      CGOMSM2 post {g['cg'][2]:<22} E_x {g['cg'][0]}"
        print(line)
    return out


def main():
    print(
        f"Exactness-domain checks -- ground truth: exact K^N mixture filter "
        f"(N={N_STEPS}, {N_SEEDS} seeds), normalized sup-norm gaps:\nmedian [min,max] off the domains; a single number = machine precision (max over all runs).\n"
    )
    exp1_imm_realizes_cgo()
    print()
    exp2_slaving_A()
    print()
    exp3_off_union()
    print()
    exp3_near_autonomy()
    print()
    exp4_time_profile()
    print()
    exp5_mixed_branch()
    print()
    exp6_constant_gain()
    print()
    exp7_beyond_scalar()
    print()
    exp8_g2_sharpness()
    print()
    exp9_g3_initialization()
    print()
    exp10_cross_annihilation()
    print()
    exp11_ry_markov()
    print()
    exp12_jmls_outside_branches()


if __name__ == "__main__":
    main()
