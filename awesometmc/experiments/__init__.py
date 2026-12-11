"""
awesometmc/experiments
======================
Scripts behind the numbers and figures of the companion papers. Each is run
as ``python -m awesometmc.experiments.<module>``.

Shared
------
models_paper        reference models M1, M2, M3 (``get_params``) and
                    ``_params_from_dict`` (parameter dict → GSSParams)
reference_filters   exact mixture filter, IMM, GPB2, RBPF, oracle
reference_smoothers ground-truth fixed-interval smoother
metrics             RMSE, ANEES, Ljung–Box, Jarque–Bera, BIC

TAC paper (CGOMSM1 / CGOMSM2)
-----------------------------
tac_stationary      Section V-A to V-C (stationary THGMSMs)
tac_rivers          Section V-D (river discharge with a measured input)
tac_simulations     all cases of the study (``e`` and ``d`` are in the paper)

TSP exactness paper and smoothing papers
----------------------------------------
cns_exactness       experiments E1–E12 of the exactness-domains paper
make_cns_figures    its figures
smoothing_exactness experiments S1–S13 of the exact-smoothing papers

Other studies
-------------
study                     experimental report (E1–E10, Efair, Econsigne)
homotopy_cgo_ngh          CGO → NGH homotopy; imm_cgo_projection along it
fuzzy_cgofmsm(_paper)     fuzzy switching filter and its simulation study
make_real_structure_fig   real-data structure figure of the report
make_paper_figures        figures of an earlier draft (with make_vehicle_consigne_fig)
"""
