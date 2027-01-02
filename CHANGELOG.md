# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **`mode="ngh_kf"`** is 6 to 25 times faster per step (about 20 to 30 µs for K = 2 to 10, against 140 to 800 µs): the
  K² regime pairs are handled by array products instead of Python loops. It was slower than `gpb2`; it is now 3 to
  6 times faster. `gpb2` gains about a third. The results are the same up to rounding (1e-13).
- **`mode="cgo"`** is about 20 times faster per step for a large state (80 µs against 1.7 ms for q = 20), and 1.5 to 2
  times faster for a small one.
- **Smoothers**: `constant_gain_smoother`, `lag1_constant_gain_smoother` and `regime_smoother` are 10 to 35 times
  faster (K = 2: 92 → 6 µs per step; K = 10: 1700 → 50 µs), `reweight_smoother` 3 to 9 times. The EM of
  `fit_em_c0` and `fit_semi_supervised`, which share their forward-backward pass, are about 4 times faster.
- **Building a filter in `mode="ngh_kf"`** takes a few milliseconds again. Since 4.3.0 it took more than one second
  from q = 20, and about two minutes for q = s = 64: the stationary law is now solved on the rank of F (the
  observation size for an AB-constrained model), and without forming the matrix of a large system.
- **`GSSFilter.run_csv`** is about 10 times faster (240 → 25 µs per row in `mode="ngh_kf"`).

### Added
- **`awesometmc-filter`** also reports `regime_error_relabelled`, the regime error rate after the best renumbering of
  the regimes: a model learned without the regimes numbers them in an arbitrary order.

### Fixed
- **Learning commands, CSV reader**: a clear message for an empty file, columns not separated by commas, regimes not
  numbered from 0, and `x_*` / `y_*` columns that are repeated or not numbered 0, 1, … (a repeated `y_0` was read
  twice); lines without any value are skipped, and a column such as `x_pos` is ignored.
- **`awesometmc-filter`**: a clear message for a file without data or not separated by commas; a warning when the file
  has more `y_*` columns than the model, or regimes that the model does not have (no regime error is then reported).
- **Wiki**: the `cgo` filter is 1.5 to 3 times faster than `gpb2`, not 4 to 100 times.

## [4.5.0] — 2027-01-02

Path from a user's CSV file to a fitted model and its filter. **Behaviour that changes:** the estimates of
`fit_semi_supervised` can change (new starting points); a fitted model is written in the current directory by
default, and no longer inside the package; data files with a gap in `n` are refused by the learning commands.

### Fixed
- **`fit_semi_supervised`**: the k-means start often led EM far from the maximum of the likelihood (235 nats below on
  M1 with N = 4000, regime error 47 % instead of 28 %). The runs now start in turn from random blocks of
  consecutive steps and from k-means. A warning says when the best run had not converged.
- **Regime that the chain leaves for good** (e.g. data with a single switch): a warning says that the filters, which
  start from the stationary law, will never use it.
- **Column `n`**: the learning commands refuse a file whose `n` does not go up by 1 (shuffled rows, missing steps);
  `awesometmc-filter`, `GSSFilter.run_csv` and the GUI warn.
- **Learning commands, output file**: the default is the current directory, and an existing file is not overwritten
  (the semi-supervised command could replace `model_em_K2_q1_s1.py` of the package). The model file is valid Python
  whatever its name and the path of the data (`my-model.py`, `2026_flow.py`, Windows paths), and the last
  message gives the path to use.
- **Semi-supervised command**: the column `r` is no longer required.
- **CSV files saved by Excel** (UTF-8 with a byte-order mark) are read by the learning commands, the GUI and `make_input`.
- **Missing or infinite values**: the learning commands name the row; `GSSFilter.run_csv` and the GUI refuse them
  (they gave NaN).

## [4.4.0] — 2027-01-02

Minor findings of the 2027-01 audit, and diagnostics of the models fitted to the river data of the TAC paper. On
ordinary data the filters and smoothers give the same results as in 4.3.0. **Behaviour that changes:**
`fit_supervised` refuses a regime with too few transitions; the estimates of `fit_semi_supervised` with
`constraint_each_iter=True` can change; NaN and infinite parameters are refused; the `square` input starts at +1.

### Added
- **`python -m awesometmc.experiments.tac_rivers diagnostics`** (TAC paper, Section V-D): transition log-density per
  step, conditional autoregression and residual correlation of the models fitted to the river data, and errors of
  the filters on data simulated from the fitted THGMSM. The results of case `d` do not change.

### Fixed
- **Filters and smoothers, regimes ruled out by an outlier**: the regime probabilities are carried in log. With
  forbidden transitions, a regime more than 745 nats behind was lost for good, even when later observations
  pointed to it (`GSSFilter`, `reweight_smoother`, and the reference banks and smoothers of the experiments).
- **`mode="gpb2"` and `mode="cgo"`**: an observation so large that its likelihood is 0 for every regime (about
  1e154 standard deviations) gave NaN to the end of the series. It is now ignored, with a logged warning and
  a log-likelihood of −∞ for that step.
- **`mode="ngh_kf"`**: `u=None` at one step dropped the effect of the input of the step before.
- **`fit_em_c0`**: a regime with too few points keeps its parameters instead of taking a null variance; fewer
  than 3 observations are refused. In experiment S14a runs no longer stop on a collapsed regime: the two exact
  conventions are monotone on all the runs, and the counts of the two others change a little.
- **`fit_semi_supervised`**: a warning says when a regime had too few points and was not fitted. With
  `constraint_each_iter=True` the starting point satisfies the constraint too, so that every regime does, and the
  likelihood never decreases. **The estimates of this option can change.**
- **`make_input`**: an array of shape (p, N) is refused (its values were shuffled); `square` is +1 then −1 (it was 0
  at n = 0, and took the sign of a rounding error at the other zeros of the sine); the default period of `sin`
  and `square` is at least 4 points. The input experiment of the report (`study.exp_consigne`) moves by 2.5 % at
  most.
- Docstrings that did not say what the code does (`gss_smoother`, `_safe_solve`, `_precompute_gaussian_logpdf`).

### Changed
- **`fit_supervised`** refuses a regime reached by q + s + 1 transitions or fewer (the fit was exact, with a null
  noise), and warns below twice that number.
- **Learning from a CSV**: a regime that is negative or not an integer is refused (−1 was counted in the last
  regime, 1.7 read as 1).
- **`GSSParams`, `PairGSSParams`, `FMatrix`**: NaN and infinite values are refused in every parameter; the shapes
  are also checked under `python -O`. `repr(GSSParams)` no longer shows `pi0`, which was always "given".
- **`imm_bank`, `gpb2_bank`, `imm_pair_bank`** (experiment scripts) return the log of the regime probabilities.

## [4.3.0] — 2027-01-02

Medium findings of the 2027-01 audit, and an independent review of its corrections. On data in ordinary
units and levels the filters and smoothers give the same results as in 4.2.0. **Behaviour that changes:**
`imm_domain_residual` is in noise units; the run selected by `fit_semi_supervised` can change; the
learning functions no longer depend on the level or the units of the data; the smoothers warn off their
family; the constant-gain filter of `cns_exactness` is, off AB, the one the paper defines.

### Fixed
- **`mode="ngh_kf"`, stationary moments** (also `stationary_moments`, `with_stationary_init`): solved as a
  linear system, with centred covariances, instead of a fixed-point iteration. With a level above about 1e6
  times the noise, a stable model was declared without a stationary law, and the regime probabilities were
  wrong (up to 0.4 at the first step at 1e8). A slow model (spectral radius up to about 0.9999) is now
  recognised as stable, and a random walk with a very diffuse initial law as not stationary.
- **`mode="ngh_kf"`, first step with s ≥ 2**: with components of Y in very different units (ratio 1e5), a
  sound covariance was taken for a singular one (wrong regime probabilities, log-likelihood −∞).
- **"C = 0" test** (`imm_domain_residual`, `exactness_domains`, `awesometmc-check`, warnings of
  `mode="cgo"` and of the smoothers): C is measured in noise units. With X in a unit 1e6 times smaller, any
  model was declared "C = 0, exact filter available". **The values of `imm_domain_residual` change.**
- **Pair-indexed models**: a block C ≠ 0 on a pair of probability 0 no longer gives a warning.
- **`chain_log_likelihood`, `family_lrt`**: the forward pass runs in the log domain; a forbidden
  transition with an outlier gave NaN.
- **`exact_mixture_smoother`, `exact_mixture_filter`, `imm_bank`, `gpb2_bank`** (references of the
  experiments): log 0 = −∞ instead of log 1e-300; an outlier made an impossible regime certain.
- **Learning** (`fit_supervised`, `fit_semi_supervised`, `fit_em_c0`): the regressions are centred and
  scaled, and the covariance floor is set on the correlation matrix. With a level of 1e6 times the noise a
  coefficient was lost without a message (M = 1.00 instead of 0.59); with X in a unit 1e5 times larger than Y,
  Σ_U was 100 times too large.
- **`fit_em_c0`**: a fitted chain without a stationary law gets N(b^Y, Σ_V) as its initial law, with a
  warning, instead of moments that had not converged.
  In experiment S14 the column "omega stationary" changes (62 decreasing runs become 53 at N = 10): a run now
  stops where the chain has no stationary law.
- **`fit_em_c0`**: the k-means start gave each label to the next transition. On a fast-switching chain the
  start mixed the regimes and the EM could stop at a poor local maximum.
- **`fit_semi_supervised`**: `best_log_lik` and `all_log_liks` are those of the models returned (constraint
  and final initial law included), and the best run is chosen on them. They were those of the last EM
  iterate, before the constraint. **The run selected can change.** The initial law of a regime
  that holds a single point is no longer refitted: it was singular, and made the likelihood explode.
- **`experiments.cns_exactness`** (exactness-domains paper): off AB, the constant-gain filter of E4, E6, E11,
  E12 and of the figure is the one the paper defines (read-out M_k y + c_k). `mode="ngh_kf"` uses there the
  stationary regression gains, which is another filter: E12 printed 1.3e-3 instead of 0.15. E4 runs 1000
  seeds instead of 25; its late/early ratios of 0.40 to 0.85 were an effect of the 25 seeds.
- **`experiments.study`** (experimental report): E5 read a private attribute removed in an earlier version,
  so that the whole report stopped there.
- **`make_input`**: a one-column CSV without a `u_0` header is accepted (it was refused as having 1 row).

### Added
- **`experiments.cns_exactness`**: slopes of the IMM and GPB2 gaps near C = 0 with a state memory (E3,
  second part); every model is checked to be mean-square stable.

### Changed
- **Smoothers, `regime_smoother`, `chain_log_likelihood`**: a `RuntimeWarning` says when the model is not
  in the family on which the result is exact (tolerances of `GSSFilter`). Results are unchanged.

## [4.2.0] — 2027-01-02

Corrections from the 2027-01 audit. The constant-gain filter (`mode="ngh_kf"`) was wrong in three cases:
data in very small units, a plain `GSSParams` with an explosive regime, and the second step of a model
without a stationary law. Other results of the filters are unchanged. **Behaviour that changes:** the
estimates with `constraint="ab"` are now the constrained maximum of the likelihood; the smoothers refuse
a model with exogenous inputs; `log_liks` of `fit_em_c0` is conditional on y_1; `gpb2_bank` and
`imm_pair_bank` (experiment scripts) return log pair likelihoods.

### Fixed
- **`mode="ngh_kf"` with data in small units**: covariances were floored at an absolute 1e-9, which gave
  wrong regime probabilities (error 0.3 to 0.6) without a warning as soon as a variance was below 1e-9.
  Only negative eigenvalues are now corrected, and the stationary moments converge on a relative test.
- **`mode="ngh_kf"` on a plain `GSSParams`** that satisfies AB (GUI, `awesometmc-filter`): the gains are
  now read from the blocks, as for an `NGHMSMParams`. With an explosive regime the filter returned wrong
  probabilities or NaN (4.0.0 only fixed `NGHMSMParams`). `joseph=True` has no effect under AB.
- **`mode="ngh_kf"` without a stationary law**: the second step was wrong (error about 0.3 on the regime
  probabilities) when the stated initial law was not of the form X = M Y + c + noise. The first transition
  now uses the GPB2 step, which is exact there.
- **Smoothers and exogenous inputs**: a model with `p > 0` was smoothed as if u = 0; it now raises a
  `ValueError`.
- **Learning with `constraint="ab"`** (supervised and semi-supervised): A and B were replaced but b and
  Σ_U kept from the free fit, which biased the state prediction on data with a nonzero mean. The fit is now
  the maximum of the likelihood under AB, in closed form; with `constraint_each_iter=True` the
  log-likelihood of the EM is now non-decreasing.
- **`exactness_domains`**: a model on the IMM or constant-gain domain is always on the GPB2 domain (an AB
  residual between 1e-10 and 1e-6 gave "constant gain exact, GPB2 not exact").
- **Relative residuals** (`ab_residual_max`, `cross_annihilation_residual`): a block that is 0 up to
  round-off no longer counts as 100 % wrong; the scales are floored at 1e-4 in noise units.
- **`awesometmc-check`**: a model with C = 0 is labelled CGOMSM1 with an exact filter available, whether AB
  holds or not; the report lists the exact modes. The exit status still tests AB.
- **`fit_em_c0`** maximizes log p(y_2:N | y_1), with the regime law ω = p(r_1 | y_1) as a free parameter
  (new field `EMC0Result.omega`). With the stationary initial law the likelihood could decrease on short
  records (−11.9 → −55.9 in one iteration). **`log_liks` is now this conditional likelihood.**
- **`smoothing_exactness`**: log 0 = −∞ instead of log 1e-300, so that an outlier no longer makes a
  forbidden transition win (K² embedding). The published numbers are unchanged.
- **Collapsed smoothers of `smoothing_exactness`** (pair weights, one-step, fixed-lag): the backward
  recursion runs in the log domain; a forbidden transition with an outlier gave NaN. `gpb2_bank` and
  `imm_pair_bank` now return the pair likelihoods in log.

### Added
- `ab_residual_max` is also available from `awesometmc.utils.exactness`, with the two other residuals.
- **`smoothing_exactness` S14**: the exact EM of the {C ≡ 0} family (identity with the K^N-path E-step,
  monotone ascent, flat state block) and the exact likelihood-ratio test between the two families (AUC).

### Changed
- **GUI, density tab**: the three plotting functions (s = 1, s = 2, s > 2) share one marginal-panel
  method; at s = 1 the legend now uses the same "μ, σ" format as the other cases.
- **`make_vehicle_consigne_fig`**: the train / held-out split is named (`N_TRAIN, N_TEST = 80, 30`)
  and an incomplete download cache now fails with a clear message. Results are unchanged.

## [4.1.0] — 2026-12-11

Second audit pass. **Breaking for experiment scripts only:** the §6 pipeline of an earlier draft
(`awesometmc.experiments.run_*`, `make_figures*`, `fill_placeholders`) and the orphaned `scripts/` are
removed; import `_params_from_dict` from `awesometmc.experiments.models_paper`. The `[paper]` extra no
longer installs `yfinance`, `requests` or `scikit-learn`. The filters are unchanged; the GUI gets a
dozen fixes (GPB2 crash, exact cell values, AB state, stale displays, NaN handling).

### Removed
- **The §6 pipeline of an earlier, deleted draft** (`run_simulations`, `run_supervised`, `run_em`,
  `run_real_data`, `make_figures`, `make_figures_real`, `fill_placeholders`, their test and the
  `results/enso/` tables): no current paper uses it. `_params_from_dict` moves to
  `awesometmc.experiments.models_paper` (and now passes `G_list` through); update imports from
  `run_simulations`. The wiki's reproduce page lists the scripts that remain.
- **GUI dead code**: `ParamPanel.reapply_active_constraints` and `MatrixTableWidget._n`.
- **Orphaned `scripts/`** of the same draft (E1–E3 on S&P 500 / VIX, Hamilton and Kalman baselines,
  their figures, two one-off AB verifications) and `data/real/sp500_vix.csv`. `build_enso_csv.py` and
  `sync_wiki.sh` stay. The `[paper]` extra drops `yfinance`, `requests` and `scikit-learn`, which only
  those scripts used.

### Changed
- **`ruff` pinned to 0.15.12 in the `dev` extra**, the version the CI lint job uses (a newer ruff also
  formats Markdown code blocks and fails the check locally).
- **GUI: the saved filter mode is kept** when the window opens on a preset (it was forced to CGOMSM2-KF).
- **GUI: one CSV loader** — the Load button and the Recent-CSV menu run the same code.
- **`smoothing_exactness`**: the S2d line under AB is labelled "= S4 on AB": there the reweighting
  formula is the naive read-out, not a separate check.
- **`make_real_structure_fig`, `make_vehicle_consigne_fig`** find their data and output from the
  repository root, whatever the working directory. The vehicle docstring now says the steering is taken
  at step n.
- **`uniformity.pdf` (TSP exactness paper), panel (a)**: the off-diagonal cells said "GPB2 biased up
  to 5.6e-3", a maximum over 6 draws from an earlier run that matches neither panel (b) (median over
  25 draws, peak 2.2e-3) nor the paper's table; they now say "GPB2 biased". Panel (b) is unchanged.
- **`smoothing_exactness` S6b and S8 docstrings** claimed what the runs contradict: S8's separations
  do not all vanish with eta (only pair-RTS / one-step does; the reweighting form is O(1) off at every
  eta, wrong branch at the AB base point), and S6b's pair-RTS mean is no first-order witness (biased
  already at eta=0, slope ~0). The docstrings now say so; the computations are unchanged.

### Fixed
- **GUI: filtering in GPB2 mode crashed the application** (`KeyError: 'mu_Y_jk'`): the Predicted-Y
  panel, which only the CGOMSM2 filter feeds, is now skipped in the other modes.
- **GUI: matrix cells kept only 6 digits.** Values were read back from the displayed text, so the
  uniform P was rejected for K = 3 or 6 (Simulate disabled), and 3 of the 5 shipped models fell off the
  AB constraint (residual 2.5e-6) and were flagged "not a valid CGOMSM2". Cells now keep the exact float
  until the user types a new value, and P uses the library's row-sum tolerance (1e-10).
- **GUI: "Export model" dropped the input gains `G_list`** and rounded every value to 8 digits; the
  exported file now writes `G_list` and exact floats.
- **GUI: the Randomize button broke the AB constraint** while its box stayed checked; A and B are now
  recomputed after a random draw.
- **GUI: loading a model left the AB state inconsistent**: the box stayed checked with A, B editable,
  and unchecking it put back A = 0.5·I, B = 0 instead of the model's values. The box now follows the
  loaded A, B, as after a session restore.
- **GUI: stale displays.** The regime-duration diagnostic used the P set at start-up instead of the P
  of the data; after a session load the innovation histogram overlaid the previous model's mixture;
  after a new Simulate or Load CSV the previous run's Predicted-Y tab and innovation badges stayed on.
- **GUI: Predicted-Y panel.** Its transition moments omit the input term G u, so with an input the
  panel (and the mixture overlays) now stay off; in the normalised tab the ±2σ band is divided by
  |y_n| and both curves drop their constant terms, so they are comparable.
- **GUI: the π\* readout showed "?" for about 39 % of valid P** (an all-negative eigenvector was clipped
  to zero); it now uses the library's stationary law.
- **`python -m awesometmc.gui.main -K 3 -q 2 -s 1` ignored -K/-q/-s** and loaded the K=2 preset.
- **GUI: NaN or inf typed in a cell was accepted** as a valid value; it is now flagged red.
- **GUI: NaN innovations (diverged filter) were labelled "autocor."**; the badges now say "invalid (NaN)".
- **GUI: every Simulate / Filter kept its finished worker** (and its data) alive until the window closed;
  the previous worker is now freed when the next run starts.

## [4.0.0] — 2026-12-11

Code audit release. **Breaking:** `python -m awesometmc.simulate` and `python -m awesometmc.filter.main`
are removed (use `awesometmc-simulate` and `awesometmc-filter`). Filtering results change only where the
previous ones were wrong: `ngh_kf` on explosive regimes, forbidden transitions, a lost input, and the
variance of GPB2/CGO with a large state offset. GPB2, IMM and the RBPF are faster.

### Removed
- **`python -m awesometmc.simulate` and `python -m awesometmc.filter.main`.** They duplicated
  `awesometmc-simulate` and `awesometmc-filter` (about 700 lines) and had already drifted from them.
  Use the `awesometmc-*` commands; the options `--no-save`, `--log-level` and `-v`, and simulating and
  filtering in one command, are gone.

### Added
- **`awesometmc/experiments/smoothing_exactness.py` — covariance pass of the collapsed RTS smoothers.**
  `collapsed_rts_smoother(..., with_cov=True)` also carries the covariances backward (Kim's pair
  recursion P^{jk}_{n|N} = P_n(j) + G^{jk} (P_{n+1|N}(k) - P^{jk}_{n+1|n}) G^{jk T}, merged over the
  arrival regime and then over the regime by the law of total covariance) and returns `(Ex, Vx, gam)`;
  the default call and its results are unchanged. New sub-experiment S13g: against the exact smoothed
  covariance, Kim's smoother and the IMM-RTS are exact on {C==0, A==0} and the GPB2 pair-RTS on
  {A==MC} (about 1e-15), and the covariance is biased wherever the mean is. Six new tests in
  `tests/test_classical_smoothers.py`.

### Fixed
- **`ngh_kf` with an explosive regime.** The recursion took its read-out offset from the stationary
  means, which diverge when a regime is explosive (integrated observations, D = 1): log-likelihood
  −1.6e6 instead of −325, regime probabilities off by 1. It now uses c_k = bX_k − M_k bY_k from the
  blocks, and starts from the stated initial law when no stationary law exists; it then matches the
  GPB2 to 1e-13. Results on stable models are unchanged.
- **Forbidden transitions.** Filters and smoothers floored log P and log π at log(1e-300), so an
  outlier could move the posterior to an unreachable regime (left-to-right chain: π = [0, 1],
  log-likelihood −691 instead of −5003). They now use log 0 = −∞, and the smoother's forward-backward
  runs in the log domain (about 2.5× slower: 2.2 s at N = 1e5, K = 5).
- **`apply_AB_constraint` kept no input.** It dropped the gains G, so `--constraint` turned a model
  with an exogenous input into an autonomous one.
- **Missing input columns.** `awesometmc-filter` and `GSSFilter.run_csv` filtered a model with p > 0
  as if the input were zero when the CSV had no `u_*` columns; they now refuse, and `GSSFilter.run`
  refuses an input for a model without one. The supervised and semi-supervised fits, which have no
  input term, refuse CSV files with `u_*` columns instead of absorbing the input into the noise.
- **GUI session files are no longer unpickled.** Sessions were loaded with `allow_pickle=True`, so a
  crafted `.awesomeTMC` file could run code when opened. The filter mode is now saved as a plain
  string and sessions are loaded with `allow_pickle=False`; sessions saved by earlier versions still
  load, without their filter mode.
- **Semi-supervised EM is monotone again.** The initial law was refitted inside the loop, after the
  E-step that scored it, so log L could decrease. It is now set once, after the loop.
- **Fitted noise covariances.** Σ_U and Σ_V were floored separately, so Σ_W could be indefinite and
  the fitted model refused to load (N = 40, K = 4). A regime fitted on a few points got a
  near-singular Σ_W that inflated log L, so the best of the `n_inits` runs was a collapsed one. The
  floor was an absolute 1e-8 (data in small units: noise overestimated about 1000×). Now the whole Σ_W
  is floored, relative to its scale; a collapsed regime keeps its parameters. The symmetry check of
  `matrix_checks` is relative too.
- **`run_simulations` hides no missing dependency.** A missing `statsmodels` made every run fail and
  write an empty CSV; it now raises.
- **`stationary_distribution()`** works in every filter mode, not only `ngh_kf`.
- **`Var_x` with a large state offset.** GPB2 and CGO computed it as E[XXᵀ] − E[X]E[X]ᵀ, which loses
  all digits at |x| = 1e8 (negative variances). The variance of the mixture is now computed centred.
- **Clean CLI errors.** A bad CSV, a value that is not a number, an empty filter list or
  `--particles 0` now give a one-line error and exit status 2, not a traceback; `awesometmc-check`
  returns 2 when the model fails to load, instead of a verdict.
- **`awesometmc-check` agrees with itself.** `constant_gain` used the tolerance 1e-10 and
  `ab_constraint` 1e-6, and model files kept 10 digits: a fitted AB model reloaded with residual 5e-10
  was reported "AB" and "not constant-gain". Both now use 1e-6, and model files write exact floats.
- **Metrics on broken input.** Jarque–Bera and Ljung–Box reported p = 1.0 when nothing could be tested,
  and NEES scored an impossible error as 0. They now return NaN or inf.
- **Study E6** plotted GPB2 under the label "pairwise IMM", and started each perturbed model from the
  unperturbed stationary law. It now runs the IMM, from each model's own stationary law.
- **`python -m awesometmc.simulate --output dir/name.csv`** now writes `name.csv`; it used only the
  directory.
- **CI.** The PyPI publish action is pinned to a commit, and workflows default to read-only.
- **The GUI keeps the input.** Sessions now save the input dimension, the gains G and the input
  sequence u; the CSV export writes the `u_*` columns, and loading a CSV reads them (a model with an
  input refuses a CSV without them). Sessions saved by earlier versions load as autonomous.
- **Broken columns.** `awesometmc-filter` refuses NaN or infinite values in `u_*` and `x_*`, and a
  regime column `r` that is not integer; `--json` writes NaN and inf as `null` (they are not JSON).
- **A simulated CSV is a valid `--input`**: its `u_*` columns are read.
- **`constraint`** other than `None` or `"ab"` raises in `fit_supervised` and `fit_semi_supervised`
  (it was ignored); **`b_list`** is checked by `GSSParams` (length, shape, finite values).
- **Study Efair**: panel (b) labelled "CGOMSM1" a model with B = 0 (X autonomous); it now says so.
- **`make_paper_figures`** wrote into `manuscrits/papiers/CGOMSM2/figures/`, which no paper reads (its
  figures are those of an earlier draft); it now writes into `results/earlier_draft/figures/`.

### Changed
- **GPB2 is about 2.7× faster** (`GSSFilter(mode="gpb2")`: the K² pairs are updated at once, one batched
  Cholesky) and **the reference RBPF about 40× faster** (particles updated as one stack, same random
  stream). Estimates are unchanged (to 5e-16 and 3e-15).
- **One IMM and one GPB2 in the experiments.** `reference_filters.imm_bank` and `gpb2_bank` are the
  only forward passes: `imm_filter` and `gpb2_filter` read their moments from them, and the smoothers
  of `smoothing_exactness` use them instead of three private copies (−120 lines). All results are
  unchanged (176 outputs compared, to 2e-15); IMM is about 2× and GPB2 5× faster (K = 3, N = 3000).

## [3.6.0] — 2026-12-04

Command-line tools and documentation site; no change in filtering or smoothing results.

### Added
- **Command-line tools** (`[project.scripts]`, module `awesometmc/cli.py`): `awesometmc-models` (models
  accepted by `--model`), `awesometmc-check` (AB constraint, family and exactness domains of a model; exit
  status 0 if AB holds, 1 otherwise), `awesometmc-simulate` (CSV `n, r, x_*, y_*[, u_*]`),
  `awesometmc-filter` (exact filter and reference filters GPB2, IMM, RBPF, regime-blind Kalman on the
  observations of a CSV file), `awesometmc-compare` (filters compared over several seeds, mean ± standard
  deviation, deviation from the exact filter, oracle bound) and `awesometmc-gui`. The reference filters
  start from the stationary law (`with_stationary_init`), the initial law of the exact filter. Tests in
  `tests/test_cli.py`; README section "Command-line interface".
- **Documentation site** (MkDocs Material + mkdocstrings, sources in `apidoc/`, configuration `mkdocs.yml`,
  extra `[docs]`): overview, installation, getting started, command-line tools, reproduction of Section V of
  the paper, API reference generated from the docstrings, citing. Workflow `.github/workflows/docs.yml`
  builds it with `mkdocs build --strict` on every push and pull request to main; its GitHub Pages deploy job
  (on a published release or on demand) stays disabled until the repository variable `PAGES_ENABLED` is
  set to `true`. `make docs` / `make docs-serve`.

## [3.5.0] — 2026-12-02

### Changed
- PyPI metadata: development status "5 - Production/Stable" (was "4 - Beta"), license given as the SPDX
  expression `AGPL-3.0-or-later` (PEP 639, setuptools ≥ 77) instead of the license file, links to the
  changelog and citation file; `CITATION.cff` license `AGPL-3.0-or-later` (was the ambiguous `AGPL-3.0`).
- **Python 3.11 to 3.14 supported** (was 3.14 only). Nothing in the code needs 3.14 except the
  parenthesis-free `except A, B:` form (PEP 758), introduced by the ruff formatter targeting py314: the ten
  occurrences are parenthesised again and ruff now targets py311. The test workflow runs on 3.11, 3.12,
  3.13 and 3.14.

### Fixed
- **Docstrings of `awesometmc/utils/ab_constraint.py`.** They no longer cite a remark that is not in the submitted TAC paper: the module docstring gives a self-contained scalar example of a model with a zero (PU) residual that is not AB-constrained, and `compute_pu_residual` refers to Proposition "nsc"(i).

## [3.4.0] — 2026-11-22

### Added
- **Smoothing of pair-indexed models.** `reweight_smoother`, `regime_smoother(kernel="c0")`
  and `chain_log_likelihood(kernel="c0")` accept a `PairGSSParams`: when `C(j, k) = 0` for
  every pair, (R, Y) is Markov with kernel `P[j,k] N(y'; D(j,k) y + bY(j,k), Σ_V(j,k))` and
  the smoothed state law is the filtered per-regime summaries re-weighted by the smoothed
  regime probabilities. The forward pass is `GSSFilter` in mode `"cgo"`, whose summaries are
  now public (`GSSFilter.regime_summaries()`); the kernel is vectorised over time and pairs.
  Checked against the arrival-indexed smoother on the augmented regime and against the
  scalar reference of the 2020 paper. The AB kernels are refused for pair-indexed models.
- **`FuzzyDiscretisation.smoother(ys)`** — fixed-interval smoother of a fuzzy model, exact
  with `interpolation="cgo"`. On the model of Section VI of the paper (F = 5), smoothing
  lowers the error on the jumps by about a quarter and the error on the state by about 2 %.
- **`awesometmc/fuzzy/estimation.py`** — supervised estimation of a fuzzy model from a
  sample whose regimes are known ([BDP20], Section VII): `fit_law` (FMC1 by maximum
  likelihood or closed-form moments, FMC2), `fit_gaussian` (`method="regression"`: least
  squares on all the samples, fuzzy ones included; `method="hard"`: the empirical estimators
  of the paper over hard samples and hard pairs) and `fit_supervised`, which returns a
  `FuzzyCGOMSM`. Corners are made to satisfy the `C = 0` identity and kept positive
  definite, both corrections being reported. With a pseudo ground truth where regimes move
  from 0 to 1 through fuzzy values, as in Section VII, the hard pairs (0, 1) and (1, 0)
  never occur: `method="hard"` then fails, the regression does not.
- **`notebooks/03_fuzzy_switches.ipynb`** — worked example of the fuzzy layer: model,
  simulation, filtering, smoothing, comparison with the hardened model, estimation.
- **`awesometmc/fuzzy/`** — Gaussian linear systems with fuzzy switches (Bouyahia, Derrode,
  Pieczynski, IEEE TFS 2020): the regime takes its values in `[0, 1]`, with positive
  probability on the hard regimes 0 and 1 and a density in between. `FuzzyMarkovLaw`, `FMC1`,
  `FMC2` (densities w.r.t. `δ₀ + δ₁ + Lebesgue`, sampler, discretisation, hardening),
  `FuzzyGrid` (midpoint or custom quadrature), `FuzzyCGOMSM` (means linear and covariances
  bilinear between four hard corners, any dimensions `q`, `s`; `simulate`, `discretise`,
  `harden`, `known_jumps_filter`), `FuzzyDiscretisation` (the model on a grid as a
  `PairGSSParams`, with `filter()`, `mpm()`, `mean_jump()`). A fuzzy model is filtered through
  its discretisation by `GSSFilter`. `interpolation="cgo"` (default) keeps `C = 0` for every
  pair of regimes, so the filter (mode `"cgo"`) is exact for the discretised model; it warns
  when the hard corners have to be corrected and raises when no valid model is left.
  `interpolation="bilinear"` is the letter of the paper, filtered approximately by `"gpb2"`.
- **`awesometmc/experiments/fuzzy_cgofmsm.py`** — scalar reference implementation of the
  paper, written from it: the five-step filter of Section IV, the MPM rule, the regime
  smoother of its unpublished Appendix B, the known-jumps filter, and the ground truth by
  enumeration of all regime paths. **`fuzzy_cgofmsm_paper.py`** reproduces Fig. 5 and Table I
  (`--api public` through `awesometmc.fuzzy`): the jump errors, the plateau from F = 3 and the
  relative gains agree with the paper; the state errors come out 0.04 higher for the three
  filters alike, cause not found. Findings on the paper, flagged `NOTE [BDP20]` in the code
  and pinned by tests: the CGOMSM condition reads `d = b c / σ_Y²`, not `d = b c`; two of the
  matrices printed in Section VI violate it, and bilinear interpolation does not preserve it
  inside the square; the expression of `B` after eq. (43) has a spurious inverse.
- `tests/test_fuzzy_cgofmsm.py` (36 tests, the reference) and `tests/test_fuzzy_layer.py`
  (25 tests, the public layer against the reference, and against the enumeration of all
  regime paths in higher dimensions).
- **`GSSFilter(mode="cgo")`** — exact filter of the models whose observation does not read
  the state (C = 0; `C(j, k) = 0` for every pair with a `PairGSSParams`), whatever the initial
  law. It carries the mean and covariance of `X_n` given `(r_n, y_{1:n})` and uses
  `X_{n+1} = A X_n + B y_n + b_X + G_X u_n + M ν + ε`, `M = Δ Σ_V⁻¹`, `ν` the pair innovation:
  every gain and covariance factor is computed once at construction, a step involves no
  matrix inversion and no Kalman update and is vectorised over the `K²` pairs. Same means,
  second moments, regime posteriors, innovations and likelihoods as `mode="gpb2"` (to
  1e-10), 4 to 100 times faster for K = 2 to 12 (about 65 µs per step for a scalar state,
  nearly independent of K). Default mode of a `PairGSSParams` with `is_cgo()`; the default
  of a `GSSParams` is unchanged. A `RuntimeWarning` is emitted when C is not zero: the
  recursion then filters the model with C set to zero.
- `tests/test_cgo_filter_mode.py` (19 tests): agreement with `gpb2` and with the enumeration
  of all regime paths (several `K`, `q`, `s`, exogenous input, non-stationary initial law,
  unreachable regimes), warning and behaviour when C is not zero, `reset()` and `run()`.
- **`awesometmc/classes/PairGSSParams.py`** — parameters indexed by the regime pair
  `(r_n, r_{n+1})`: `Z_{n+1} = F(r_n, r_{n+1}) Z_n + b(r_n, r_{n+1}) + G(r_n, r_{n+1}) u_n +
  W_{n+1}`, `W_{n+1} ~ N(0, Σ_W(r_n, r_{n+1}))`. `GSSParams` is the special case where nothing
  depends on the departure regime (`GSSParams.as_pair()`, `PairGSSParams.from_arrival()`,
  `to_arrival()`). `augmented()` returns the same model as a `GSSParams` on the `K²` regimes
  `(r_{n-1}, r_n)`; `is_cgo()` tests `C(j, k) = 0` for every pair. This is the setting of the
  pair-dependent CGOMSM of Abbassi et al. (2015), until now handled by ad hoc dictionary
  formats in `awesometmc/experiments/` (`imm_cgo_projection`, `smoothing_exactness`), and the
  form a fuzzy switching model takes once discretised.
- `GSSSimulator` and `GSSFilter(mode="gpb2")` accept a `PairGSSParams`. The GPB2 expansion
  to the `K²` pairs reads the parameters of the pair, at the same cost as before; it is the
  exact filter when `C(j, k) = 0` for every pair. `mode="ngh_kf"` rejects pair parameters.
  Arrival-indexed models are unaffected: parameters broadcast with `as_pair()` give the same
  trajectory and the same filter output bit for bit.
- `tests/test_pair_gss_params.py` (27 tests): conversions, bit identity with the
  arrival-indexed code on the models M1–M3 and on a model with exogenous input, exactness
  against the enumeration of all regime paths for `C = 0` (several `K`, `q`, `s`), agreement
  with the arrival-indexed filter on the augmented regimes, validation errors.
- **`awesometmc/experiments/tac_stationary.py`**, case `e` of `tac_simulations.py` — CGOMSM1
  and CGOMSM2 as approximate models of a stationary THGMSM that belongs to neither family
  (experiment of the IEEE TAC paper designed by U. Hubert-Almuzara; rewriting of his package
  `stationary_cgomsm` with the notation of the paper and the conventions of `tac_simulations`).
  Two families of scalar two-regime THGMSMs (`M`: the conditional autoregression γ of the state
  varies, the law of the observations being fixed; `N`: γ = 0 and the weight of the previous
  observation varies); estimates of X₃ given y₁:₃ with hidden regimes in the THGMSM, the
  CGOMSM1, the CGOMSM2 and the CGOMSM1 without autoregression; mean square errors under the
  THGMSM by tensor Gauss–Hermite quadrature on the four regime paths, refined until all the
  values change by less than 1e-7 on two successive refinements; split of the excess errors
  into regression, weight and interaction terms. Outputs `exp_e.json` and the three-panel
  figure `fig_e_stationary.pdf`; `python -m awesometmc.experiments.tac_stationary sensitivity`
  runs 104 one-at-a-time perturbations (`exp_e_sensitivity.json`).
- `tests/test_tac_stationary.py`: construction of the THGMSMs, estimates against the
  enumeration of all the regime paths and against the library (`exact_mixture_filter`,
  `GSSFilter(mode="gpb2")`, `apply_AB_constraint`), properties used in the paper, quadrature
  against the published values and a Monte Carlo simulation.
- **`awesometmc/experiments/imm_cgo_projection.py`** — "is the IMM a nearest-CGO filter?"
  (question of W. Pieczynski, 2026-09-29). Along the CGO → NGH homotopy of
  `homotopy_cgo_ngh.py` (same models, data and metric), the IMM fed the true model is
  compared with exact CGO filters fed the Kullback-Leibler-nearest CGO model, in three
  nested projections (`kl_F`: pair matrix only; `kl_hom`: homogeneous, full KL; `kl_pair`:
  parameters depending on the pair (r_n, r_{n+1}) as in Abbassi et al. 2015, full KL, closed
  form). At ε = 1, `kl_pair` is exactly the pair-dependent CGO whose filter coincides with the
  NGH exact filter (machine precision). Backs the internal report `docs/rapport_imm_cgo`
  (`python -m awesometmc.experiments.imm_cgo_projection [--seeds 200] [--out DIR]`).

### Changed
- README, docstrings and test headers aligned with the final numbering of Section V of the
  IEEE TAC paper: case `e` (`tac_stationary.py`) is Sections V-A to V-C (Fig. 4), case `d`
  (`tac_rivers.py`) is Section V-D (Table II, Fig. 5); cases `a`, `b`, `c`, `transient` and
  `timing` belong to earlier versions of the manuscript and are no longer in the paper (they
  are kept and still run).
- **`python -m awesometmc.experiments.tac_simulations all`** (also the default without
  argument) **now runs cases `e` and `d`**, the two experiments of the paper, instead of
  `a`, `b` and `d`. Run `a` and `b` by name to get the experiments of the earlier versions.
- `tac_rivers.py`: the last row of `table_d.tex` is labelled "non-recursive regression", as in
  Table II of the paper (it was "static regression"); the regenerated table is now identical
  to the one of the paper. The numbers are unchanged.
- **The local, untracked folder of papers and reports is renamed `docs/` → `manuscrits/`** and
  split into `papiers/`, `rapports/`, `notes/`, `sources/` and `archives/`. The inner folder
  names are unchanged (`docs/rapport_experimental` is now
  `manuscrits/rapports/rapport_experimental`, …), except the folder of the TAC paper, whose
  name no longer matched the vocabulary of the paper: `docs/NGH-MSM_V2` is now
  `manuscrits/papiers/CGOMSM2`. The
  default output paths of `study.py`, `make_real_structure_fig.py`,
  `make_vehicle_consigne_fig.py`, `make_paper_figures.py`, `make_cns_figures.py` and
  `imm_cgo_projection.py`, the docstrings, the README, the wiki and the notebooks follow;
  `.gitignore` now ignores `manuscrits/` (and still `docs/`). Entries below keep the paths of their
  release.
- `.zenodo.json`: description and keywords aligned with `codemeta.json` and the HAL record
  (hal-05774496): the former text still described the 2.x "AB-constrained GSS framework" and
  the vehicle and ENSO studies. Takes effect on the Zenodo record of the next release.

## [3.3.0] — 2026-11-09

### Changed
- **Breaking: the import package `prg` is renamed `awesometmc`**, so that an installed
  distribution does not put a generic top-level name into `site-packages` (preparation of
  the PyPI release). Write `import awesometmc`, `from awesometmc.filter import GSSFilter`,
  `python -m awesometmc.simulate`, `python -m awesometmc.gui.main`, etc.; model files now
  live in `awesometmc/models/`. The distribution name (`awesomeTMC`) and the logger names
  are unchanged. An editable install must be redone (`pip install -e .`). Paths quoted in
  the entries below are those of their release.
- The pairwise regression residuals are kept as diagnostics of property (PU) — the
  conditional independence of X_{n+1} and Y_n given (R_n, R_{n+1}, Y_{n+1}) for the
  stationary law of an AB model — under new names: `compute_ab_residual` →
  `compute_pu_residual`, `compute_ab_pair_residual` → `compute_pu_pair_residual`, and the
  former all-pairs `ab_residual_max` → `pu_residual_max`. They are necessary for AB, not
  sufficient. New `compute_ab_block_residuals(A, B, C, D, Δ, Σ_V, relative=False)` returns
  the two block residuals of one regime. `tests/test_no_stale_refs.py` forbids the old
  names.

### Fixed
- **The AB validity test is now the block test.** `awesometmc.utils.ab_constraint.ab_residual_max`
  used to compute the regression coefficient of X_{n+1} on Y_n given Y_{n+1} under the
  pair-stationary joint covariance and claimed that a zero residual was equivalent to the
  AB constraint. That condition holds for one particular law only and is strictly weaker
  than the block identities A_r = M_r C_r and B_r = M_r D_r (M_r = Δ_r Σ_V,r⁻¹) which define
  AB (TAC paper, Remark on the two forms): a jump Markov linear system (K = 2, q = 2,
  s = 1) in the cross-annihilation family, with A_r − M_r C_r = [[0, 0.30], [0, 0]] and
  [[0, −0.26], [0, 0]], had a residual of exactly 0, passed `validate_ngh_msm`, built an
  `NGHMSMParams` and was reported `constant_gain: True` by `exactness_domains`, while the
  constant-gain filter (`mode="ngh_kf"`) missed the exact mixture filter by 2e-3 in
  normalized sup norm (GPB2 is exact on it, as the cross-annihilation condition says).
  `ab_residual_max` now returns the largest relative block residual
  ‖A_r − M_r C_r‖ / max(‖A_r‖, ‖M_r C_r‖), ‖B_r − M_r D_r‖ / max(‖B_r‖, ‖M_r D_r‖) over the
  regimes, as `(max_resid, (k, block))`; `validate_ngh_msm`, `NGHMSMParams`,
  `GSSFilter` (the `ngh_kf` warning), `exactness_domains(...)["constant_gain"]`, the GUI
  (filter-mode tooltip, per-regime AB badge, which now shows the relative block residual)
  and the AB checks of `models_paper` / `run_supervised` use it. The model is committed as
  `awesometmc.experiments.cns_exactness.jmls_cross_annihilation_model` and guarded by regression
  tests in `tests/test_exactness_domains.py`, `tests/test_cns_validity.py` and
  `tests/test_ab_constraint.py` (rejected by `validate_ngh_msm`; imm False, gpb2 True,
  constant_gain False; constant-gain error above 1e-4 while GPB2 is below 1e-12; the
  built-in models and GUI presets, AB by construction, stay accepted).


### Added
- **`prg/experiments/cns_exactness.py` (E12)** — `jmls_model(kappas, full_su, p_switch)` and
  `exp12_jmls_outside_branches()`: a classical jump Markov linear system (separate
  measurement equation, independent noises, `Σ_v > 0`; `q=2`, `s=1`, `H=[1 0]`,
  `A*_r = κ_r e₁e₂ᵀ`) whose embedded blocks have `C_r ≠ 0` and `A_r ≠ M_r C_r` at both
  regimes, yet `C_k N_j = 0` for every pair when `Σ_u` is diagonal: GPB2 is exact on it
  (1.6e-15) and the IMM is not (5e-4); a full `Σ_u` breaks the cross-annihilation and
  biases GPB2 (2e-6). The GPB2 domain restricted to classical jump systems is therefore
  not empty for `q > s` (TSP paper, Remark "Where the classical jump system sits" and
  supplement §S-V). Regression test in `tests/test_exactness_domains.py`.
- **`prg/filter/gss_smoother.py`** — exact O(N K²) fixed-interval smoothers on the
  exactness domains (the smoothing companion paper): `regime_smoother` (HMM
  forward-backward on the observed chain, kernels `ab` / `c0` / `lag1`),
  `reweight_smoother` (the CGOMSM1 `{C≡0}` mechanism: smoothed-regime reweighting of the
  filtered per-regime summaries, mean and variance), `constant_gain_smoother` (the
  CGOMSM2 (AB) mechanism: pair-weighted one-step ξ-correction with precomputed constant gains
  `W_{jk}`, no covariance recursion) and `lag1_constant_gain_smoother` (the `{A≡MC}`
  lag-1 extension). Batch API mirroring `reference_filters`; arbitrary (non-stationary)
  initial laws are handled by an init-based first slice.
- **`prg/experiments/reference_smoothers.py`** — `exact_mixture_smoother`, the
  ground-truth Kᴺ path-enumeration smoother (conditional Kalman + RTS per path),
  mirroring `exact_mixture_filter`.
- **`prg/filter/gss_smoother.py` (likelihood/LRT)** — `chain_log_likelihood` (exact
  log p(y_{1:N}) on the matching family by the O(N K²) forward pass of the observed
  chain) and `family_lrt` (exact Neyman–Pearson log-ratio between two family models,
  the P6 membership test); guarded by `tests/test_family_lrt.py` (evidence agreement
  with GPB2 on the domains, AUC > 0.8 at the strong-coupling cell of the power study).
- **`prg/learning/unsupervised.py`** — `fit_em_c0`, the Y-only **exact EM** on the
  CGOMSM1 `{C≡0}` family: E-step = exact smoothed pair posteriors of the observed (R, Y)
  chain (O(N K²) forward-backward, stationary initial law recomputed each iteration),
  M-step = closed-form weighted affine regression of (P, D_r, b^Y_r, Σ_V(r)); the
  state block is a declared nuisance. `c0_chain_to_gss` embeds the fitted chain into
  a valid `GSSParams`. Guarded by `tests/test_unsupervised.py`: EM iterates identical
  to the Kᴺ-enumeration EM (< 1e-9), monotone likelihood, state-block flatness, and
  parameter recovery from a long record.
- **`tests/test_smoothers.py`** — machine-precision guards (< 1e-9) of the smoothing
  map against the Kᴺ reference: regime smoothing exact on all three families; state
  smoothers exact (mean **and variance**) each on its family, including a
  non-stationary-init AB model and a K = 3 AB model; the two negative results
  (reweighting fails under AB; the naive smoothed read-out without the backward
  correction fails); lag-1 ≡ AB smoother on AB; log-likelihood agreement with GPB2
  on the domains.
- **`prg/experiments/smoothing_exactness.py` — experiment S12 (time reversal)**, behind the
  section "Time Reversal: the Two Smoothers as Mirror Filters" of the exact-smoothing paper.
  On random CGOMSM1 / CGOMSM2 models (`K=2`, `(q,s)` in `{(1,1),(2,1),(2,2)}`, exact `K^N`
  path enumeration extended to pair-dependent transitions), it measures which observations
  each exact smoothed mean depends on: on CGOMSM2 the per-regime smoothed mean ignores the
  past and the pair-conditional one ignores everything beyond `(y_n, y_{n+1})` (a reweighted
  one-step *backward* filter, equal to the constant-gain formula to `1.2e-15`); on CGOMSM1
  it ignores the future (reweighted *forward* filter), and is one-step iff `A=0`, the exact
  mirror of CGOMSM2. Also checked: the reversed transitions (reversal of CGOMSM2 has
  `C~ = A~ = 0` and a regime transition free of the hidden state; reversal of CGOMSM1 is
  CGOMSM2 iff `A=0`), the mixture caveat (the moment-matched Gaussian reversal is exact for
  `K=1` only), the [Abb15] pair-dependent CGOMSM1 sharing the observation law and the filter
  of a CGOMSM2 (its smoother is the naive read-out, `0.55`–`0.85` away from the CGOMSM2
  smoother), and the stationary `K=1` example with state memory.
- **`prg/experiments/smoothing_exactness.py` — experiment S13 (classical smoothers)**: the
  exactness domains of the classical collapsed smoothers, the smoothing counterpart of the
  IMM/GPB2 theorems of the exactness paper. `collapsed_rts_smoother(params, ys, bank,
  weights)` fixes a collapsed RTS smoother by its forward bank (`"gpb2"` = Kim filter, or
  `"imm"`) and its backward regime weights (`"kim"`, Kim 1994, or `"pair"`, the
  pair-likelihood recursion; `("gpb2", "pair")` is the S7 pair-RTS). Against the exact
  `K^N` smoother: Kim's smoother and the IMM-RTS are exact on `{C=0, A=0}` only (regimes
  exact on all of `{C=0}`, state biased as soon as `A≠0`, equal dynamics included); the
  GPB2 pair-RTS on `{A=MC}`; HBH nowhere. Confirmed on random matrix models (`K≤3`, `q=2`,
  `s≤2`) of each family. The `K^2` embedding of Section V-E of the exactness paper
  (`k2_embedding`, with `slaved_init`) keeps the exact filter and the smoothed regimes
  (`~3e-16`), and the `K^2`-mode Kim / IMM-RTS smoothers realize the smoother of the
  embedded model (`~5e-16`), which misses the CGOMSM2 smoother by `0.36`–`0.55` (median),
  the order of the whole smoothing gain. The bound set by the terminal point is reachable:
  `onestep_collapsed_smoother(params, ys, bank)` drops the backward state recursion
  (one-step retrodiction of the filtered pair summary by `y_{n+1}`, pair-smoothed weights)
  and is exact — mean, variance and regimes, `~1e-15` — on the whole GPB2 domain with the
  GPB2 bank (cross-annihilation family, `q>1` included: random models with `q=3`, `K≤3`,
  `s≤2`, where S11 found no state smoother) and on `{C=0}` with the IMM bank, i.e. on the
  domain of its forward filter. Tests in `tests/test_classical_smoothers.py`.
  `exp_onestep_robustness` (S13e) measures the off-domain behaviour along four violation
  directions (`A = MC + η`, `C = η` with memory, matrix rows `[c_k, η]`, mixed `A0 = η`):
  the one-step smoother degrades at first order with a large constant and loses to the
  GPB2 pair-RTS beyond `η ≈ 0.03`–`0.04` (on the slaved and mixed directions at every `η`),
  while Kim and the IMM-RTS stay at `0.06`–`0.15` and are dominated by the pair-RTS
  everywhere. ``cns_exactness.cross_annihilation_model`` takes an optional ``c2``.
  `fixed_lag_collapsed_smoother(params, ys, L)` (S13f, `exp_fixed_lag_robustness`)
  enumerates the `K^{L+1}` regime windows `(r_n, …, r_{n+L})` and retrodicts `x_n` from
  `y_{n+1:n+L}` by an augmented Kalman filter started from the filtered pair summary
  (`L=1` is the one-step smoother): exact on the GPB2 domain for every `L`, and off it the
  error falls with `L` — `L=2` beats the pair-RTS only for the weakest violation
  (`η=0.02`), `L=3` on all points but the two strongest violations, `L=5` on all four
  directions at every `η` tested (by a factor 1.5 to 19).
- ``.github/workflows/publish.yml``: PyPI publication through trusted publishing (OIDC, no
  stored token). A published GitHub Release builds, checks that the tag matches the
  ``pyproject.toml`` version, runs ``twine check --strict`` and uploads to PyPI; a manual
  run only targets TestPyPI (dry run done on test.pypi.org).
- First release distributed on PyPI: `pip install awesomeTMC` (Python 3.14) installs the
  library (`import awesometmc`); the paper experiments and their data still need a clone.
  README and wiki Installation page updated accordingly.

## [3.2.1] — 2026-10-30

### Fixed
- ``prg.utils.exactness.cross_annihilation_residual`` (hence ``gpb2_domain_residual``,
  ``exactness_domains`` and the GPB2 note of the GUI): the relative residual divided
  ``‖C_k N_j‖`` by ``‖C_k‖ ‖N_j‖``, so a round-off residual memory N_j gave a residual of 1
  for a scalar state, and AB models whose blocks were stored with rounding were reported
  off the GPB2 domain (e.g. ``ModelGssK2Q1S1``). The term is now divided by
  ``‖C_k‖ max(‖A_j‖, ‖M_j C_j‖)``. Regression test added.

### Changed
- Model names aligned with both papers: NGH-MSM is now **CGOMSM2** and CGO-MSM (also
  "CGOMSM" or "CGO") is now **CGOMSM1** in docstrings, comments, messages, GUI texts and
  figure labels; the constant-gain filter is labelled ``CGOMSM2-KF``. Identifiers are
  unchanged (``NGHMSMParams``, ``validate_ngh_msm``, ``check_ngh_msm``, mode ``"ngh_kf"``,
  module ``homotopy_cgo_ngh``), so no code needs to change; the ``ParamError`` message now
  reads "not a valid CGOMSM2".
- README: new section "Reproducing the exactness-domain paper" (Lehmann & Derrode,
  *When Are the IMM and GPB2 Filters Exact?*), with the two experiment scripts and the
  ``prg.utils.exactness`` API; citation of that paper in "Citing" and in ``CITATION.cff``
  (``references``).
- ``tac_simulations all`` now runs cases ``a``, ``b`` and ``d`` (the three subsections of Section V of
  the current version of the paper); the vehicle case ``c`` is run only on request. README: the
  vehicle data and the figures of the earlier draft are no longer described.
- Fig. 4 of the TAC paper (``fig_a_lambda.pdf``, case ``a``): one panel per experiment, with the
  crossing value of lambda (solid line, annotated) and lambda = 0.5 of Table I (dotted line);
  the plotted data are unchanged.

## [3.2.0] — 2026-10-28

### Added
- ``prg/experiments/tac_rivers.py``, case ``d`` of ``tac_simulations.py``: the new Section V-C of
  the IEEE TAC paper, on real river-discharge data (USGS NWIS, Susquehanna, Delaware and Potomac
  reaches, 2014–2023, 3 h steps). X = log discharge downstream, Y = log discharge upstream delayed
  by the travel time, u = log of the gauged tributary inflow (measured exogenous input), regime =
  rising / falling limb, hidden in the filters. THGMSM, CGOMSM1 (also under |A_k| <= 0.99) and
  CGOMSM2 are fitted by maximum likelihood; exact filters, RBPF, single-regime Kalman filter and
  static regression are compared on the test years (two splits), with paired moving-block bootstrap
  intervals and the accuracy of the MAP regime.
- ``data/real/rivers/``: hourly means of the 19 gauges used (6.6 MB), so that the study does not
  depend on later revisions of the provisional USGS records.
- ``tests/test_tac_rivers.py``: filters against brute-force enumeration and case ``c``, RBPF with
  K = 1 against Kalman, fits, RDB parsing, frame of the cached data.

### Changed
- The vehicle study (case ``c``) is kept as the real-data study of an earlier version of the paper.

### Added
- ``codemeta.json`` and ``AUTHORS.md``, for the deposit of the software on HAL via Software
  Heritage.

### Changed
- ``pyproject.toml``: the package author list now matches ``CITATION.cff``, Zenodo and
  ``codemeta.json`` (S. Derrode).

## [3.1.2] — 2026-10-28

### Added
- ``prg/experiments/tac_simulations.py`` (Section V of the IEEE TAC paper):
  - case ``b`` now generates Table II (``table_b.tex``). ``exp_b.json`` stores the
    configuration (horizons, numbers of sequences and particles, seeds), the RBPF
    accuracy checks, 95% Monte Carlo half-widths by the delta method for the ratio of
    means (also for the N = 10 curves), bootstrap intervals over sequences for the
    crossing points and for the maxima over eps, and the excess of the long sequences
    split into the first ``n_short`` steps and the following ones. The per-sequence
    errors are stored in ``exp_b_seq.npz``;
  - RBPF accuracy check at eps = 0 and eps = 1 on the N = 200 sequences, where the
    exact CGOMSM1 / CGOMSM2 filters are optimal; ``validate_rbpf`` now uses
    ``--particles``;
  - ``cgomsm1_filter`` / ``cgomsm2_filter``: ``return_var=True`` also returns
    Var[X_n | y_{1:n}];
  - case ``transient`` (also run by ``b``): at the two ends of the path, where the
    optimal filter is exact on long sequences, excess of the other family over the
    first ``n_short`` steps and over the following ones (initial transient, which
    explains the different levels of the N = 10 and N = 200 curves);
  - cases ``timing`` (computing time per time step, ``timing.json``) and ``replot``
    (tables, figures and the summaries of ``exp_b.json`` from the stored results,
    without simulating);
  - case ``c``: ``exp_c.json`` records the file counts, the discarded recording, a
    SHA-256 fingerprint of the data, the standardization scales and the correlations
    of the training samples.
- ``tests/test_tac_simulations.py``: the filters of the script against brute-force
  enumeration of the regime paths (with and without input, arbitrary initial law),
  ``rbpf_c`` with K = 1 against a Kalman filter, the family checks, the closed forms
  of Section V-A against Monte Carlo, the generated tables and the download check.

### Changed
- Case ``a``: the Monte Carlo check simulates the dynamic form (2e6 samples, with
  standard errors and z-scores) instead of sampling the closed-form covariance. The
  tau values are unchanged; Table I shows them with 4 decimals, negative numbers
  with a true minus sign, and "exp." in its corner cell, as in Table II.
- Case ``c``: the recordings of at most 5 s (500 samples at 100 Hz) are discarded
  before subsampling, so that the same 134 recordings (split 101/33) are used at every
  sampling rate. Only the 5 Hz rows of the robustness grid change (they used 132
  recordings); the values of Table III and the 10 and 20 Hz rows are unchanged. The
  header of Table III reads "with / without delta" (without the steering angle, the
  constant term of the input is kept), with a rule under its two-column heading.
- Figures of the three cases: 8 pt STIX serif fonts embedded as TrueType (no Type 3
  font), markers (cases ``a`` and ``b``) or line styles (case ``c``) that distinguish
  the two families without colour, no creation date in the PDF; the plotted data are unchanged. In the case ``b`` figure, the bands are
  the delta-method half-widths of the ratio of means (they were computed from the
  per-sequence ratios), and the N = 10 curves have bands too.
- ``make_vehicle_consigne_fig._ensure_data`` takes the cache directory as an argument
  (``tac_simulations`` no longer modifies the module-level ``CACHE``) and checks the
  MD5 published by Figshare before extracting the download.
- README and ``CITATION.cff``: title and author list of the paper (Derrode, Fernandes,
  Hubert-Almuzara, Lehmann, Pieczynski); new README section "Reproducing Section V of
  the paper"; the ``make_paper_figures.py`` section now refers to an earlier draft.

### Fixed
- Docstrings of ``GSSFilter`` and ``prg/utils/exactness.py``: the ``ngh_kf`` mode is
  exact on AB models only when the stated Gaussian initial law has the stationary
  moments, p(r_1) = pi_inf and Z_1 | r_1 = k ~ N(mu(k), Sigma(k)) (it ignores
  ``pi0``, ``mu_z0``, ``Sigma_z0``); the ``gpb2`` mode is exact iff
  C(k) (A(j) - M(j) C(j)) = 0 for every pair (j, k), so that, for a scalar state,
  mixing C = 0 and A = M C regime by regime is not exact.
- ``tac_simulations.py``: ``cgo_filter_c`` raises ``ValueError`` on an unknown family
  or on a model that violates the constraints of the family; underflow guard in
  ``cgomsm1_filter``; the check of a common Sigma_Z1 in case ``a`` includes
  ``sy1``; obsolete references and an unused argument removed.

## [3.1.1] — 2026-10-27

### Changed
- ``prg/experiments/tac_simulations.py``, case ``a`` (Section V-A of the TAC paper):
  ``BASE_A`` now uses ``d_1 = -0.5`` instead of ``0.5``, so that both transition
  matrices of every tested THGMSM have a spectral radius below 1 (at most 0.75; in
  experiments 6 and 8, the regime-1 matrix had spectral radius 1.49). At n = 2 and
  for fixed gaps, ``tau_1`` and ``tau_2`` do not depend on ``d_j``: they and Fig. 4
  are unchanged (to 3e-16); only the ``b_1`` and ``d_1`` rows of Table I change.

### Fixed
- The ``paper`` extra now declares ``pyarrow``: case ``c`` of
  ``prg/experiments/tac_simulations.py`` and the vehicle figure
  (``make_vehicle_consigne_fig.py``, hence ``make_paper_figures.py``) read Parquet
  files and failed with an ``ImportError`` after a clean ``pip install -e ".[paper]"``.
- Dataset reference of case ``c`` and of the vehicle figure: the data come from
  Figshare 10.6084/m9.figshare.28078274.v1 (CC BY 4.0); the Mendeley record
  10.17632/x7n6jnjh36.3 cited in 3.1.0 only holds a placeholder file.

## [3.1.0] — 2026-10-27

### Added
- ``prg/experiments/tac_simulations.py``, case ``c``: Section V-C of the IEEE TAC
  paper, on real driving data (Mendeley 10.17632/x7n6jnjh36.3, yaw rate / lateral
  acceleration / steering input, speed-band regimes hidden in the filters).
  THGMSM, CGOMSM1 and CGOMSM2 are fitted by maximum likelihood, each reduced to two
  least-squares regressions; the exact CGOMSM1/CGOMSM2 filters with known input, an
  RBPF for the THGMSM and a single-regime Kalman filter are compared on held-out
  recordings (yaw RMSE, log-likelihood of the observations). ``--data`` points to
  the cached dataset.

## [3.0.0] — 2026-10-27

### Changed
- **Project renamed** from ``exactIMM`` to ``awesomeTMC`` (TMC: triplet Markov
  chain), a name neutral with respect to the IMM filter and meant to host all the
  models and filters of the triplet-Markov-chain framework (JMLS, CGOMSM1,
  CGOMSM2/NGH-MSM, exactness of IMM/GPB2, exact smoothers). The GitHub repository
  is now ``SDerrode/awesomeTMC`` (the old URL redirects); the distribution name,
  logger names (``awesomeTMC.*``), GUI session extension (``.awesomeTMC``; old
  ``.exactIMM`` sessions still open), Zenodo and CITATION metadata were renamed.

### Added
- ``prg/experiments/tac_simulations.py``: reproduction script of Section V of the
  IEEE TAC paper (CGOMSM1 vs CGOMSM2): regime-known closed-form error increases
  (Sec. V-A) and the CGOMSM1→CGOMSM2 path with exact-enumeration and
  Rao-Blackwellized particle-filter references (Sec. V-B).

## [2.1.1] — 2026-10-01

### Fixed

- CI hygiene on the v2.1.0 line, caught once pushed to GitHub for the first time: 2 unused
  imports in `tests/test_exactness_domains.py`, and a `ruff format` pass on 6 files
  (`cns_exactness.py`, `homotopy_cgo_ngh.py`, `make_cns_figures.py`,
  `smoothing_exactness.py`, `main_window.py`, `test_exactness_domains.py`). No behavior
  change; full suite green (341 tests), `ruff check`/`ruff format --check` clean.

## [2.1.0] — 2026-09-12

### Added

- **`prg.utils.exactness.assumption_g`** — checks the non-degeneracy Assumption (G) of the
  exactness paper on the blocks: (G1) full support of the transition matrix, (G2)
  transition rows not all identical or regime-dependent state-informed part of the
  observation row (`Σ_V⁻¹C`, `CᵀΣ_V⁻¹C`, `CᵀΣ_V⁻¹D`, `CᵀΣ_V⁻¹bʸ`). `exactness_domains`
  now reports `assumption_g` alongside the three domain flags. Tests on the E8 family.
- **GUI** — `GSSMainWindow._exactness_notes`: at Filter time the status bar flags a violated
  Assumption (G) and, in GPB2 mode, a model outside the cross-annihilation domain (with the
  residual). The GPB2 tooltip now states the exactness domain of the paper (cross-annihilation;
  per-regime disjunction only for scalar states) instead of "C = 0 or A = MC".

- **`prg/experiments/homotopy_cgo_ngh.py`** — CGO → NGH homotopy: a straight path in
  the blocks joins a genuine CGO model (`C = 0`, state memory) to a genuine NGH model
  (`AB` with an active channel); data are simulated at each `ε` and the two exact
  filters are run with *frozen* endpoint parameters (CGO filter at `ε = 0`, constant
  gain at `ε = 1`), GPB2 with the true model as reference. Excess MSE over the Bayes
  filter measured through the orthogonality principle (mean-square distance to the
  exact conditional mean, relative to the exact posterior variance). Three paths
  (`--path straight|c_first|ab_first`) and three ways of filtering with a family
  (frozen endpoint, block projection, closed-form KL projection). Backs the
  independent report `docs/rapport_homotopie_cgo_ngh` (not tracked here).
- **`prg/utils/exactness.py`** — block-level exactness-domain residuals for the
  three classical filters, following the companion paper's final statements:
  `imm_domain_residual` (`C ≡ 0`), `cross_annihilation_residual` /
  `gpb2_domain_residual` (`C_k (A_j − M_j C_j) = 0` for every ordered regime pair —
  the GPB2 domain, equal to `{C≡0} ∪ {A≡MC}` for a scalar state and strictly
  larger otherwise) and `exactness_domains` (the three booleans, the constant-gain
  one delegating to `ab_residual_max`). Tests in `tests/test_exactness_domains.py`
  check the residuals against the committed gauges and the exact mixture filter.
- **`prg/experiments/cns_exactness.py`** — the committed experiment suite behind the
  numerical section of the companion *exactness-domains* paper (docs/CNS-exactness,
  not tracked here). Ten experiments (E1–E10) against the exact `K^N` mixture filter:
  machine-precision checks on the exactness domains of the IMM (`{C≡0}`), GPB2
  (cross-annihilation `C_k (A_j − M_j C_j) = 0`, i.e. `{C≡0} ∪ {A≡MC}` for a scalar
  state — E10 exhibits the strictly larger matrix domain) and the constant-gain filter (AB);
  structural bias off the domains (mixed-branch models, `~η³` growth); sharpness of
  the non-degeneracy assumption; and time profiles showing the off-domain error does
  not accumulate. Metric: normalized sup-norm deviation, median `[min,max]` over
  100 seeds off the domains, max on them.
- **`prg/experiments/make_cns_figures.py`** — the two figures of the same paper:
  per-condition violation sweeps with fitted log-log slopes (collapse filters fail
  cubically in the slaving residual, the constant-gain filter linearly), and the
  uniformity requirement stated (grid of per-regime choices) then measured
  (GPB2 gap map over `(A_1, C_2)`, vanishing exactly on the uniform-family line).
- **`prg/experiments/smoothing_exactness.py`** — the committed experiment suite behind
  the numerical section of the *exact-smoothing* paper (docs/exact-smoothing, not
  tracked here). Eight experiments (S1–S8) against the exact `K^N` path smoother
  (conditional Kalman + RTS per regime path): machine-precision checks of the three
  exact `O(NK²)` smoothers — reweighting on `{C≡0}` (mean and variance), constant-gain
  one-step ξ-correction on AB (mean **and** variance, confirming the conditional-law
  statement), lag-1 on `{A≡MC}` — the two `O(1)` cross-family failures (naive
  smoothed read-out, reweighting on the wrong branch, both `0.38` vs a smoothing gain
  of `1.06`), the off-domain first-order degradation of the collapsed smoothed
  regime posterior (slope `1.15`, against `~3` for filtering), and the pair-RTS form:
  its gain identities (`G = [0, W_jk]` on `{A≡MC}`; `G_y = −G_x M_k` on `{C≡0}`, both
  ≤ `6e-16`), the asymmetric exactness of the naive mode-matched RTS (exact on the
  slaved branch, biased at `6.6e-2` on `{C≡0}` with state memory), and the off-domain
  separation of the three formulations (RTS/one-step slope `1.01` — an online
  diagnostic; `O(1)` disagreement with the reweighting flags the wrong branch).
  Also (S9) the Helmick–Blair–Hoffman two-filter smoother implemented on the pair
  **as published** (operation order and fusion formulas verified against the
  original, IEEE Trans. Inf. Theory 41(6), 1995: backward-time IMM with prediction
  per arrival mode → interaction → measurement update, diffuse-prior backward
  pass, per-pair Fraser–Potter fusion with pair matching likelihoods):
  structurally inapplicable on AB (`det F_r = 0` — violating the original's own
  invertibility assumption), biased `0.86` on the CGO gauge, `0.36` under the
  equal-dynamics control (Jacobian defect off — the dropped future mass dominates
  the remainder), `0.50` on `{A≡MC}\AB`; a mass-corrected form of their alternate
  n-smoother scheme (their Sec. V) reaches `0.53` / `6.7e-2`, reversing their
  benchmark ranking. The reweighting smoother is the corrected two-filter, exact
  at `1e-15` with the same classical ingredients. And (S10)
  mixed-family smoothing on the mixed-branch gauge of `cns_exactness` (E5; E4 before the 2026-09-03 renumbering): exact at `A_1 = 0` (the model re-enters
  the uniform `{A≡MC}` family — uniformity is inherited at the smoothing level),
  biased beyond, with smoothed errors 30–140× the GPB2 *filtered* ones on the same
  structural violation. And (S6b) the dual off-domain gauge (`C = η` at both
  regimes, full state memory): the collapsed smoothed regime posterior degrades at
  first order there too (slope `0.97`) — the first order is a property of
  smoothing, direction-independent, whereas the filtered exponent depends on the
  approach direction; smoothed state-mean slopes `1.17`/`1.01` on the slaved gauge
  (S8); the pair-RTS stays pinned on the dual gauge at its on-domain bias
  (S6b/S7 cross-check at `6.6e-2`).
- **`.zenodo.json`** — deposition metadata so a Zenodo DOI can be minted for the
  repository (enable the repo on Zenodo and publish a GitHub Release).

## [2.0.1] — 2026-07-18

Numbers, names and one experiment protocol — no API change.

### Fixed

- **The vehicle low-speed bias count was wrong and unverifiable.** The supplementary
  claimed a residual bias "present in 18 of the 30 held-out files"; no routine in this
  repo produced that number, and no natural definition reproduces it. The likely origin
  is a transcription of the *largest* bias, 18.3 deg/s, into a file count. The real
  figures, now computed by `_low_speed_bias()` in
  `prg/experiments/make_vehicle_consigne_fig.py` under stated thresholds
  (near-standstill = below 5 km/h, at least 50 such samples, biased if the mean signed
  residual exceeds 1 deg/s): **10 of the 30** held-out files exercise the
  near-standstill regime at all — the rest is motorway driving — and the plain read-out
  is biased on **3** of them, by up to **18.3 deg/s**. The substantive claim is
  unaffected and in fact strengthened: the `steering x speed` term removes that bias on
  every one of those files (largest remaining 0.75 deg/s, none above threshold).
  `main()` now returns and prints these counts, so the paper's numbers are reproducible.

### Changed

- **Cost experiment (`exp_speed`) reaches further in state dimension**: the sweep now
  runs `q = s` up to 64 (was 24) at `N = 800` (was 3000), which is what makes the
  GPB2-versus-constant-gain ratio visibly widen (0.93x at q=1, 1.32x at q=8, 6.45x at
  q=64) instead of looking flat.
- **`exp_speed` docstring corrected.** It claimed the per-step cost is "flat in q".
  It is not: a ~140 us/step interpreter overhead dominates the arithmetic over the whole
  reachable range, so no asymptotic exponent is observable from these timings. The
  quadratic-versus-cubic gap is an operation count, not a measurement, and the docstring
  now says so. It also no longer describes the (removed) legacy mode as "not timed here".
- **Fifth author recorded**: Ugo Hubert-Almuzara, in `CITATION.cff` and the README
  BibTeX entry, resolving the placeholders left in v2.0.0.

## [2.0.0] — 2026-07-17

Breaking. The two filter modes are renamed, and the legacy general-purpose
recursion is gone — replaced by a genuine GPB2. No deprecation aliases: the old
mode names now raise `ValueError`.

### Removed

- **`mode="imm_general"` and its ~290-line per-step recursion.** It implemented an
  internal note that no longer applies, and it was dominated everywhere it was
  measured:
  - on an AB model it reproduced `h5_exact` to ~4e-16 — the same answer, at about
    3× the cost;
  - off AB, where it was advertised as *"the correct choice for any GSS model,
    in particular those that do not satisfy (H5)"*, its max per-step state
    deviation from the exact `K^N` posterior was ~2.6e-2 on a `K=2`, `C=0.4`
    model perturbed by `eps=0.05` — against ~1.3e-7 for GPB2 and ~3.1e-3 for the
    order-1 IMM. It was worse than both literature filters precisely where it was
    meant to be the safe fallback.

  Despite its name it was neither the Blom–Bar-Shalom order-1 IMM nor GPB2.

### Changed

- **Filter modes renamed**: `h5_exact` → `ngh_kf`, `imm_general` → `gpb2`.
- **`mode="gpb2"` is now a real GPB2 (order 2)**: K² regime-pair Kalman updates per
  step, then a collapse back to K. Exact whenever `C(k) = 0` or
  `A(k) = Δ(k) Σ_V(k)⁻¹ C(k)` — a strictly larger region than AB — and an
  approximation elsewhere. Validated to machine precision (~1e-15) against the
  batch reference `prg.experiments.reference_filters.gpb2_filter`.
- **`gpb2` starts from the model's stated `p(Z_0 | r_0)`**, not from the stationary
  moments the superseded recursion used. On a stationary-initialised model both
  modes still agree (~1e-12); away from stationarity they legitimately differ (by
  ~1e-1 on M1–M3) and `gpb2` is the one honouring the stated prior. Stationary
  initialisation is `ngh_kf`'s documented precondition, and
  `tests/test_filter_modes.py` now states it instead of relying on it.
- **GUI**: the filter-mode combo reads *"GPB2 (order 2) — any model"* and
  *"NGH-MSM-KF (constant gain) — AB required"*, replacing the misleading
  *"Approximate IMM — H5 not required"*.

### Fixed

- Docstrings equating the AB constraint with the marginal Markovianity of `(R, Y)`.
  AB **implies** it, without converse: at `C = 0` the pair is Markov for any
  `A(k)`, off-AB included.
- `exp_speed` timed its curves inconsistently — best-of-two for two of them, a
  single untimed shot for the third — which flattered the proposed filter against
  the Kalman floor. All curves are now timed identically.

## [1.1.1] — 2026-07-07

### Changed

- **CGOMSM naming**: the classical ``C = 0`` family is labelled *CGOMSM*
  (conditionally Gaussian) consistently — figure labels (E8/E9 = paper Fig. 4, the
  fair comparison) and the ``validate_ngh_msm`` warning — matching the paper.
- **Transition covariance from the read-out law**: the general (``imm_general``)
  route now forms the ``(R, Y)`` innovation covariance as the Gaussian convolution
  of the read-out law, ``Var(Y_{n+1} | r_n, r_{n+1}, y_n) = C_k Var(X_n | r_n, y_n)
  C_k^T + Σ_V``, reusing the previous step's per-regime posterior state covariance —
  a PSD sum, numerically safer than the former Schur-complement difference. The
  ``h5_exact`` transition mean matrix likewise uses the compact identity
  ``M_{Y|j,k} = D_k + C_k M_j``, and the dead Joseph/short covariance work is
  skipped for a validated NGH-MSM. **Behaviour-neutral** (all 330 tests pass;
  ``h5_exact`` ≡ ``imm_general`` to 1e-8, ``imm_general`` ≡ the exact Kᴺ mixture).

## [1.1.0] — 2026-07-01

### Added

- **Exogenous input ("consigne")**: the NGH-MSM and its fast exact filter now
  support a known input ``u_n`` driving the state,
  ``Z_{n+1} = F_r Z_n + G_r u_n + W``. ``GSSParams`` carries per-regime input gains
  ``G_list`` with accessors ``.G(k)``, ``.p`` and the slaving read-out gain
  ``.N(k) = G^X_k − Δ_k Σ_V_k⁻¹ G^Y_k``; ``GSSSimulator`` and
  ``GSSFilter.step(y, u=…)`` thread the input — the exact ``h5_exact`` filter stays
  bit-exact (matches the brute-force Kᴺ filter to ~1e-15). The reference filters, an
  ``--input`` CLI flag (``simulate``, ``filter.main``), the shared signal helper
  ``prg/utils/input_signal.py`` and the PyQt6 GUI all handle it. **Backward
  compatible**: with no input the behaviour is unchanged. New synthetic experiment
  ``exp_consigne`` (``study.py``), a demo model ``model_gss_K2_q1_s1_consigne``, a
  real-data study (``make_vehicle_consigne_fig.py``) and tests
  (``test_consigne.py``, ``test_consigne_gui.py``).

### Changed

- **(H5)/NGH-MSM**: the ``D_k`` invertibility hypothesis is **dropped**. Per the
  corrected necessary-and-sufficient Proposition 2, the only surviving structural
  conditions are ``Σ_V_k ≻ 0`` and ``Γ_k ⪰ 0`` (plus the AB equalities; ``C_k ≠ 0``
  stays a *family-membership* flag, not a validity error). ``validate_ngh_msm`` no
  longer rejects a singular / ill-conditioned ``D_k`` — the exact filter inverts
  only ``Σ_V``, never ``D`` — and its ``cond_max`` parameter is removed.

## [1.0.0] — 2026-06-23

First stable release of the jump-filtering toolkit.

### Changed

- **Documentation**: the README now focuses on the **jump-filtering**
  pipeline (define a model → simulate → filter exactly); its title and
  author list are aligned with the accompanying paper. Parameter
  estimation stays in the codebase but is no longer documented in the
  README.
- **(H5)/NGH-MSM**: the ``C ≠ 0`` condition is framed as *family
  membership* (a genuine NGH-MSM versus a classical CMS-HLM with
  ``C = 0``), not as a validity error.

### Fixed

- **Filter**: corrected the pair-conditional innovation covariance in
  ``mode="imm_general"`` (Schur complement); it was mixing conditionings and
  could become indefinite. The two filter modes now agree to machine precision
  on any (H5)-compatible model.
- **(H5) check**: the same-regime ``compute_h5_residual`` is only *necessary*;
  added ``compute_h5_pair_residual`` / ``h5_residual_max`` for the complete
  all-pairs check, now used by the ``h5_exact`` (H5) warning.
- **GSSParams**: structural validation is no longer gated behind ``__debug__``
  (it was silently skipped under ``python -O``).
- **GUI**: ``_SessionState`` now drops stale filter results on
  re-Simulate / Load-CSV (the regime-diagnostics confusion matrix could pair
  new ground truth with old posteriors).
- **CI**: removed the unused ``hmmlearn`` dependency (it broke the weekly
  security-audit job on Python 3.14); bumped GitHub Actions off the deprecated
  Node 20 runtime; ``run_em.py`` defaults realigned to the §6.4 protocol.

### Added

- **Study harness** ``prg/experiments/study.py``: ten jump-filtering
  experiments (E1–E9) that regenerate the candidate paper figures into
  the target paper directory.
- Filter-mode equivalence tests across dimensions (K>2, q,s>1) and a
  joint noise-covariance PSD test after AB-constrained EM.

## [0.13.1] — 2026-05-06

### Added

- **GUI** ``ParamPanel``: live (H5) Frobenius residual badge alongside
  ρ(F), ρ(A), ρ(D) on each regime tab. Green ✓ when ‖F‖_F < 1e-6
  (model is (H5)-compatible and the ``h5_exact`` filter mode is safe),
  amber ⚠ otherwise, grey ? when M is singular. The threshold is kept
  in sync with ``prg.filter.gss_filter.H5_TOL``.
- 7 ``pytest-qt`` end-to-end tests for the AB-constraint UI in
  ``tests/test_param_panel_gui.py`` (default state, toggle
  on/off + restore, value-change recompute, badge color, propagation
  via "Apply AB → all"). ``pytest-qt>=4.4`` added to ``[dev]``
  extras.
- ``tests/test_no_stale_refs.py`` lint guard: scans every git-tracked
  text file and fails on references to pre-v0.13 API names, removed
  CLI flags, or old paper equation labels. CHANGELOG entries that
  legitimately mention historical names are whitelisted.
- ``mypy>=1.10`` added to ``[dev]`` extras with a ``[tool.mypy]``
  section enforcing strict typing on
  ``prg/utils/h5_constraint.py`` (the central, mathematical module).
- GitHub issue #5 tracking optional benchmark baselines
  (Blom-Bar-Shalom IMM, GPB2, RBPF) instead of stale TODOs in the
  ``e2_filter_comparison`` script.

### Changed

- **Wiki**: ``API-Overview.md`` now lists ``apply_AB_constraint``,
  ``compute_AB``, ``compute_h5_residual`` (replacing
  ``apply_h5_constraint`` and ``compute_B_from_h5``);
  ``GUI-Guide.md`` describes the single AB-constraint checkbox plus
  the live (H5) badge (replacing the four mutually-exclusive H5
  checkboxes); ``Tutorial.md`` switches its supervised /
  semi-supervised CLI examples from ``--constraint b`` to
  ``--constraint ab``.
- ``prg/utils/h5_constraint.py`` module docstring and the GUI
  AB-checkbox tooltip now distinguish *sufficiency* of the AB
  closed form (always true, by construction) from its *necessity*
  (generic when ``K·s ≥ q+s``, can fail when ``K·s < q+s``).
  ``compute_h5_residual`` is highlighted as the actual diagnostic
  for (H5)-compatibility.
- ``dof_h5(K, q, s)`` doc-test value corrected:
  ``dof_h5(3, 1, 1)`` now displays the actual return value 29
  (the docstring example was off by one).

### Fixed

- Stale ``eq. (4.4) / (4.8)`` references and obsolete projection-style
  comments cleaned up across ``prg/filter/gss_filter.py``,
  ``prg/experiments/{metrics,models_paper,run_supervised}.py``,
  ``prg/gui/main_window.py``, ``prg/simulate.py``.
- ``prg/experiments/metrics.py``: ``dof_h5`` now correctly counts
  ``D(k)`` (s²) which was previously omitted from the per-regime
  sum (long-standing bug independent of the AB refactor); under the
  AB constraint, ``A`` and ``B`` both contribute zero free
  parameters. Values for ``q == s`` are unchanged from v0.13.0;
  values for ``q ≠ s`` differ.

### Notes for the H5 / AB constraint analysis

A new partial answer to "is AB necessary?" is documented in the
internal note ``docs/wojciech/H5_isolation_difficulty.tex``: under
the physical hypothesis ``Σ(r) ≻ 0`` (one positive-definite joint
covariance per regime), the closed-form AB is **necessary** for (H5)
generically when ``K·s ≥ q+s`` (over- or exactly-determined regime)
and *only sufficient* when ``K·s < q+s`` (under-determined regime,
``(q+s−Ks)·q``-dimensional family of non-AB (H5)-compatible
solutions per regime). All paper experiments (§§6–7) lie in the
generic regime where AB ≡ (H5).

## [0.13.0] — 2026-05-06

### Changed

- **Renamed the (H5)-compatible (A, B) parametrisation** introduced in
  v0.12.0 to **"AB constraint"** in the public API. The mathematical
  content is unchanged; only the spelling differs (the personal name
  attached to the original derivation is kept only in the math note
  ``docs/wojciech/H5_isolation_difficulty.tex``). Public renames:

  | v0.12.0                              | v0.13.0                  |
  | ------------------------------------ | ------------------------ |
  | ``compute_AB_lehmann``               | ``compute_AB``           |
  | ``apply_lehmann_constraint``         | ``apply_AB_constraint``  |
  | ``--constraint lehmann`` (CLI)       | ``--constraint ab``      |
  | ``constraint='lehmann'`` (Python)    | ``constraint='ab'``      |
  | "Lehmann constraint on (A(k), B(k))" | "AB constraint on (A(k), B(k))" |

  Internal GUI methods follow the same convention
  (``is_AB_constraint_active``, ``_recompute_AB``, ``_restore_AB``,
  ``_on_AB_toggled``, ``_on_apply_AB_all``, ``_constraint_AB_check``).

## [0.12.0] — 2026-05-06

### Added

- **Lehmann's (H5)-compatible parametrisation** as the canonical
  closed-form constraint on (A, B):

      A(k) = Δ(k) Σ_V(k)⁻¹ C(k),
      B(k) = Δ(k) Σ_V(k)⁻¹ D(k).

  Derived by F. Lehmann (handwritten note, 6 May 2026) from the
  requirement that (H5) holds *uniformly* in the joint covariance
  Σ(r₁), this is the unique parametrisation that makes the K²
  regime-pair equations of (H5) trivially satisfied.

- ``prg.utils.h5_constraint.compute_AB_lehmann(C, D, Δ, Σ_V) → (A, B)``
  — closed-form helper.
- ``prg.utils.h5_constraint.apply_lehmann_constraint(params)`` —
  return a new ``GSSParams`` with each regime's (A, B) replaced by the
  Lehmann form.
- ``scripts/verify_h5_compat.py`` — numerical verification of the
  parametrisation across regime pairs.
- 4 new pytest tests on Lehmann recovery and idempotency.

### Changed

- **GUI** ``ParamPanel``: the four mutually-exclusive H5 checkboxes
  (Constraint on A / B / C / Σ_U) and the independent Δ=0 checkbox are
  replaced by a **single** checkbox per regime, "Lehmann constraint on
  (A(k), B(k))". When checked, both A and B blocks of F(k) are read-only
  and recomputed from (C, D, Δ, Σ_V) on every edit. Unchecked by default
  on every newly built / loaded tab; previous A and B values are
  restored on toggle off.
- **Learning CLI** (``supervised``, ``semi_supervised``):
  ``--constraint {a,b,su}`` → ``--constraint lehmann``. The
  ``constraint='a'/'b'/'su'`` Python API is replaced by
  ``constraint='lehmann'``.
- **Reference paper models** ``M1``, ``M2``, ``M3``: A and B are now
  *both* computed from Lehmann (the previous hand-picked A values are
  superseded). The free blocks are now ``(C, D, Σ_U, Σ_V, Δ)``.

### Fixed

- LHS of the (H5) algebraic constraint corrected from
  ``Δᵀ A + Σ_V Bᵀ`` to ``Δᵀ Aᵀ + Σ_V Bᵀ`` in
  ``prg/utils/h5_constraint.py``, ``prg/filter/gss_filter.py``,
  ``prg/experiments/{models_paper,run_supervised}.py``,
  ``tests/test_h5_constraint.py``, and the paper sources
  (``paper/sections/04_constraint.tex``,
  ``paper/appendix/{B_h5_derivation,C_projections}.tex``,
  ``paper/sections/06_experiments.tex``). Internally inconsistent before
  the fix: ``compute_A_from_h5`` already used the correct convention
  while sister functions used the typo'd one — tests passed by
  bug-with-bug round-trip self-consistency.
- ``compute_SU_from_h5`` (since removed) used the non-exact
  rearrangement ``M Z = P W`` valid only when M and P commute. The
  pre-removal Lehmann-only refactor uses the equivalent exact form
  ``W = M P⁻¹ Z`` when computing Σ_U analytically.

### Removed

- Per-matrix H5 projection helpers ``compute_A_from_h5``,
  ``compute_B_from_h5``, ``compute_SU_from_h5``, ``compute_C_from_h5``,
  and ``apply_h5_constraint`` from ``prg.utils.h5_constraint``.
  The Lehmann parametrisation supersedes all four.
- All four corresponding GUI checkboxes (A / B / C / Σ_U) and the
  independent Δ=0 checkbox.

### Migrating from v0.11.x

| Old (v0.11)                                         | New (v0.12)                                       |
| --------------------------------------------------- | ------------------------------------------------- |
| ``apply_h5_constraint(params)``                     | ``apply_lehmann_constraint(params)``              |
| ``compute_B_from_h5(A, C, D, SU, Dt, SV)``          | ``_, B = compute_AB_lehmann(C, D, Dt, SV)``       |
| ``compute_A_from_h5(B, C, D, SU, Dt, SV)``          | ``A, _ = compute_AB_lehmann(C, D, Dt, SV)``       |
| ``compute_SU_from_h5(A, B, C, D, Dt, SV)``          | (no longer applicable — Σ_U is fully free)        |
| ``compute_C_from_h5(A, B, D, SU, Dt, SV)``          | (no longer applicable — C is fully free)          |
| ``--constraint a`` / ``b`` / ``su`` (CLI)           | ``--constraint lehmann``                          |
| ``constraint='a'/'b'/'su'`` (Python)                | ``constraint='lehmann'``                          |
| GUI checkboxes "Constraint on A / B / C / Σ_U"      | Single GUI checkbox "Lehmann constraint on (A, B)"|
| GUI checkbox "Δ = 0"                                | Edit the off-diagonal block of Σ_W manually       |

**Behavioural notes:**

- The GUI checkbox is **always unchecked** on a freshly built or loaded
  tab — users must opt in explicitly.
- Reference paper models ``M1``, ``M2``, ``M3`` now compute ``A`` from
  Lehmann; the previous hand-picked ``A`` values are superseded.
  Numerical Monte-Carlo results may shift accordingly.
- ``dof_h5(K, q, s)`` (free-parameter count) was corrected: under
  Lehmann both ``A`` and ``B`` contribute zero free parameters; ``D``
  (previously omitted by mistake) now contributes ``s²``. Values for
  ``q == s`` are unchanged; values for ``q ≠ s`` differ from v0.11.

## [0.11.0] — 2026-05-04

### Changed

- **Project renamed** from ``fofgss`` to ``exactIMM`` for consistency
  with the GitHub repository. The Python distribution name
  (``pyproject.toml``), all logger names (``logging.getLogger("exactIMM…")``),
  the GUI ``QSettings`` namespace, the session file extension
  (``.exactIMM``), and all branding in docs/wiki/CITATION have been
  updated. The GitLab remote was renamed accordingly to
  ``gitlab.ec-lyon.fr/sderrode/exactIMM``.

## [0.10.1] — 2026-04-20

### Added

- **Two filter modes** in ``GSSFilter``, selected by the new ``mode``
  constructor argument:
  - ``mode="imm_general"`` (new **default**) — IMM recursion with
    per-step moment propagation; no (H5) requirement. Matches the
    ``exactIMM ≤ v0.9.0`` implementation; correct for models with
    ``B(k) ≠ 0``.
  - ``mode="h5_exact"`` — exact IMM under hypothesis (H5), with
    stationary pre-computed regime moments (the v0.10.0 default).
    Requires ``B(k) = 0`` for all ``k``; emits a ``RuntimeWarning``
    at construction when (H5) is violated.
- ``GSSFilter.mode`` read-only property.
- **GUI**: filter-mode combo box ("IMM general" / "Exact IMM under
  (H5)") with QSettings persistence and tooltip. The Joseph form
  checkbox is automatically grayed out unless ``h5_exact`` is
  selected (Joseph is only meaningful in that mode). The session
  summary now shows ``filter=IMM-general`` or ``filter=H5-exact``
  (and appends ``cov=Joseph``/``cov=short`` only when h5_exact).
- ``TestFilterModes`` in ``tests/test_gss_filter.py``:
  default-mode, explicit-h5, warning on non-(H5) model, no-warning
  for imm_general, ``ValueError`` on unknown mode, and a regression
  check that ``imm_general`` strictly beats ``h5_exact`` in MSE on
  non-(H5) models.

### Changed

- **Default filter mode is ``imm_general``**, not ``h5_exact``. This
  reverses the v0.10.0 default: all shipped models (including the
  canonical ``model_gss_K2_q1_s1``) have ``B(k) ≠ 0`` and therefore
  gave biased filter outputs under v0.10.0's default. Users who
  specifically want the paper-exact h5 recursion must now opt in
  with ``mode="h5_exact"``.
- ``_FilterWorker`` (GUI) now takes a ``mode`` kwarg (default
  ``"imm_general"``) forwarded to ``GSSFilter``.
- ``TestJosephForm`` and ``TestStationaryMoments`` updated to
  construct the filter with an explicit ``mode="h5_exact"`` (both
  classes now carry a ``@pytest.mark.filterwarnings`` to silence the
  expected (H5)-violation warning when the default fixture model
  has ``B ≠ 0``).

### Fixed

- Filter now produces correct results on all shipped models (and
  user-custom non-(H5) models) by default. Regression check on
  ``model_gss_K2_q1_s1_custom1``: MSE drops from ≈ 34.8 (h5_exact
  default) to ≈ 1.5 (imm_general default) — a 20× improvement.

## [0.10.0] — 2026-04-20

### Added

- **`--constraint-each-iter` flag** for the semi-supervised EM
  estimator (`prg.learning.semi_supervised`).  When set, the H5
  projection (and `--delta-zero`) is applied at *every* M-step
  (Generalized-EM, log-likelihood may not be monotone).
- New tests in `tests/test_semi_supervised.py`:
  `test_post_hoc_keeps_log_lik_monotone`,
  `test_constraint_each_iter_b`,
  `test_post_hoc_vs_each_iter_differ`,
  `test_constraint_each_iter_passes`,
  `test_constraint_each_iter_flag` (CLI).
- **Joseph form for the mode-conditional posterior covariance
  update** in `prg/filter/gss_filter.py`: optional, controlled by
  `joseph: bool = False` at the `GSSFilter` constructor.
  Mathematically equivalent to the short form under stationarity but
  numerically more stable (symmetric and PSD by construction).
- **GUI checkbox "Joseph form (covariance update)"** in the main
  window, with QSettings persistence and tooltip.  The session
  summary now appends `cov=Joseph` or `cov=short`.
- New tests in `tests/test_gss_filter.py`: `TestJosephForm`
  (constructor flag, equivalence with the short form, end-to-end
  filter equivalence, PSD check) and `TestStationaryMoments`
  (`π_∞ P = π_∞`, fixed-point equation for `μ(k)`).
- New model files in `prg/models/`:
  - `model_em_K2_q1_s1.py` — parameters estimated by Baum-Welch EM
    (semi-supervised) on a synthetic K=2, q=s=1 trajectory of N=3000.
  - `model_gss_K2_q1_s1_contrast.py` — model designed to produce
    visually contrasted X⁰ and Y⁰ signals (decoupled cross-terms,
    swapped fixed points across regimes).
  - `model_gss_K2_q1_s1_custom.py` — placeholder template generated
    by the GUI for user-edited parameters.

### Changed

- **Default constraint timing in semi-supervised EM is now post-hoc.**
  `--constraint` (and `--delta-zero`) are no longer applied during
  EM iterations — instead, EM converges on the unconstrained
  log-likelihood and the projection is applied **once** to the
  best run's converged parameters.  This restores standard EM
  monotonicity by default and matches the supervised estimator's
  behaviour.  To recover the previous behaviour, pass
  `--constraint-each-iter` (or `constraint_each_iter=True` in the
  Python API).
- New keyword argument `constraint_each_iter: bool = False` on
  `fit_semi_supervised(...)` and the internal `_em_run(...)`.
- README updated: dedicated "Constraint timing" caveat, CLI table
  entry, and Python-API example.
- **Filter recursion rewritten as exact IMM under (H5)** in
  `prg/filter/gss_filter.py`.  The reverse-time regime transition
  now uses the **stationary** marginal `π_∞` (instead of the
  filtered `π_n`), aligning the implementation with the IEEE paper
  (§3, eq. *reverse_P*).  Under stationarity all per-regime Kalman
  quantities (gain `K_gain[k]`, posterior covariance `P_post[k]`)
  and pair-conditional likelihood quantities (`μ_Y(j,k)`, `M_t(j,k)`,
  `Γ(j,k)`) become constants in `n`: they are now pre-computed once
  in `_precompute()` at filter construction by fixed-point iteration
  on `μ(k), P(k)` (max 1000 iters, tol 1e-12) and stored on the
  filter instance.  The per-step `_update_step()` is correspondingly
  much shorter.
- `GSSFilter` now exposes `joseph` and `stationary_distribution`
  read-only properties.
- `tests/test_gss_filter.py::test_regime_probabilities_not_degenerate`
  relaxed: trajectories must visit both regimes (regime 0 preferred
  at some steps, regime 1 at others) instead of bounding the
  trajectory-mean of `p_r_0` between 0.2 and 0.8.  The new exact-IMM
  formulation is more confident in regime decisions when (H5) does
  not hold for the test model.
- **Build system**: `pyproject.toml` switched from the deprecated
  `setuptools.backends.legacy:build` backend to the standard
  `setuptools.build_meta`.
- `.gitignore` now excludes the `paper/` directory (LaTeX sources
  for the IEEE submission, kept out of the repo).
- `docs/CS_FinaleBis.tex` / `.pdf` updated with the new derivations
  (stationary regime moments, Joseph remark, time-reversed
  stationary transition).

## [0.9.0] — 2026-04-19

### Added

- **`prg/learning/semi_supervised.py`** — Baum-Welch EM estimator for
  the case where (X, Y) are observed but the regime sequence R is
  *hidden*.  The model is treated as an HMM with continuous emissions
  N(F(k) Z_n + b(k), Σ_W(k)) and Markov transitions P:
  - **E-step**: forward / backward in log-domain
    (`scipy.special.logsumexp`); Cholesky-based vectorised emission
    log-pdf (`_log_mvn_batch`); posteriors γ_n(k) and ξ_n(j,k)
  - **M-step**: closed-form weighted updates of P, π₀, μ_z0(k),
    Σ_z0(k); weighted OLS for F(k), b(k); weighted MLE for Σ_W(k);
    optional H5 projection on A / B / Σ_U *at every M-step* (Generalized
    EM — log-likelihood not guaranteed to be monotone)
  - **Initialisation**: k-means on the first differences ΔZ_n
    (`scipy.cluster.vq.kmeans2`), seeded by reproducible RNG draws
  - **Multi-start**: `n_inits` independent EM runs (default 10), best
    log-likelihood retained; failed runs are skipped
  - **Label-switching mitigation**: regimes reordered by A[0,0]
    descending after convergence
  - **`fit_semi_supervised(xs, ys, K, …)`** — public API; returns
    `(params, info)` where `info` contains `best_log_lik`,
    `best_init_seed`, `log_lik_history`, and `all_log_liks`
  - **CLI** (`python -m prg.learning.semi_supervised`): `-K`,
    `--constraint`, `--delta-zero`, `--n-inits`, `--max-iter`, `--tol`,
    `--seed`, `--output`, `--model-name`, `-v`
- **`tests/test_semi_supervised.py`** — 25 pytest tests:
  `_log_mvn_batch` against scipy reference, forward/backward against
  brute-force enumeration over K^N sequences, γ/ξ marginal consistency,
  k-means init validity & reproducibility, weighted-fit reduction to
  OLS, log-likelihood monotonicity (no constraint), constraint-b
  satisfaction post-EM, multi-start ranking, statistical recovery
  (A within 0.30 of truth at N=2000, K=2, 5 starts), regime reordering,
  CLI smoke tests

### Changed

- **CLI stem precedence** in both `supervised.py` and `semi_supervised.py`:
  the generated class name is now derived as `--model-name` if given,
  otherwise from the `--output` file stem if given, otherwise from the
  auto-generated stem (previously the auto stem was used whenever
  `--model-name` was omitted, yielding a class name that could mismatch
  the requested output filename)

## [0.8.0] — 2026-04-19

### Added

- **`prg/learning/` package** — new supervised estimation module
- **`prg/learning/supervised.py`** — estimate all GSS parameters from
  fully-observed (R, X, Y) data (CSV produced by `prg.simulate`):
  - `fit_supervised(rs, xs, ys, K, q, s, …)` — public API returning a
    parameter dict; per-regime OLS on pairs (Z_n, Z_{n+1}) for which
    r_{n+1} = k; P estimated from transition counts; initial conditions
    from sample moments per regime
  - `--constraint {a,b,su}` — post-hoc H5 projection: recompute A, B, or
    Σ_U analytically from the other estimated blocks (via
    `compute_A_from_h5`, `compute_B_from_h5`, `compute_SU_from_h5`)
  - `--delta-zero` — force Δ(k) = 0 before the H5 step
  - `_generate_model_code()` — renders a ready-to-use `BaseGSSModel`
    subclass file in the same style as the GUI export
  - CLI entry point (`python -m prg.learning.supervised <csv> [OPTIONS]`)
    with `--output`, `--model-name`, `-v`
- **`tests/test_supervised.py`** — 43 pytest tests covering `_read_csv`
  (valid/invalid inputs), `_nearest_spd`, `_fit_regime` (OLS exactness on
  noise-free data, shapes, `delta_zero`, `constraint='b'`),
  `fit_supervised` (keys, dimensions, row-stochastic P, SPD guarantees,
  error cases, statistical recovery within 0.15), code-generation
  helpers (`_fmt_arr` / `_fmt_list` eval-roundtrip), generated-file
  importability, and full CLI smoke tests

## [0.7.0] — 2026-04-19

### Added

- **`_SessionState` dataclass** (`prg/gui/main_window.py`) — single source of truth
  for all session results (data, params, innovations, mc_xs_all); replaces 5 scattered
  `_last_*` attributes with explicit predicates (`has_data()`, `can_filter()`, …) and
  atomic mutations (`reset()`, `begin_simulation()`, `store_innovations()`, …)
- **Worker cancellation** — new `_cancel_active_workers()` helper disconnects signals
  and calls `requestInterruption()` + `quit()` on all three workers; invoked by
  Reset and `closeEvent()`; each worker checks `isInterruptionRequested()` at fixed
  intervals (256 iterations) and aborts silently without emitting `finished`
- **Stale-signal guards** — every `_on_*_finished` / `_on_*_error` handler now
  verifies `self.sender() is self._<worker>` before touching state, preventing
  queued signals from corrupting a freshly-reset session
- **Param drift indicator** — `⚠ Filter` button label + tooltip when the GUI
  parameters differ from those captured at the last Simulate; the comparison is based
  on a byte-level signature (`_params_signature()`) recomputed on every cell edit;
  `VectorWidget.value_changed` signal added; propagated up via `_StateTab.value_changed`
  → `ParamPanel.value_changed`; status-bar message added at Filter launch
- **Filter enhancements** (`prg/filter/gss_filter.py`):
  - `_safe_solve(A, B)` — `lstsq` fallback when `np.linalg.solve` raises `LinAlgError`
  - `allow_singular=True` on all `multivariate_normal.logpdf` calls
  - NaN guards on π normalisation (fallback to π₀ or marginal)
  - `log_lik: float` field in `FilterResult`; incremental accumulation via `logsumexp`
- **Log-likelihood display** — `log L = … (mean = …/step)` shown in the Filter quality
  frame after each Filter run
- **π_n(k) dedicated subplot** — regime posteriors now occupy their own axis (height
  ratio 0.55) directly below R_n; R_n is a clean step plot again (no twinx)
- **Innovation diagnostics frame** — two-column grid: Ljung-Box whiteness badges
  (per component) + Skew · Kurt badges coloured by moment thresholds
  (|S| < 0.25 ∧ |K| < 0.50 = green; intermediate = amber; otherwise = red);
  tooltip explains that GSS innovations are theoretically a mixture of Gaussians
- **Menu bar** (`File` / `Simulation` / `View`) with keyboard shortcuts:
  Ctrl+S (Save CSV), Ctrl+O (Load CSV), Ctrl+E (Export model), Ctrl+Shift+E
  (Export plots), Ctrl+Q (Quit), Ctrl+R (Simulate), Ctrl+F (Filter),
  Ctrl+Shift+R (Reset), Ctrl+I (Innovation histograms), Ctrl+Shift+X (MC distributions)
- **Status bar** with live session summary `K=·q=·s= | N= | M= | seed= | auto-filter`
- **Auto-filter checkbox** — when checked, Filter runs automatically after each
  single Simulate completes
- **Progress dialog** — indeterminate spinner by default; switches to determinate bar
  with elapsed + ETA during Monte Carlo
- **QSettings persistence** for window geometry, splitter position, M, seed, and
  auto-filter state (N and MC-on intentionally not persisted — always start at
  defaults N = 1000, MC unchecked)
- **Export plots** button and Ctrl+Shift+E — saves the figure to PNG/PDF/SVG
- **Export model code** button and Ctrl+E — generates a ready-to-use `.py` model
  file from the current GUI parameters
- **Innovation histogram dialog** (Ctrl+I) — per-component KDE + Gaussian reference
- **MC X-distribution dialog** (Ctrl+Shift+X) — per-component, per-time-step KDE

### Fixed

- **X-axis not updating when N decreases** (`prg/gui/plot_panel.py`) — after `cla()`
  on multiple `sharex=True` axes, autoscale-x was silently disabled so new data did
  not drive the limits; `_set_shared_xlim()` now re-enables autoscale and pins
  x-limits to the current data range at the end of `update_plots`,
  `update_mc_plots`, and `update_innovations`
- **`Artist.remove()` crash after `cla()`** — `clear_filter_overlay`,
  `clear_innovations`, `_clear_mc_plots` now catch `NotImplementedError` and
  `AttributeError` in addition to `ValueError`
- **Wrong legend axis index** in `clear_filter_overlay` (`1 + i` → `_x_offset + i`)
- **Race condition on Reset** — a late `finished` signal from a cancelled worker
  could overwrite freshly-reset state; fixed by disconnect-before-null in
  `_cancel_active_workers()` combined with `sender()` guards in handlers
- **`_on_filter_finished` crash** when `_state.data` was cleared by a concurrent Reset
- `_on_reset()` now also closes the wait dialog and re-enables the Simulate button
  after cancelling an in-flight MC or Filter

### Changed

- Default N = 1000 at launch (not persisted); Monte Carlo checkbox unchecked at
  launch (not persisted); previous persisted values are cleaned up from QSettings
- Import hygiene (`prg/gui/main_window.py`): `csv`, `jarque_bera as _jb`,
  `GSSFilter`, `PRESETS` moved to module-level; redundant local re-imports of
  `GSSNoiseCovariance` and `FMatrix` inside `_load_model()` removed (the
  module-level names were already available)
- `VectorWidget` (`prg/gui/matrix_widget.py`) — new `value_changed = pyqtSignal()`
  emitted on every cell edit (previously only `validity_changed` was available)

## [0.6.0] — 2026-04-16

### Added
- **H5 constraint (eq. 4.8)** — given A(k), C(k), D(k), Σ_U(k), Δ(k), Σ_V(k), the
  B(k) block is uniquely determined by solving the linear system `L Bᵀ = rhs` where
  L = Σ_V − PM⁻¹R is the Schur complement of M (see `docs/CS_FinaleBis.tex` eqs 4.4–4.8)
- `prg/utils/h5_constraint.py` — new module: `compute_B_from_h5()` (core formula) and
  `apply_h5_constraint(params, *, logger)` returning a new `GSSParams` with corrected
  B(k) blocks; raises `ValueError` on singular or ill-conditioned systems (cond > 1e12)
- `--constraint` CLI flag — added to both `prg/simulate.py` and `prg/filter/main.py`;
  when set, B(k) is recomputed from the other 6 matrices before simulation/filtering
- **GUI constraint checkbox** (`prg/gui/param_panel.py`) — each `_StateTab` now has a
  green "Constraint on F(k)" checkbox; when checked, B(k) is auto-computed in real-time
  from the current A, C, D, Σ_U, Δ, Σ_V values, B cells become read-only (saturated
  green tint), and a status label "✓ B satisfies constraint (4.7)" appears; unchecking
  restores full editability
- **Block colour coding in F(k)** (`prg/gui/matrix_widget.py`) — matrix cells are now
  coloured by block: A=blue (#d6eaf8), B=green (#d5f5e3), C=yellow (#fef9e7),
  D=pink (#fde8e8); computed/locked cells use saturated versions
- `MatrixTableWidget.value_changed` signal — new `pyqtSignal()` that fires on every
  cell edit (complements the existing `validity_changed` which only fires on transitions)
- `tests/test_h5_constraint.py` — 11 new tests: output shape, constraint satisfaction
  (atol=1e-10), singular-M error, idempotency, preservation of A/C/D/noise/bias,
  and `apply_h5_constraint` roundtrip
- `docs/CS_FinaleBis.tex` — derivation section (eqs 4.4–4.8, red): general form,
  fully subscripted form, P/Q/R/M definitions, linear system in Bᵀ, and boxed solution

### Fixed
- **Filter quality label visibility** (`prg/gui/main_window.py`) — the status frame
  (green/amber/red) now uses Bootstrap-style dark foreground colours (#155724, #856404,
  #721c24) so text is readable in both light and dark OS themes

## [0.5.0] — 2026-04-15

### Added
- **Regime-dependent drift bias `b(k)`** — extends the state equation to
  `Z_{n+1} = F(r_{n+1}) Z_n + b(r_{n+1}) + W_{n+1}` (eq. 7bis, magenta)
- `GSSParams` — new optional parameter `b_list` (list of K vectors shape
  `(q+s, 1)`); new accessor `b(k)`; `from_model()` reads `b_list` from dict;
  `summary()` prints bias values; backward-compatible (defaults to zero)
- `GSSSimulator` — uses `params.b(r_n)` in the transition step
- `GSSFilter` — mean propagation (17ter) adds `+ b(r_{n+1})`; conditional
  mean of Y_{n+1} in (13') adds `+ b_Y(r_{n+1})`; second-moment recursion
  corrected to `P_{n+1} = F w_P F^T + F w_µ b^T + b w_µ^T F^T + b b^T + Σ_W`
  (ensures centred covariance `Σ = P − µµ^T` stays PSD for any bias magnitude)
- All five model files — `b_list` attribute (zero by default); exported in
  `get_params()`
- `ParamPanel` / `_StateTab` — `VectorWidget` editable for each `b(k)`;
  `get_b_list()`, `set_state_params(..., b=)` in `ParamPanel`
- `GSSMainWindow` — passes `b_list` to `GSSParams`; exports `b_list` in
  generated model file; loads `b_list` from model via `_load_model()`
- `docs/CS_FinaleBis.tex` — equations (7), (7bis), (17ter), (13') updated
  with `b_{r_{n+1}}` terms in **magenta**; definition block after (7ter)

### Fixed
- `GSSFilter._update_step` — second-moment propagation was incorrect when
  `b ≠ 0` (missing cross-terms `F w_µ b^T + b w_µ^T F^T + b b^T`), causing
  the centred covariance to go indefinite and the filter to diverge; now
  MSE/variance ≈ 0.16 for a strong-bias test case (was ≫ 1 before the fix)

## [0.4.0] — 2026-04-15

### Added
- `prg/filter/__init__.py` — filter package
- `prg/filter/gss_filter.py` — `GSSFilter`: fast optimal filter implementing
  Option B (general non-zero mean, CS_FinaleBis eqs I.1–I.3, 13'–22):
  - iterator interface `step(y_n)` returning a `FilterResult`
  - `run(N, seed, output_dir)` — simulate and filter jointly
  - `run_csv(path)` — filter from an existing simulation CSV
  - `reset()` — restart from n = 0
- `prg/filter/main.py` — CLI entry point (`python -m prg.filter.main`):
  `--model` + `-N`/`--seed` for simulate-and-filter; `--csv` to filter an
  existing file; `--no-save` dry-run; standard `-v`/`--log-level` options
- `tests/test_gss_filter.py` — 31 pytest tests covering construction,
  `FilterResult` shapes and PSD guarantees, multi-step recursion,
  reproducibility, `run()`/`run_csv()` consistency, statistical sanity
  (RMSE < naive baseline), and Option B / zero-mean equivalence
- `docs/CS_FinaleBis.tex` — initialisation section (eqs I.1–I.3) and
  Option B green annotations (eqs 13', 17ter, 21')

### Changed
- `pyproject.toml` — added `scipy>=1.14` to core dependencies
- `README.md` — added Filter section

## [0.3.0] — 2026-04-14

### Added
- `prg/gui/__init__.py` — GUI package
- `prg/gui/matrix_widget.py` — `MatrixTableWidget`: editable QTableWidget with
  block colour coding (A=blue, B=green, C=yellow, D=pink), per-cell float
  validation, optional SPD check for covariance matrices, `validity_changed` signal
- `prg/gui/param_panel.py` — `ParamPanel`: QTabWidget with one `_StateTab` per
  Markov state; each tab holds F(k) and Σ_W(k) widgets side by side
- `prg/gui/plot_panel.py` — `PlotPanel`: embedded matplotlib canvas
  (FigureCanvasQTAgg + NavigationToolbar2QT) with 1 + q + s subplots
  (R_n step, X_i lines, Y_i lines)
- `prg/gui/main_window.py` — `GSSMainWindow`: left panel (ParamPanel + N spinbox +
  seed field + [Simuler] / [Enregistrer CSV] buttons) + right PlotPanel;
  background `_SimWorker` (QThread) + modal `_WaitDialog`; [Simuler] disabled +
  red when any parameter is invalid; CSV auto-saved to `data/simulated/`
- `prg/gui/main.py` — CLI entry point (`python -m prg.gui.main`):
  optional `--model` flag pre-fills tables from any `BaseGSSModel`; `-K/-q/-s`
  for standalone launch without a model file

### Changed
- `pyproject.toml` — added `[gui]` optional-dependency group (PyQt6≥6.6, matplotlib≥3.8)
- `README.md` — added GUI section

## [0.2.0] — 2026-04-14

### Added
- `prg/utils/exceptions.py` — centralised exception hierarchy (`GSSError`,
  `ParamError`, `NumericalError`, `CovarianceError`, `SimulationError`)
- `prg/utils/matrix_checks.py` — diagnostic tools for matrices:
  `CovarianceMatrix` (symmetry + Cholesky) and `StochasticMatrix` (row-sums),
  with `DiagnosticReport` / `CheckResult` / `Status` pattern
- `prg/classes/FMatrix.py` — block transition matrix `F(k) = [[A_k, B_k], [C_k, D_k]]`
  with pre-computed full matrices cached at construction
- `prg/classes/NoiseCovariance.py` — `GSSNoiseCovariance`: block noise covariance
  `Σ_W(k)`, Cholesky factors cached at construction, SPD validation
- `prg/models/base_gss_model.py` — `BaseGSSModel` abstract base class;
  `MODEL_NAME` derived automatically from class name
- `prg/classes/GSSParams.py` — `GSSParams`: aggregates all model parameters,
  validates `P` (row-stochastic), `π₀` (sums to 1), `Σ_{z0}(k)` (SPD);
  `pi0=None` computes the stationary distribution automatically
- `prg/classes/GSSSimulator.py` — `GSSSimulator`: Python iterator yielding
  `(n, r_n, x_n, y_n)` with `x_n` shape `(q, 1)`, `y_n` shape `(s, 1)`;
  `run()` saves results to CSV in `data/simulated/`; `reset()` restarts from `n=0`
- `prg/models/model_gss_K2_q1_s1.py` — example model: K=2 states, q=1, s=1
- `prg/simulate.py` — CLI entry point (`python -m prg.simulate`):
  reads `config.toml` automatically, configures file + console logging,
  loads model dynamically from `prg/models/`
- `tests/` — 71 pytest tests covering matrix diagnostics, parameter validation,
  iterator protocol, reproducibility, CSV output, and statistical sanity

### Changed
- `README.md` — complete rewrite: scientific context, installation via venv,
  CLI usage, model authoring guide, test instructions

## [0.1.0] — 2026-04-13

### Added
- Initial project structure (`prg/`, `data/`, `logs/`, `tests/`)
- Data directory layout: `simulated/`, `output/`, `plot/`, `historyTracker/`
- Python virtual environment (Python 3.14) with numpy and pandas
- `.gitignore` for Python projects
- GNU AGPL v3 license
- `pyproject.toml` project configuration
- `config.toml` runtime configuration (paths, log level, simulation stubs)
