# Command-line tools

Installing the package puts six commands on the `PATH`. They work from any directory
and only read and write the files they are given. `--help` lists the options of each;
`--json` prints the result as JSON instead of a table, for scripts.

| Command | Purpose |
|---|---|
| [`awesometmc-models`](#awesometmc-models) | the models that `--model` accepts by name |
| [`awesometmc-check`](#awesometmc-check) | AB constraint, family and exactness domains of a model |
| [`awesometmc-simulate`](#awesometmc-simulate) | simulate a model, write a CSV file |
| [`awesometmc-filter`](#awesometmc-filter) | filter the observations of a CSV file |
| [`awesometmc-compare`](#awesometmc-compare) | compare the filters over several simulated sequences |
| [`awesometmc-gui`](#awesometmc-gui) | the graphical interface |

The commands are thin wrappers around the library, in
[`awesometmc/cli.py`](api/cli.md); they implement no algorithm of their own.

## Choosing a model

Every command except `awesometmc-models` and `awesometmc-gui` takes `--model` (`-m`):

- a model of the paper's simulation study: `M1` (K = 2, q = 1, s = 1), `M2`
  (K = 2, q = 2, s = 2), `M3` (K = 3, q = 1, s = 1), all AB-constrained;
- a module of `awesometmc/models/`, such as `model_gss_K2_q1_s1` (list them with
  `awesometmc-models`);
- the path of a `.py` file defining a subclass of `BaseGSSModel`
  (see [Your own model](quickstart.md#your-own-model)).

`--constraint` enforces the AB constraint before anything else: \(A(k)\) and \(B(k)\)
are recomputed as \(\Delta(k)\Sigma_V(k)^{-1}C(k)\) and \(\Delta(k)\Sigma_V(k)^{-1}D(k)\)
([`apply_AB_constraint`](api/constraints.md)).

## The filters

| Name | Filter | Cost per step |
|---|---|---|
| `exact` | exact constant-gain filter, `GSSFilter(mode="ngh_kf")`; requires the AB constraint | \(O(K^2)\), no covariance recursion |
| `gpb2` | generalised pseudo-Bayesian filter of order 2, [`gpb2_filter`](api/reference-filters.md) | \(K^2\) Kalman updates |
| `imm` | interacting multiple model filter, [`imm_filter`](api/reference-filters.md) | \(K\) Kalman updates |
| `rbpf` | Rao-Blackwellised particle filter, [`rbpf_filter`](api/reference-filters.md) (`--particles`, 200 by default) | one Kalman update per particle |
| `kalman` | one pairwise Kalman filter on the regime-averaged model, [`single_kalman_filter`](api/reference-filters.md): ignores the switches | one Kalman update |
| `oracle` | Kalman filter that knows the true regimes, [`oracle_filter`](api/reference-filters.md): a lower bound on the error, not a usable filter (`awesometmc-compare` only) | one Kalman update |

The reference filters start from the stationary law
([`with_stationary_init`](api/reference-filters.md)), which is the initial law of the
exact filter. Without it, a reference filter differs from the exact filter during the
initial transient even on a model where it is exact; with it, GPB2 on its exactness
domain reproduces the exact filter to machine precision from the first step.

`--filters` takes a comma-separated list, `all` (every applicable filter) or `auto`
(`exact` when the AB constraint holds, plus `gpb2` and `imm`). Asking for `exact` on a
model that violates the constraint is an error; `all` and `auto` then leave it out.

## awesometmc-models

```console
$ awesometmc-models
name                         K  q  s  p  AB   description
---------------------------  -  -  -  -  ---  --------------------------------------------------
M1                           2  1  1  0  yes  reference model M1 (K=2, q=1, s=1), AB-constrained
M2                           2  2  2  0  yes  reference model M2 (K=2, q=2, s=2), AB-constrained
...
model_gss_K2_q1_s1_consigne  2  1  1  1  yes  K=2, q=1, s=1 — Consigne (exogenous input)
```

`p` is the dimension of the exogenous input (0 for an autonomous model).

## awesometmc-check

```console
$ awesometmc-check --model M1
model            M1  (K=2, q=1, s=1, p=0)
AB constraint    holds  (max relative block residual 0.000e+00, regime 0, block A)
family           CGOMSM2
exact filter     available (mode ngh_kf, gpb2)
IMM exact        False  (residual 2.457e-01)
GPB2 exact       True  (residual 1.301e-16)
constant gain    True
assumption (G)   True
```

The AB test is the block test of [`ab_residual_max`](api/constraints.md): the largest
relative residual of \(A(k) - M(k)C(k)\) and \(B(k) - M(k)D(k)\),
\(M(k) = \Delta(k)\Sigma_V(k)^{-1}\), over the regimes, compared with \(10^{-6}\). The
family is CGOMSM2 when [`validate_ngh_msm`](api/constraints.md) finds no issue, CGOMSM1
when \(C(k) = 0\) for every regime. The exact filter line gives the modes of `GSSFilter`
that are exact on the model. The exactness domains are those of
[`exactness_domains`](api/constraints.md): IMM is exact iff \(C(k) = 0\) for every
regime, GPB2 iff \(C(k)(A(j) - M(j)C(j)) = 0\) for every pair \((j, k)\), the constant-gain
filter iff the AB constraint holds — under the non-degeneracy assumption (G).

**Exit status**: 0 when the AB constraint holds, 1 otherwise (2 for a usage error), even
if another exact filter applies, so that a script can test a model:
`awesometmc-check -m my_model.py && echo AB`.

## awesometmc-simulate

```bash
awesometmc-simulate --model M2 -N 1000 --seed 0 -o m2.csv
awesometmc-simulate --model model_gss_K2_q1_s1_consigne -N 500 --input "sin(50)"
```

Writes the columns `n, r, x_0 … x_{q-1}, y_0 … y_{s-1}` (and `u_0 … u_{p-1}` with an
input), one row per time step, to `--output` (by default
`simulated_<model>_N<N>_seed<seed>.csv` in the current directory). The same seed gives the
same file.

| Option | Default | |
|---|---|---|
| `-N` | 1000 | number of time steps |
| `--seed` | 0 | random seed |
| `--input` | none | exogenous input, for a model with \(p > 0\): `zeros`, `ones`, `gaussian(std)`, `step(n0)`, `ramp(slope)`, `sin(period)`, `square(period)`, `const(a,b,...)` or a CSV path |
| `--output`, `-o` | see above | output CSV |

## awesometmc-filter

```bash
awesometmc-filter --model M1 m1.csv                         # exact, gpb2, imm
awesometmc-filter --model M1 m1.csv --filters all -o out.csv
awesometmc-filter --model my_model.py flows.csv --y-columns discharge --filters gpb2,imm
```

Reads the observations from the columns `y_0 … y_{s-1}` (`--y-columns` for other names)
and, for a model with an exogenous input, the input from `u_0 … u_{p-1}`
(`--u-columns`). The observations must be complete (no missing value). When the file also
holds the true state `x_0 …` and regimes `r` — a file written by `awesometmc-simulate` —
the command reports the mean squared error of \(X\) and the error rate of the most probable
regime, as `regime_error_rate` and, after the best renumbering of the regimes, as
`regime_error_relabelled`: read the second one for a model learned without the regimes, whose
numbering is arbitrary. It always reports the largest deviation from the exact filter (when `exact` is run)
and the running time.

The output CSV (`--output`, by default `<data>_filtered.csv` next to the data) has the
column `n` and, for each filter `f`:

| Column | Content |
|---|---|
| `f_E_x_i` | filtered mean \(\mathbb{E}[X_{n,i} \mid Y_{1:n}]\) |
| `f_V_x_i` | posterior variance \(\mathrm{Var}(X_{n,i} \mid Y_{1:n})\) |
| `f_p_r_k` | regime probability \(p(R_n = k \mid Y_{1:n})\) (not for `kalman`) |

## awesometmc-compare

```bash
awesometmc-compare --model M1 -N 500 --seeds 10
awesometmc-compare --model model_gss_K2_q2_s1 --filters auto --no-oracle -o per_seed.csv
```

Simulates `--seeds` sequences (seeds `--seed`, `--seed + 1`, …), runs the filters on each
and prints, per filter, the mean ± standard deviation over the seeds of the MSE of \(X\),
of the regime error rate and of the running time, and the largest deviation from the exact
filter over all the sequences. A difference between two filters smaller than the standard
deviation does not separate them. `--output` writes the per-seed results.

| Option | Default | |
|---|---|---|
| `-N` | 500 | time steps per sequence |
| `--seeds` | 5 | number of sequences |
| `--seed` | 0 | first seed |
| `--filters`, `-f` | `all` | see [The filters](#the-filters) |
| `--no-oracle` | off | do not run the oracle |
| `--particles` | 200 | RBPF particles |
| `--input` | none | exogenous input (as for `awesometmc-simulate`) |

## awesometmc-gui

Launches the PyQt6 interface (parameter editor, simulation, filtering, Monte Carlo,
diagnostics). It needs the `[gui]` extra:

```bash
pip install "awesomeTMC[gui]"
awesometmc-gui -K 2 -q 1 -s 1
awesometmc-gui --model model_gss_K2_q1_s1
```

## Other entry points

The modules also have `python -m` entry points, which read `config.toml` and write their
files under `data/` and `logs/`: `python -m awesometmc.learning.supervised`,
`python -m awesometmc.learning.semi_supervised`, and the paper experiments of
[Reproducing the paper](reproduce.md).
