# Getting started

This page runs one complete cycle — check a model, simulate it, filter the
observations, compare the filters — first with the [command-line tools](cli.md),
then with the Python API. Every step takes a few seconds at most.

## From the command line

```bash
# 1. the models the library ships, and whether they satisfy the AB constraint
awesometmc-models

# 2. the AB constraint and the exactness domains of the paper model M1
awesometmc-check --model M1

# 3. simulate 1000 steps: columns n, r, x_0, y_0
awesometmc-simulate --model M1 -N 1000 --seed 0 -o m1.csv

# 4. filter the observations y_0 with the exact filter and three reference filters
awesometmc-filter --model M1 m1.csv --filters exact,gpb2,imm,rbpf -o m1_filtered.csv

# 5. compare the filters over 10 simulated sequences
awesometmc-compare --model M1 -N 500 --seeds 10
```

Step 4 prints, for each filter, the mean squared error of \(X\) (the file holds the true
state), the error rate of the most probable regime, the largest deviation from the exact
filter and the running time. M1 satisfies the AB constraint and lies on the exactness
domain of GPB2: started from the stationary law, GPB2 reproduces the exact filter to
machine precision (a deviation around 1e-16), while IMM and the particle filter are
approximations.

To filter your own data, put the observations in columns `y_0 … y_{s-1}` of a CSV file
(or name them with `--y-columns`), and give a model of the library or your own model file
(see below).

## With Python

```python
import numpy as np
from awesometmc.classes import GSSParams, GSSSimulator
from awesometmc.experiments.models_paper import get_params
from awesometmc.experiments.reference_filters import gpb2_filter, with_stationary_init
from awesometmc.filter import GSSFilter
from awesometmc.utils.ab_constraint import ab_residual_max


class Model:                      # any object with get_params() -> dict
    def get_params(self):
        return get_params("M1")


params = GSSParams.from_model(Model())
print(ab_residual_max(params))    # (0.0, (0, 'A')): the AB constraint holds

# simulate
rows = list(GSSSimulator(params, N=1000, seed=0))          # (n, r, x, y) tuples
X = np.vstack([x.ravel() for _, _, x, _ in rows])
Y = np.vstack([y.ravel() for _, _, _, y in rows])

# exact filter, one observation at a time
filt = GSSFilter(params, mode="ngh_kf")
E_exact = np.vstack([filt.step(y).E_x.ravel() for y in Y])

# a reference filter, started from the same (stationary) law
E_gpb2, Var_gpb2, pi_gpb2, loglik = gpb2_filter(with_stationary_init(params), Y)

print(np.mean((X - E_exact) ** 2), np.max(np.abs(E_gpb2 - E_exact)))
```

`GSSFilter.step` returns a [`FilterResult`](api/filtering.md) with the filtered mean
`E_x`, the posterior covariance `Var_x`, the regime probabilities `pi`, the innovation and
the incremental log-likelihood.

## Your own model

A model is a subclass of [`BaseGSSModel`](api/models.md) whose class attributes hold the
blocks of every regime:

```python
import numpy as np
from awesometmc.models.base_gss_model import BaseGSSModel


class ModelMyGSS(BaseGSSModel):
    K, q, s = 2, 1, 1
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    A_list = [...]             # K arrays (q, q)
    B_list = [...]             # K arrays (q, s)
    C_list = [...]             # K arrays (s, q)
    D_list = [...]             # K arrays (s, s)
    Sigma_U_list = [...]       # K arrays (q, q), SPD
    Delta_list = [...]         # K arrays (q, s)
    Sigma_V_list = [...]       # K arrays (s, s), SPD
    pi0 = None                 # None: stationary law of P
    mu_z0_list = [...]         # K arrays (q+s, 1)
    Sigma_z0_list = [...]      # K arrays (q+s, q+s), SPD

    def get_params(self) -> dict:
        return {k: getattr(self, k) for k in (
            "K", "q", "s", "P", "A_list", "B_list", "C_list", "D_list",
            "Sigma_U_list", "Delta_list", "Sigma_V_list",
            "pi0", "mu_z0_list", "Sigma_z0_list",
        )}
```

Saved as `my_model.py`, it is accepted by every command (`--model my_model.py`).
To make it AB-constrained, compute \(A(k), B(k)\) with
[`compute_AB`](api/constraints.md), or pass `--constraint` on the command line
([`apply_AB_constraint`](api/constraints.md) in Python).

## Further examples

The notebooks of the repository,
[`notebooks/`](https://github.com/SDerrode/awesomeTMC/tree/main/notebooks), give a
filtering quickstart, a comparison of the filters and an example of fuzzy switching
models.
