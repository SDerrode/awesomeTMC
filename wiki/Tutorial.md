# Tutorial — A complete simulate → filter → learn cycle

This tutorial walks through one full cycle on a built-in 2-regime,
scalar GSS model. Each command takes < 1 s.

## 1. Simulate a trajectory

```bash
awesometmc-simulate -m model_gss_K2_q1_s1 -N 1000 --seed 42 \
    -o data/simulated/simulated_model_gss_K2_q1_s1_N1000_seed42.csv
```

This writes the CSV with columns `n, r, x_0, y_0`.

## 2. Run the filter

```bash
awesometmc-filter -m model_gss_K2_q1_s1 \
    data/simulated/simulated_model_gss_K2_q1_s1_N1000_seed42.csv
```

Prints the errors of each filter and writes a sibling CSV (`…_filtered.csv`) with the filtered means
\(\hat x_n = \mathbb{E}[X_n \mid Y_{1:n}]\), posterior variances and
regime probabilities.

## 3. Learn parameters back from the simulation

```bash
# Supervised (R is in the CSV)
python -m awesometmc.learning.supervised \
    data/simulated/simulated_model_gss_K2_q1_s1_N1000_seed42.csv \
    --constraint ab --output awesometmc/models/model_learned_K2.py

# Semi-supervised (ignores the r column, recovers regimes by EM)
python -m awesometmc.learning.semi_supervised \
    data/simulated/simulated_model_gss_K2_q1_s1_N1000_seed42.csv \
    -K 2 --constraint ab --n-inits 5 --output awesometmc/models/model_em_K2.py
```

Both write a Python file containing a `BaseGSSModel` subclass with
the estimated parameters. Without `--output` it goes to the current directory, and an
existing file is not overwritten.

The CSV has one row per time step: a column `n` that goes up by 1, the regimes `r` from 0
(supervised only), `x_0 …` and `y_0 …`, with no missing value.

## 4. Refilter with the learned model

```bash
awesometmc-filter -m model_learned_K2 \
    data/simulated/simulated_model_gss_K2_q1_s1_N1000_seed42.csv
```

Compare the resulting MSE against the oracle filter (step 2) — this is
exactly the type of comparison §6.3 of the paper does at scale.

## 5. Use the Python API

```python
from awesometmc.classes.GSSParams import GSSParams
from awesometmc.models.model_gss_K2_q1_s1 import ModelGss_K2_q1_s1
from awesometmc.filter import GSSFilter
import numpy as np

params = GSSParams.from_model(ModelGss_K2_q1_s1())
filt   = GSSFilter(params, mode="ngh_kf")     # or "gpb2"

# Process a stream of observations (one at a time)
for y in observations:                            # y shape (s,) or (s,1)
    res = filt.step(y)
    print(res.E_x.ravel(), res.pi)               # E[X_n|Y], P(R_n|Y)
```

## 6. Plot innovations and check whiteness

```python
import numpy as np
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox   # in the [paper] extra

# Collect innovations during a run
innov = []
for y in observations:
    res = filt.step(y)
    innov.append(res.innovation)
innov = np.asarray(innov).squeeze()

# Whiteness test (good filter ↔ p > 0.05)
print(acorr_ljungbox(innov, lags=[20], return_df=True))
print(jarque_bera(innov))                          # mixture-of-Gaussians: kurtosis ≠ 0 expected
```

## 7. Try the GUI

```bash
pip install -e ".[gui]"
python -m awesometmc.gui.main -K 2 -q 1 -s 1
```

The GUI lets you tweak the parameters, simulate, filter, and visualise
everything from the previous steps interactively. See
[GUI-Guide](GUI-Guide).

## Next

- [Paper-Reproduce](Paper-Reproduce) — reproduce all paper experiments
- [API-Overview](API-Overview) — module and class reference
