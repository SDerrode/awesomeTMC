# awesomeTMC

**Triplet Markov chains for fast exact filtering in Gaussian Markov switching systems.**

awesomeTMC simulates Gaussian switching state-space models and filters them. Its
central algorithm is an exact optimal filter whose cost is **linear** in the number of
observations, for the models that satisfy a closed-form structural condition, the
**AB constraint**. It also provides the classical approximate filters (IMM, GPB2,
Rao-Blackwellised particle filter), exact smoothers, parameter estimation, a graphical
interface and [command-line tools](cli.md).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23081190.svg)](https://doi.org/10.5281/zenodo.23081190)
&nbsp; `pip install awesomeTMC` &nbsp; Python 3.11 to 3.14 &nbsp; AGPL-3.0-or-later

## The model

A regime \(R_n \in \{0, \dots, K-1\}\) follows a Markov chain with transition matrix
\(P\); given the regime, the pair \(Z_n = (X_n, Y_n)\) of a hidden state
\(X_n \in \mathbb{R}^q\) and an observation \(Y_n \in \mathbb{R}^s\) follows

\[
Z_{n+1} = F(R_{n+1})\, Z_n + W_{n+1},
\qquad
F(k) = \begin{bmatrix} A(k) & B(k) \\ C(k) & D(k) \end{bmatrix},
\qquad
\Sigma_W(k) = \begin{bmatrix} \Sigma_U(k) & \Delta(k) \\ \Delta(k)^{\top} & \Sigma_V(k) \end{bmatrix}.
\]

The goal is \(\mathbb{E}[X_n \mid Y_{1:n}]\) and \(p(R_n \mid Y_{1:n})\). In general
the exact filter has a cost exponential in \(n\) (one Gaussian per regime path), and
one uses approximations.

## The AB constraint

The exact filter is linear-time when, for every regime \(k\),

\[
A(k) = \Delta(k)\, \Sigma_V(k)^{-1} C(k),
\qquad
B(k) = \Delta(k)\, \Sigma_V(k)^{-1} D(k).
\]

Under this constraint the pair \((R_n, Y_n)\) is itself a Markov chain:
\(p(R_n \mid Y_{1:n})\) follows from a forward recursion and \(\mathbb{E}[X_n \mid Y_{1:n}]\)
in closed form, with no covariance recursion. The models of this family with
\(C \neq 0\) are called **CGOMSM2** in the paper, those with \(C = 0\) **CGOMSM1**
(earlier releases said NGH-MSM and CGO-MSM; the API keeps that spelling in
`NGHMSMParams`, `validate_ngh_msm` and the filter mode `"ngh_kf"`).

`awesometmc-check --model <model>` (or
[`ab_residual_max`](api/constraints.md)) tells whether a model satisfies the
constraint, and on which exactness domains of the IMM and GPB2 filters it lies.

## Where to go next

| | |
|---|---|
| [Installation](installation.md) | PyPI, extras, development install |
| [Getting started](quickstart.md) | simulate, filter and compare in a few commands or lines of Python |
| [Command-line tools](cli.md) | `awesometmc-simulate`, `-filter`, `-compare`, `-check`, `-models`, `-gui` |
| [Reproducing the paper](reproduce.md) | the tables and figures of Section V |
| [API reference](api/models.md) | generated from the docstrings |

## Papers

The library accompanies two papers:

- S. Derrode, C. Fernandes, U. Hubert-Almuzara, F. Lehmann and W. Pieczynski,
  *On a New Family of Models for Exact Fast Filtering in Gaussian Markov Switching
  Systems* (preprint, 2026) — the exact filter and the AB constraint;
  see [Reproducing the paper](reproduce.md).
- F. Lehmann and S. Derrode, *When Are the IMM and GPB2 Filters Exact? A Complete
  Characterization in Pairwise Markov Switching Models* (in preparation, 2026) — the
  exactness domains of the collapse filters.

See [Citing](citing.md) for the BibTeX entries.
