# Installation

## The package

```bash
python3 -m venv .venv            # any Python >= 3.11
source .venv/bin/activate
pip install awesomeTMC
```

The distribution is called `awesomeTMC`; the package it installs is imported as
`awesometmc` (`from awesometmc.filter import GSSFilter`). Installing it also puts the
[command-line tools](cli.md) on the `PATH`.

Optional extras:

| Extra | What it adds |
|---|---|
| `[gui]` | PyQt6 and matplotlib, for the graphical interface `awesometmc-gui` |
| `[paper]` | matplotlib, statsmodels, scikit-learn, yfinance… for the paper experiments |
| `[dev]` | the test suite's dependencies (pytest, pytest-qt, ruff, mypy) |
| `[docs]` | this site's dependencies (MkDocs, Material, mkdocstrings) |

```bash
pip install "awesomeTMC[gui]"
```

## From a clone

The paper experiments read data and write results relative to the repository, so they
need a clone:

```bash
git clone https://github.com/SDerrode/awesomeTMC.git
cd awesomeTMC
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ,gui / ,paper / ,docs as needed
pytest                           # the test suite
```

A `Makefile` wraps the usual steps (`make venv`, `make install`, `make test`,
`make check`); it always calls the venv interpreter `.venv/bin/python`.

!!! note "`Package 'awesometmc' requires a different Python`"
    `pip` is bound to a Python older than 3.11 (for instance the macOS system
    Python 3.9). Check with `pip --version` and install from a venv created with
    Python ≥ 3.11.

## This site

The site is built with [MkDocs](https://www.mkdocs.org/), the
[Material](https://squidfunk.github.io/mkdocs-material/) theme and
[mkdocstrings](https://mkdocstrings.github.io/), from the `apidoc/` folder of the
repository. To preview it from a clone:

```bash
pip install -e ".[docs]"
mkdocs serve            # live-reloading local server, http://127.0.0.1:8000
mkdocs build --strict   # static site under site/; fails on any broken reference
```

mkdocstrings reads the docstrings straight from `awesometmc/` (NumPy style), so the API
reference always matches the checked-out source.
