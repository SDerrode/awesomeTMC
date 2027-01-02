#!/usr/bin/env python3
"""
awesometmc/cli.py
=================
Command-line interface of awesomeTMC, declared in ``[project.scripts]``.

==========================  ====================================================
Command                     Purpose
==========================  ====================================================
``awesometmc-models``       list the models of the library (paper models, presets)
``awesometmc-check``        test the AB constraint and the exactness domains
``awesometmc-simulate``     simulate a model and write ``n, r, x_*, y_*[, u_*]``
``awesometmc-filter``       filter observations read from a CSV file
``awesometmc-compare``      compare the filters on several simulated sequences
``awesometmc-gui``          launch the graphical interface (``[gui]`` extra)
==========================  ====================================================

Every command reuses the library: models come from
:mod:`awesometmc.experiments.models_paper` and :mod:`awesometmc.models.presets`
(or from a user file defining a :class:`~awesometmc.models.base_gss_model.BaseGSSModel`
subclass), the exact filter is :class:`~awesometmc.filter.GSSFilter` in mode
``"ngh_kf"``, and the reference filters are those of
:mod:`awesometmc.experiments.reference_filters`, started from the stationary law
(:func:`~awesometmc.experiments.reference_filters.with_stationary_init`), which is
the initial law of the exact filter: without it, a reference filter differs from
the exact one during the initial transient even on a model where it is exact.

Each ``main_*`` function takes an optional ``argv`` list (for tests) and returns
the exit status: 0 on success, 2 on a usage or input error; ``awesometmc-check``
returns 1 when the model does not satisfy the AB constraint.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import pathlib
import sys
import time
import types
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

__all__ = [
    "FILTERS",
    "CLIError",
    "available_models",
    "load_params",
    "ab_holds",
    "check_model",
    "simulate_frame",
    "run_filter",
    "main_models",
    "main_check",
    "main_simulate",
    "main_filter",
    "main_compare",
    "main_gui",
]

#: Filters available from the command line, with a one-line description.
FILTERS: dict[str, str] = {
    "exact": "exact constant-gain filter (GSSFilter mode 'ngh_kf'; needs the AB constraint)",
    "gpb2": "GPB2, order-2 generalised pseudo-Bayesian filter (K^2 Kalman updates per step)",
    "imm": "IMM, interacting multiple model filter (K Kalman updates per step)",
    "rbpf": "Rao-Blackwellised particle filter (converges to the exact filter)",
    "kalman": "single pairwise Kalman filter on the regime-averaged model (ignores the switches)",
}
ORACLE = "oracle"
ORACLE_DESCRIPTION = "Kalman filter knowing the true regimes (lower bound, simulation only)"

PAPER_MODELS: dict[str, str] = {
    "M1": "reference model M1 (K=2, q=1, s=1), AB-constrained",
    "M2": "reference model M2 (K=2, q=2, s=2), AB-constrained",
    "M3": "reference model M3 (K=3, q=1, s=1), AB-constrained",
}


class CLIError(Exception):
    """An error in the user's input (model, data file, option)."""


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def available_models() -> list[dict[str, Any]]:
    """The models that ``--model`` accepts by name, with their dimensions."""
    from awesometmc.models.presets import PRESETS

    out: list[dict[str, Any]] = []
    for name, desc in PAPER_MODELS.items():
        params, _ = load_params(name)
        out.append(
            {
                "name": name,
                "K": params.K,
                "q": params.q,
                "s": params.s,
                "p": params.p,
                "description": desc,
                "source": "awesometmc.experiments.models_paper",
            }
        )
    for pr in PRESETS:
        out.append(
            {
                "name": pr.module_name,
                "K": pr.K,
                "q": pr.q,
                "s": pr.s,
                "p": pr.p,
                "description": pr.label,
                "source": "awesometmc.models.presets",
            }
        )
    return out


def _model_from_file(path: pathlib.Path):
    """Instantiate the first BaseGSSModel subclass defined in a Python file."""
    from awesometmc.models.base_gss_model import BaseGSSModel

    spec = importlib.util.spec_from_file_location(f"_awesometmc_user_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise CLIError(f"cannot import the model file {str(path)!r}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return _first_model_class(module, BaseGSSModel, str(path))


def _first_model_class(module, base, where: str):
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, base) and obj is not base and obj.__module__ == module.__name__:
            return obj()
    raise CLIError(f"no BaseGSSModel subclass found in {where!r}")


def load_params(spec: str, *, constraint: bool = False):
    """Build the parameters of a model from its command-line name.

    ``spec`` is a paper model (``M1``, ``M2``, ``M3``), the name of a module of
    :mod:`awesometmc.models` (``model_gss_K2_q1_s1``…), or the path of a Python
    file defining a :class:`~awesometmc.models.base_gss_model.BaseGSSModel`
    subclass. With ``constraint=True`` the AB constraint is enforced:
    A(k) and B(k) are recomputed from (C, D, Δ, Σ_V) by
    :func:`~awesometmc.utils.ab_constraint.apply_AB_constraint`.

    Returns ``(params, label)``, ``label`` being a short name for file names.
    """
    from awesometmc.classes.GSSParams import GSSParams
    from awesometmc.models.base_gss_model import BaseGSSModel
    from awesometmc.utils.ab_constraint import apply_AB_constraint
    from awesometmc.utils.exceptions import GSSError

    try:
        if spec in PAPER_MODELS:
            from awesometmc.experiments.models_paper import get_params

            d = get_params(spec)
            model = types.SimpleNamespace(get_params=lambda: d)
            label = spec
        elif spec.endswith(".py"):
            path = pathlib.Path(spec)
            if not path.is_file():
                raise CLIError(f"model file not found: {spec!r}")
            model, label = _model_from_file(path), path.stem
        else:
            name = spec.removeprefix("awesometmc.models.")
            try:
                module = importlib.import_module(f"awesometmc.models.{name}")
            except ModuleNotFoundError:
                known = ", ".join(m["name"] for m in available_models())
                raise CLIError(
                    f"unknown model {spec!r}. Known models: {known}; "
                    "or give the path of a .py file defining a BaseGSSModel subclass."
                ) from None
            model, label = _first_model_class(module, BaseGSSModel, module.__name__), name
        params = GSSParams.from_model(model)
        if constraint:
            params = apply_AB_constraint(params)
    except (GSSError, ValueError) as exc:
        raise CLIError(f"invalid model {spec!r}: {exc}") from exc
    return params, label


def ab_holds(params) -> bool:
    """True iff the model satisfies the AB constraint (block test, relative tol 1e-6)."""
    from awesometmc.utils.ab_constraint import NGH_MSM_RESID_TOL, ab_residual_max

    return bool(ab_residual_max(params)[0] <= NGH_MSM_RESID_TOL)


def check_model(params) -> dict[str, Any]:
    """AB constraint, family and exactness domains of a model, as a JSON-ready dict."""
    from awesometmc.utils.ab_constraint import ab_residual_max, validate_ngh_msm
    from awesometmc.utils.exactness import (
        exactness_domains,
        gpb2_domain_residual,
        imm_domain_residual,
    )

    resid, (k, block) = ab_residual_max(params)
    ab = ab_holds(params)
    issues = validate_ngh_msm(params)
    dom = exactness_domains(params)
    if ab and not issues:
        family = "CGOMSM2"
    elif dom["imm"]:  # C = 0 at every regime
        family = "CGOMSM1 (C = 0)"
    elif ab:
        family = "AB-constrained, but not a valid CGOMSM2 (see issues)"
    else:
        family = "not AB-constrained"
    return {
        "K": params.K,
        "q": params.q,
        "s": params.s,
        "p": params.p,
        "ab_constraint": ab,
        "ab_residual_max": float(resid),
        "ab_residual_argmax": {"regime": int(k), "block": block},
        "family": family,
        "issues": issues,
        "exact_filter_available": bool(dom["gpb2"]),  # GPB2's domain contains the two others
        "exactness_domains": {key: bool(v) for key, v in dom.items()},
        "imm_domain_residual": float(imm_domain_residual(params)),
        "gpb2_domain_residual": float(gpb2_domain_residual(params)),
    }


# ---------------------------------------------------------------------------
# Simulation and filtering
# ---------------------------------------------------------------------------
def simulate_frame(params, N: int, seed: int | None, u: np.ndarray | None = None) -> pd.DataFrame:
    """Simulate ``N`` steps; columns ``n, r, x_0…, y_0…`` (and ``u_0…`` with an input)."""
    from awesometmc.classes.GSSSimulator import GSSSimulator

    rows = list(GSSSimulator(params, N=N, seed=seed, u=u))
    data: dict[str, Any] = {
        "n": np.array([r[0] for r in rows], dtype=int),
        "r": np.array([r[1] for r in rows], dtype=int),
    }
    X = np.vstack([np.asarray(r[2]).ravel() for r in rows])
    Y = np.vstack([np.asarray(r[3]).ravel() for r in rows])
    data |= {f"x_{i}": X[:, i] for i in range(params.q)}
    data |= {f"y_{i}": Y[:, i] for i in range(params.s)}
    if u is not None:
        data |= {f"u_{i}": u[:, i] for i in range(params.p)}
    return pd.DataFrame(data)


def run_filter(
    name: str,
    params,
    Y: np.ndarray,
    U: np.ndarray | None = None,
    *,
    params_ref=None,
    R: np.ndarray | None = None,
    n_particles: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Run one filter on observations ``Y`` (N, s), with optional input ``U`` (N, p).

    ``params_ref`` is ``with_stationary_init(params)`` (computed if omitted), the
    initial law of every reference filter. ``R`` (true regimes) is needed only by
    the oracle. Returns ``{"E_x": (N, q), "V_x": (N, q), "pi": (N, K) or None,
    "seconds": float}``.
    """
    from awesometmc.experiments import reference_filters as rf

    if name != "exact" and params_ref is None:
        params_ref = rf.with_stationary_init(params)
    t0 = time.perf_counter()
    pi = None
    if name == "exact":
        if not ab_holds(params):
            raise CLIError(
                "the exact filter needs the AB constraint, which this model violates "
                "(see awesometmc-check); use --constraint to enforce it, or the reference "
                "filters gpb2, imm, rbpf"
            )
        from awesometmc.filter import GSSFilter

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            filt = GSSFilter(params, mode="ngh_kf")
        res = [filt.step(Y[n], None if U is None else U[n]) for n in range(Y.shape[0])]
        E = np.vstack([r.E_x.ravel() for r in res])
        V = np.vstack([np.diag(r.Var_x) for r in res])
        pi = np.vstack([r.pi for r in res])
    elif name in ("gpb2", "imm", "rbpf"):
        if name == "rbpf":
            E, Var, pi, _ = rf.rbpf_filter(params_ref, Y, n_particles=n_particles, seed=seed, us=U)
        else:
            fn = rf.gpb2_filter if name == "gpb2" else rf.imm_filter
            E, Var, pi, _ = fn(params_ref, Y, us=U)
        V = np.diagonal(Var, axis1=1, axis2=2)
    elif name == "kalman":
        E, Var = rf.single_kalman_filter(params_ref, Y, us=U)
        V = np.diagonal(Var, axis1=1, axis2=2)
    elif name == ORACLE:
        if R is None:
            raise CLIError("the oracle filter needs the true regimes")
        E, Var = rf.oracle_filter(params_ref, R, Y, us=U)
        V = np.diagonal(Var, axis1=1, axis2=2)
    else:
        raise CLIError(f"unknown filter {name!r}; choose among {', '.join(FILTERS)}")
    return {
        "E_x": np.asarray(E, dtype=float).reshape(Y.shape[0], -1),
        "V_x": np.asarray(V, dtype=float).reshape(Y.shape[0], -1),
        "pi": None if pi is None else np.asarray(pi, dtype=float),
        "seconds": time.perf_counter() - t0,
    }


def _parse_filters(text: str, params) -> list[str]:
    if text == "all":
        names = list(FILTERS)
    elif text == "auto":
        names = (["exact"] if ab_holds(params) else []) + ["gpb2", "imm"]
    else:
        names = [t.strip() for t in text.split(",") if t.strip()]
        if not names:
            raise CLIError("no filter given")
    for nm in names:
        if nm not in FILTERS:
            raise CLIError(f"unknown filter {nm!r}; choose among {', '.join(FILTERS)}, all, auto")
    if "exact" in names and not ab_holds(params):
        if text == "all":
            names.remove("exact")
        else:
            run_filter("exact", params, np.zeros((1, params.s)))  # raises the CLIError
    return list(dict.fromkeys(names))


def _relabelled_error_rate(r_est: np.ndarray, R: np.ndarray, K: int) -> float:
    """Regime error rate with the numbering of the regimes that suits the estimate best:
    a model learned without the regimes numbers them in an arbitrary order."""
    agree = np.zeros((K, K))
    np.add.at(agree, (r_est, R), 1)
    return float(1.0 - agree[linear_sum_assignment(-agree)].sum() / len(R))


def _scores(out: dict[str, Any], X, R, E_exact) -> dict[str, float]:
    row: dict[str, float] = {"seconds": out["seconds"]}
    if X is not None:
        row["mse_x"] = float(np.mean(np.sum((X - out["E_x"]) ** 2, axis=1)))
    if R is not None and out["pi"] is not None:
        row["regime_error_rate"] = float(np.mean(np.argmax(out["pi"], axis=1) != R))
    if E_exact is not None:
        row["max_abs_diff_to_exact"] = float(np.max(np.abs(out["E_x"] - E_exact)))
    return row


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _print_table(rows: list[dict[str, Any]], columns: list[str]) -> None:
    cells = [[_fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)))


def _dump_json(obj: Any) -> None:
    # NaN / inf are not JSON: write them as null
    def clean(v: Any) -> Any:
        if isinstance(v, float) and not np.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    print(json.dumps(clean(obj), indent=2, ensure_ascii=False, allow_nan=False))


def _base_parser(prog: str, description: str, *, model: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog, description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    if model:
        parser.add_argument(
            "--model",
            "-m",
            required=True,
            help="model: M1, M2, M3, a module of awesometmc.models (see awesometmc-models), "
            "or the path of a .py file defining a BaseGSSModel subclass",
        )
        parser.add_argument(
            "--constraint",
            action="store_true",
            help="enforce the AB constraint first: A(k) = Δ(k) Σ_V(k)⁻¹ C(k), "
            "B(k) = Δ(k) Σ_V(k)⁻¹ D(k)",
        )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    return parser


def _run(parser: argparse.ArgumentParser, body, argv: Sequence[str] | None) -> int:
    args = parser.parse_args(argv)
    try:
        return body(args)
    except CLIError as exc:
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 -- exit 1 is a verdict (awesometmc-check: AB violated)
        print(f"{parser.prog}: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _input_signal(spec: str | None, params, N: int, seed: int | None) -> np.ndarray | None:
    if spec is None:
        return None
    if params.p == 0:
        raise CLIError("--input given, but the model has no exogenous input (p = 0)")
    from awesometmc.utils.input_signal import make_input

    try:
        return make_input(spec, N, params.p, seed=seed)
    except (ValueError, OSError) as exc:
        raise CLIError(f"invalid --input {spec!r}: {exc}") from exc


_INPUT_HELP = (
    "exogenous input u_n for a model with input gains (p > 0): zeros, ones, gaussian[(std)], "
    "step[(n0)], ramp[(slope)], sin[(period)], square[(period)], const(a,b,...) or a CSV path"
)


# ---------------------------------------------------------------------------
# awesometmc-models
# ---------------------------------------------------------------------------
def main_models(argv: Sequence[str] | None = None) -> int:
    """``awesometmc-models``: list the models that ``--model`` accepts by name."""
    parser = _base_parser(
        "awesometmc-models",
        "List the models of the library that --model accepts by name.",
        model=False,
    )

    def body(args) -> int:
        rows = available_models()
        for row in rows:
            row["AB"] = "yes" if ab_holds(load_params(row["name"])[0]) else "no"
        if args.json:
            _dump_json(rows)
        else:
            _print_table(rows, ["name", "K", "q", "s", "p", "AB", "description"])
        return 0

    return _run(parser, body, argv)


# ---------------------------------------------------------------------------
# awesometmc-check
# ---------------------------------------------------------------------------
def main_check(argv: Sequence[str] | None = None) -> int:
    """``awesometmc-check``: AB constraint and exactness domains of a model.

    Exit status 0 when the AB constraint holds (the constant-gain filter applies), 1 otherwise,
    even if another exact filter applies.
    """
    parser = _base_parser(
        "awesometmc-check",
        "Check whether a model satisfies the AB constraint (exact constant-gain filter) and on which "
        "exactness domains (IMM, GPB2, constant gain) it lies. Exit status 0 if the AB "
        "constraint holds, 1 otherwise.",
    )

    def body(args) -> int:
        params, label = load_params(args.model, constraint=args.constraint)
        rep = {"model": label, "constraint_enforced": args.constraint} | check_model(params)
        if args.json:
            _dump_json(rep)
        else:
            dom = rep["exactness_domains"]
            arg = rep["ab_residual_argmax"]
            print(
                f"model            {label}  (K={params.K}, q={params.q}, s={params.s}, "
                f"p={params.p})"
            )
            print(
                f"AB constraint    {'holds' if rep['ab_constraint'] else 'VIOLATED'}  "
                f"(max relative block residual {rep['ab_residual_max']:.3e}, "
                f"regime {arg['regime']}, block {arg['block']})"
            )
            print(f"family           {rep['family']}")
            modes = [
                mode
                for mode, key in (("ngh_kf", "constant_gain"), ("cgo", "imm"), ("gpb2", "gpb2"))
                if dom[key]
            ]
            exact = f"available (mode {', '.join(modes)})" if modes else "not available"
            print(f"exact filter     {exact}")
            print(f"IMM exact        {dom['imm']}  (residual {rep['imm_domain_residual']:.3e})")
            print(f"GPB2 exact       {dom['gpb2']}  (residual {rep['gpb2_domain_residual']:.3e})")
            print(f"constant gain    {dom['constant_gain']}")
            print(f"assumption (G)   {dom['assumption_g']}")
            for issue in rep["issues"]:
                print(f"  - {issue}")
        return 0 if rep["ab_constraint"] else 1

    return _run(parser, body, argv)


# ---------------------------------------------------------------------------
# awesometmc-simulate
# ---------------------------------------------------------------------------
def main_simulate(argv: Sequence[str] | None = None) -> int:
    """``awesometmc-simulate``: simulate a model and write a CSV file."""
    parser = _base_parser(
        "awesometmc-simulate",
        "Simulate a Gaussian switching model and write the columns n, r, x_0.., y_0.. "
        "(and u_0.. with an input) to a CSV file.",
    )
    parser.add_argument("-N", type=int, default=1000, help="number of time steps")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--input", default=None, help=_INPUT_HELP)
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="output CSV (default: simulated_<model>_N<N>_seed<seed>.csv in the current directory)",
    )

    def body(args) -> int:
        if args.N < 1:
            raise CLIError("-N must be a positive integer")
        params, label = load_params(args.model, constraint=args.constraint)
        u = _input_signal(args.input, params, args.N, args.seed)
        df = simulate_frame(params, args.N, args.seed, u)
        out = pathlib.Path(args.output or f"simulated_{label}_N{args.N}_seed{args.seed}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        freq = {int(k): float(np.mean(df["r"] == k)) for k in range(params.K)}
        summary = {
            "model": label,
            "N": args.N,
            "seed": args.seed,
            "file": str(out),
            "columns": list(df.columns),
            "regime_frequencies": freq,
        }
        if args.json:
            _dump_json(summary)
        else:
            print(f"wrote {out}  ({args.N} rows, columns {', '.join(df.columns)})")
            print("regime frequencies  " + "  ".join(f"{k}: {v:.3f}" for k, v in freq.items()))
        return 0

    return _run(parser, body, argv)


# ---------------------------------------------------------------------------
# awesometmc-filter
# ---------------------------------------------------------------------------
def _columns(df: pd.DataFrame, given: str | None, default: list[str], what: str) -> list[str]:
    cols = [c.strip() for c in given.split(",")] if given else default
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise CLIError(
            f"{what} column(s) {', '.join(missing)} not found in the data file "
            f"(columns: {', '.join(map(str, df.columns))})"
        )
    return cols


def main_filter(argv: Sequence[str] | None = None) -> int:
    """``awesometmc-filter``: filter observations read from a CSV file."""
    parser = _base_parser(
        "awesometmc-filter",
        "Filter the observations y_0.. of a CSV file with the exact filter and/or the "
        "reference filters (GPB2, IMM, RBPF, regime-blind Kalman), all started from the "
        "stationary law. When the file also holds the true state x_0.. and regimes r "
        "(a simulated file), the errors are reported.",
    )
    parser.add_argument("data", help="CSV file of observations (one row per time step)")
    parser.add_argument(
        "--filters",
        "-f",
        default="auto",
        help="comma-separated list among "
        + ", ".join(FILTERS)
        + "; 'all' for every applicable filter; 'auto' for exact (if AB holds), gpb2, imm",
    )
    parser.add_argument(
        "--y-columns", default=None, help="observation columns (default y_0..y_{s-1})"
    )
    parser.add_argument(
        "--u-columns",
        default=None,
        help="input columns, required for a model with p > 0 (default u_0..u_{p-1})",
    )
    parser.add_argument("--particles", type=_positive_int, default=200, help="RBPF particles")
    parser.add_argument("--seed", type=int, default=0, help="RBPF random seed")
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="output CSV with <filter>_E_x_i, <filter>_V_x_i, <filter>_p_r_k per step "
        "(default: <data>_filtered.csv next to the data file)",
    )

    def body(args) -> int:
        params, label = load_params(args.model, constraint=args.constraint)
        path = pathlib.Path(args.data)
        if not path.is_file():
            raise CLIError(f"data file not found: {args.data!r}")
        df = pd.read_csv(path)
        if df.empty:
            raise CLIError(f"no data row in {args.data!r}")
        if len(df.columns) == 1 and any(c in str(df.columns[0]) for c in ";\t"):
            raise CLIError(
                "the columns must be separated by commas (and numbers written with a decimal "
                f"point); the first line is {df.columns[0]!r}"
            )
        ycols = _columns(df, args.y_columns, [f"y_{i}" for i in range(params.s)], "observation")
        if len(ycols) != params.s:
            raise CLIError(
                f"{len(ycols)} observation column(s) given, the model has s = {params.s}"
            )
        if not args.y_columns and f"y_{params.s}" in df.columns:
            print(
                f"warning: the model has s = {params.s}: only {', '.join(ycols)} is used, not the "
                "other y_* columns of the file",
                file=sys.stderr,
            )
        Y = df[ycols].to_numpy(dtype=float)
        if not np.isfinite(Y).all():
            raise CLIError("the observations contain missing or infinite values")
        U = None
        if params.p > 0:
            default_u = [f"u_{i}" for i in range(params.p)]
            U = df[_columns(df, args.u_columns, default_u, "input")].to_numpy(dtype=float)
            if not np.isfinite(U).all():
                raise CLIError("the input columns contain missing or infinite values")
        xcols = [f"x_{i}" for i in range(params.q)]
        X = df[xcols].to_numpy(dtype=float) if all(c in df.columns for c in xcols) else None
        if X is not None and not np.isfinite(X).all():
            raise CLIError("the state columns x_* contain missing or infinite values")
        R = None
        if "r" in df.columns:
            r = df["r"].to_numpy(dtype=float)
            if not (np.isfinite(r).all() and np.all(r == np.round(r))):
                raise CLIError("the regime column r must hold integers, with no missing value")
            R = r.astype(int)
            if R.min() < 0 or R.max() >= params.K:
                print(
                    f"warning: the regimes r go from {R.min()} to {R.max()}, those of the model "
                    f"from 0 to {params.K - 1}: no regime error is reported",
                    file=sys.stderr,
                )
                R = None

        if "n" in df.columns and pd.api.types.is_numeric_dtype(df["n"]):
            from awesometmc.utils.csv_checks import step_problem

            problem = step_problem(df["n"])
            if problem:
                print(
                    f"warning: {problem}: the filters take the rows as consecutive steps",
                    file=sys.stderr,
                )

        names = _parse_filters(args.filters, params)
        from awesometmc.experiments.reference_filters import with_stationary_init

        p_ref = with_stationary_init(params) if any(n != "exact" for n in names) else None
        outs = {
            nm: run_filter(
                nm, params, Y, U, params_ref=p_ref, n_particles=args.particles, seed=args.seed
            )
            for nm in names
        }
        E_exact = outs["exact"]["E_x"] if "exact" in outs else None
        table = [{"filter": nm} | _scores(o, X, R, E_exact) for nm, o in outs.items()]
        for row in table:
            pi = outs[row["filter"]]["pi"]
            if R is not None and pi is not None:
                row["regime_error_relabelled"] = _relabelled_error_rate(
                    np.argmax(pi, axis=1), R, params.K
                )

        cols: dict[str, Any] = {"n": df["n"].to_numpy() if "n" in df.columns else np.arange(len(Y))}
        for nm, o in outs.items():
            cols |= {f"{nm}_E_x_{i}": o["E_x"][:, i] for i in range(params.q)}
            cols |= {f"{nm}_V_x_{i}": o["V_x"][:, i] for i in range(params.q)}
            if o["pi"] is not None:
                cols |= {f"{nm}_p_r_{k}": o["pi"][:, k] for k in range(params.K)}
        out = (
            pathlib.Path(args.output)
            if args.output
            else path.with_name(f"{path.stem}_filtered.csv")
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cols).to_csv(out, index=False)

        if args.json:
            _dump_json(
                {
                    "model": label,
                    "data": str(path),
                    "N": int(len(Y)),
                    "file": str(out),
                    "results": table,
                }
            )
        else:
            print(f"model {label}, {len(Y)} observations from {path}")
            columns = ["filter"] + [
                c
                for c in (
                    "mse_x",
                    "regime_error_rate",
                    "regime_error_relabelled",
                    "max_abs_diff_to_exact",
                    "seconds",
                )
                if any(c in r for r in table)
            ]
            _print_table(table, columns)
            print(f"wrote {out}")
        return 0

    return _run(parser, body, argv)


# ---------------------------------------------------------------------------
# awesometmc-compare
# ---------------------------------------------------------------------------
def main_compare(argv: Sequence[str] | None = None) -> int:
    """``awesometmc-compare``: compare the filters on several simulated sequences."""
    parser = _base_parser(
        "awesometmc-compare",
        "Simulate the model with several seeds and compare the filters: mean and standard "
        "deviation over the seeds of the MSE of X, of the MAP regime error rate and of the "
        "running time, and the largest deviation from the exact filter. The oracle (Kalman "
        "filter knowing the regimes) is a lower bound, not a usable filter.",
    )
    parser.add_argument("-N", type=int, default=500, help="number of time steps per sequence")
    parser.add_argument("--seeds", type=int, default=5, help="number of simulated sequences")
    parser.add_argument("--seed", type=int, default=0, help="first seed (seeds seed..seed+n-1)")
    parser.add_argument(
        "--filters",
        "-f",
        default="all",
        help="comma-separated list among "
        + ", ".join(FILTERS)
        + "; 'all' for every applicable filter; 'auto' for exact (if AB holds), gpb2, imm",
    )
    parser.add_argument("--no-oracle", action="store_true", help="do not run the oracle")
    parser.add_argument("--particles", type=_positive_int, default=200, help="RBPF particles")
    parser.add_argument("--input", default=None, help=_INPUT_HELP)
    parser.add_argument("--output", "-o", default=None, help="optional CSV of the per-seed results")

    def body(args) -> int:
        if args.N < 2 or args.seeds < 1:
            raise CLIError("-N must be at least 2 and --seeds at least 1")
        params, label = load_params(args.model, constraint=args.constraint)
        names = _parse_filters(args.filters, params)
        if not args.no_oracle:
            names.append(ORACLE)
        from awesometmc.experiments.reference_filters import with_stationary_init

        p_ref = with_stationary_init(params)
        seeds = list(range(args.seed, args.seed + args.seeds))
        per_seed: list[dict[str, Any]] = []
        for s in seeds:
            u = _input_signal(args.input, params, args.N, s)
            df = simulate_frame(params, args.N, s, u)
            X = df[[f"x_{i}" for i in range(params.q)]].to_numpy(dtype=float)
            Y = df[[f"y_{i}" for i in range(params.s)]].to_numpy(dtype=float)
            R = df["r"].to_numpy(dtype=int)
            outs = {
                nm: run_filter(
                    nm, params, Y, u, params_ref=p_ref, R=R, n_particles=args.particles, seed=s
                )
                for nm in names
            }
            E_exact = outs["exact"]["E_x"] if "exact" in outs else None
            per_seed += [
                {"seed": s, "filter": nm} | _scores(o, X, R, E_exact) for nm, o in outs.items()
            ]

        frame = pd.DataFrame(per_seed)
        summary: list[dict[str, Any]] = []
        for nm in names:
            sub = frame[frame["filter"] == nm]
            row: dict[str, Any] = {"filter": nm}
            for key in ("mse_x", "regime_error_rate", "seconds"):
                vals = sub[key].dropna() if key in sub else pd.Series(dtype=float)
                if len(vals):
                    row[f"{key}_mean"] = float(vals.mean())
                    row[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            if "max_abs_diff_to_exact" in sub and sub["max_abs_diff_to_exact"].notna().any():
                row["max_abs_diff_to_exact"] = float(sub["max_abs_diff_to_exact"].max())
            summary.append(row)
        if args.output:
            out = pathlib.Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(out, index=False)

        descriptions = FILTERS | {ORACLE: ORACLE_DESCRIPTION}
        if args.json:
            _dump_json(
                {
                    "model": label,
                    "N": args.N,
                    "seeds": seeds,
                    "results": summary,
                    "filters": {nm: descriptions[nm] for nm in names},
                    "file": args.output,
                }
            )
        else:
            print(
                f"model {label}, N = {args.N}, seeds {seeds[0]}..{seeds[-1]} "
                f"({len(seeds)} sequences)"
            )
            table = []
            for row in summary:
                t: dict[str, Any] = {"filter": row["filter"]}
                for key, head in (
                    ("mse_x", "MSE(X)"),
                    ("regime_error_rate", "regime error"),
                    ("seconds", "time (s)"),
                ):
                    if f"{key}_mean" in row:
                        t[head] = f"{row[f'{key}_mean']:.4g} ± {row[f'{key}_std']:.2g}"
                if "max_abs_diff_to_exact" in row:
                    t["max |E - E_exact|"] = row["max_abs_diff_to_exact"]
                table.append(t)
            heads = ["filter", "MSE(X)", "regime error", "max |E - E_exact|", "time (s)"]
            _print_table(table, [h for h in heads if any(h in t for t in table)])
            print(
                "mean ± standard deviation over the seeds; a difference smaller than the "
                "standard deviation does not separate two filters."
            )
            if args.output:
                print(f"wrote {args.output}")
        return 0

    return _run(parser, body, argv)


# ---------------------------------------------------------------------------
# awesometmc-gui
# ---------------------------------------------------------------------------
def main_gui(argv: Sequence[str] | None = None) -> int:
    """``awesometmc-gui``: launch the PyQt6 graphical interface (``[gui]`` extra)."""
    try:
        from awesometmc.gui import main as gui_main
    except ImportError as exc:
        print(
            f"awesometmc-gui: error: the graphical interface needs the [gui] extra "
            f"(pip install 'awesomeTMC[gui]'): {exc}",
            file=sys.stderr,
        )
        return 2
    saved = sys.argv
    try:
        sys.argv = ["awesometmc-gui", *(sys.argv[1:] if argv is None else argv)]
        gui_main.main()
    finally:
        sys.argv = saved
    return 0
