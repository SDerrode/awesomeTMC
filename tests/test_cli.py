"""Tests of the command-line interface (awesometmc/cli.py, [project.scripts])."""

from __future__ import annotations

import builtins
import importlib
import json
import pathlib
import tomllib
from typing import Any

import numpy as np
import pandas as pd
import pytest

from awesometmc import cli

ROOT = pathlib.Path(__file__).resolve().parents[1]
NON_AB = "model_gss_K2_q2_s1"  # kept as a non-AB test fixture (see models/presets.py)


def _json(capsys) -> Any:
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def m1_csv(tmp_path) -> pathlib.Path:
    out = tmp_path / "m1.csv"
    assert cli.main_simulate(["-m", "M1", "-N", "120", "--seed", "3", "-o", str(out)]) == 0
    return out


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def test_project_scripts_resolve():
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
    assert set(scripts) == {
        "awesometmc-models",
        "awesometmc-check",
        "awesometmc-simulate",
        "awesometmc-filter",
        "awesometmc-compare",
        "awesometmc-gui",
    }
    for target in scripts.values():
        module, func = target.split(":")
        assert callable(getattr(importlib.import_module(module), func))


@pytest.mark.parametrize(
    "main", [cli.main_models, cli.main_check, cli.main_simulate, cli.main_filter, cli.main_compare]
)
def test_help(main, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# awesometmc-models
# ---------------------------------------------------------------------------
def test_models_lists_paper_models_and_presets(capsys):
    assert cli.main_models(["--json"]) == 0
    rows = {r["name"]: r for r in _json(capsys)}
    assert {"M1", "M2", "M3", "model_gss_K2_q1_s1", "model_gss_K2_q1_s1_consigne"} <= set(rows)
    assert rows["M2"]["q"] == 2 and rows["M2"]["s"] == 2
    assert rows["model_gss_K2_q1_s1_consigne"]["p"] == 1
    assert all(r["AB"] == "yes" for r in rows.values())


# ---------------------------------------------------------------------------
# awesometmc-check
# ---------------------------------------------------------------------------
def test_check_ab_model(capsys):
    assert cli.main_check(["-m", "M1", "--json"]) == 0
    rep = _json(capsys)
    assert rep["ab_constraint"] and rep["exact_filter_available"]
    assert rep["family"] == "CGOMSM2"
    assert rep["ab_residual_max"] < 1e-12
    assert rep["exactness_domains"]["constant_gain"]


def test_check_non_ab_model_exit_status(capsys):
    assert cli.main_check(["-m", NON_AB]) == 1
    out = capsys.readouterr().out
    assert "VIOLATED" in out and "not AB-constrained" in out
    # --constraint projects the model onto the AB manifold.
    assert cli.main_check(["-m", NON_AB, "--constraint", "--json"]) == 0
    assert _json(capsys)["ab_constraint"]


def test_check_model_from_python_file(tmp_path, capsys):
    src = ROOT / "awesometmc" / "models" / "model_gss_K3_q1_s1.py"
    path = tmp_path / "my_model.py"
    path.write_text(src.read_text())
    assert cli.main_check(["-m", str(path), "--json"]) == 0
    rep = _json(capsys)
    assert rep["model"] == "my_model" and rep["K"] == 3


def test_unknown_model_is_a_usage_error(capsys):
    assert cli.main_check(["-m", "no_such_model"]) == 2
    err = capsys.readouterr().err
    assert "unknown model" in err and "M1" in err


# ---------------------------------------------------------------------------
# awesometmc-simulate
# ---------------------------------------------------------------------------
def test_simulate_writes_reproducible_csv(tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert cli.main_simulate(["-m", "M2", "-N", "50", "--seed", "7", "-o", str(a)]) == 0
    assert cli.main_simulate(["-m", "M2", "-N", "50", "--seed", "7", "-o", str(b), "--json"]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{") :])
    assert summary["file"] == str(b) and summary["N"] == 50
    df = pd.read_csv(a)
    assert list(df.columns) == ["n", "r", "x_0", "x_1", "y_0", "y_1"]
    assert len(df) == 50 and set(df["r"]) <= {0, 1}
    pd.testing.assert_frame_equal(df, pd.read_csv(b))


def test_simulate_default_output_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main_simulate(["-m", "M1", "-N", "10", "--seed", "1"]) == 0
    assert (tmp_path / "simulated_M1_N10_seed1.csv").is_file()


def test_simulate_with_input(tmp_path, capsys):
    out = tmp_path / "c.csv"
    argv = ["-m", "model_gss_K2_q1_s1_consigne", "-N", "40", "--input", "sin(20)", "-o", str(out)]
    assert cli.main_simulate([*argv, "--json"]) == 0
    assert _json(capsys)["columns"] == ["n", "r", "x_0", "y_0", "u_0"]
    assert np.ptp(pd.read_csv(out)["u_0"]) > 0


def test_simulate_input_on_autonomous_model_is_an_error(tmp_path, capsys):
    out = tmp_path / "x.csv"
    assert cli.main_simulate(["-m", "M1", "-N", "10", "--input", "ones", "-o", str(out)]) == 2
    assert "p = 0" in capsys.readouterr().err
    assert not out.exists()


# ---------------------------------------------------------------------------
# awesometmc-filter
# ---------------------------------------------------------------------------
def test_filter_exact_and_reference_filters(m1_csv, tmp_path, capsys):
    out = tmp_path / "f.csv"
    argv = [
        "-m",
        "M1",
        str(m1_csv),
        "-f",
        "exact,gpb2,imm,rbpf,kalman",
        "--particles",
        "30",
        "-o",
        str(out),
        "--json",
    ]
    assert cli.main_filter(argv) == 0
    res = {r["filter"]: r for r in _json(capsys)["results"]}
    assert list(res) == ["exact", "gpb2", "imm", "rbpf", "kalman"]
    # M1 is AB-constrained and lies on the GPB2 domain: started from the stationary
    # law, GPB2 reproduces the exact filter to machine precision.
    assert res["exact"]["max_abs_diff_to_exact"] == 0.0
    assert res["gpb2"]["max_abs_diff_to_exact"] < 1e-10
    assert all("mse_x" in r for r in res.values())
    assert "regime_error_rate" in res["imm"] and "regime_error_rate" not in res["kalman"]
    df = pd.read_csv(out)
    assert len(df) == 120
    assert {
        "exact_E_x_0",
        "exact_V_x_0",
        "exact_p_r_0",
        "exact_p_r_1",
        "rbpf_E_x_0",
        "kalman_E_x_0",
    } <= set(df.columns)
    assert "kalman_p_r_0" not in df.columns
    np.testing.assert_allclose(df[["exact_p_r_0", "exact_p_r_1"]].sum(axis=1), 1.0)


def test_filter_matches_gss_filter(m1_csv, tmp_path):
    from awesometmc.filter import GSSFilter

    params, _ = cli.load_params("M1")
    ref = GSSFilter(params, mode="ngh_kf").run_csv(m1_csv)
    out = tmp_path / "f.csv"
    assert cli.main_filter(["-m", "M1", str(m1_csv), "-f", "exact", "-o", str(out)]) == 0
    np.testing.assert_allclose(pd.read_csv(out)["exact_E_x_0"], ref["E_x_0"], atol=1e-12)


def test_filter_observations_only_with_custom_columns(m1_csv, tmp_path, capsys):
    df = pd.read_csv(m1_csv)[["y_0"]].rename(columns={"y_0": "flow"})
    data = tmp_path / "real.csv"
    df.to_csv(data, index=False)
    assert cli.main_filter(["-m", "M1", str(data), "--y-columns", "flow", "--json"]) == 0
    rep = _json(capsys)
    assert [r["filter"] for r in rep["results"]] == ["exact", "gpb2", "imm"]  # auto
    assert all("mse_x" not in r for r in rep["results"])
    assert pathlib.Path(rep["file"]) == tmp_path / "real_filtered.csv"


def test_filter_with_input_columns(tmp_path, capsys):
    data = tmp_path / "c.csv"
    model = "model_gss_K2_q1_s1_consigne"
    cli.main_simulate(["-m", model, "-N", "60", "--input", "square(15)", "-o", str(data)])
    capsys.readouterr()
    assert cli.main_filter(["-m", model, str(data), "-f", "exact,gpb2", "--json"]) == 0
    res = {r["filter"]: r for r in _json(capsys)["results"]}
    assert res["gpb2"]["max_abs_diff_to_exact"] < 1e-10
    # without its input column the file cannot be filtered (it used to run with u = 0)
    pd.read_csv(data).drop(columns="u_0").to_csv(data, index=False)
    assert cli.main_filter(["-m", model, str(data)]) == 2
    assert "u_0" in capsys.readouterr().err


def test_filter_errors(m1_csv, tmp_path, capsys):
    # exact filter on a model that violates AB
    assert cli.main_filter(["-m", NON_AB, str(m1_csv), "-f", "exact"]) == 2
    assert "AB constraint" in capsys.readouterr().err
    # 'auto' and 'all' fall back to the reference filters on such a model
    assert (
        cli.main_filter(["-m", NON_AB, str(m1_csv), "-f", "all", "--particles", "10", "--json"])
        == 0
    )
    assert "exact" not in [r["filter"] for r in _json(capsys)["results"]]
    # missing observation column, unknown filter, missing file
    assert cli.main_filter(["-m", "M2", str(m1_csv)]) == 2
    assert "y_1" in capsys.readouterr().err
    assert cli.main_filter(["-m", "M1", str(m1_csv), "-f", "ukf"]) == 2
    assert "unknown filter" in capsys.readouterr().err
    assert cli.main_filter(["-m", "M1", str(tmp_path / "missing.csv")]) == 2
    bad = tmp_path / "nan.csv"
    pd.DataFrame({"y_0": [0.1, np.nan, 0.3]}).to_csv(bad, index=False)
    assert cli.main_filter(["-m", "M1", str(bad)]) == 2
    assert "missing" in capsys.readouterr().err


def test_bad_input_is_a_clean_error_not_a_verdict(m1_csv, tmp_path, capsys):
    """Exit status 1 means "AB violated" for awesometmc-check: a crash on bad
    input must exit 2 with a message, never 1 with a traceback."""
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    text = tmp_path / "text.csv"
    pd.DataFrame({"y_0": ["0.1", "abc"]}).to_csv(text, index=False)
    for argv in (
        ["-m", "M1", str(empty)],
        ["-m", "M1", str(text)],
        ["-m", "M1", str(m1_csv), "-f", ",,"],
    ):
        assert cli.main_filter(argv) == 2
        assert "error" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main_filter(["-m", "M1", str(m1_csv), "--particles", "0"])
    assert exc.value.code == 2
    capsys.readouterr()
    model = tmp_path / "boom.py"
    model.write_text("raise ZeroDivisionError('boom')\n")
    assert cli.main_check(["-m", str(model)]) == 2
    assert "ZeroDivisionError" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# awesometmc-compare
# ---------------------------------------------------------------------------
def test_compare_over_seeds(tmp_path, capsys):
    out = tmp_path / "per_seed.csv"
    argv = [
        "-m",
        "M1",
        "-N",
        "80",
        "--seeds",
        "3",
        "--seed",
        "10",
        "--particles",
        "20",
        "-o",
        str(out),
        "--json",
    ]
    assert cli.main_compare(argv) == 0
    rep = _json(capsys)
    assert rep["seeds"] == [10, 11, 12]
    res = {r["filter"]: r for r in rep["results"]}
    assert list(res) == ["exact", "gpb2", "imm", "rbpf", "kalman", "oracle"]
    assert res["gpb2"]["max_abs_diff_to_exact"] < 1e-10
    for r in res.values():
        assert r["mse_x_std"] >= 0 and np.isfinite(r["mse_x_mean"])
    # the oracle knows the regimes: a lower bound on the error of the exact filter
    assert res["oracle"]["mse_x_mean"] <= res["exact"]["mse_x_mean"]
    frame = pd.read_csv(out)
    assert len(frame) == 3 * 6 and set(frame["seed"]) == {10, 11, 12}


def test_compare_table_and_options(capsys):
    argv = ["-m", NON_AB, "-N", "40", "--seeds", "2", "-f", "auto", "--no-oracle"]
    assert cli.main_compare(argv) == 0
    out = capsys.readouterr().out
    assert "gpb2" in out and "imm" in out and "oracle" not in out
    assert "±" in out and "exact" not in out.split("\n", 2)[2]


def test_compare_with_input(capsys):
    argv = [
        "-m",
        "model_gss_K2_q1_s1_consigne",
        "-N",
        "40",
        "--seeds",
        "2",
        "--input",
        "sin(20)",
        "-f",
        "exact,gpb2",
        "--json",
    ]
    assert cli.main_compare(argv) == 0
    res = {r["filter"]: r for r in _json(capsys)["results"]}
    assert res["gpb2"]["max_abs_diff_to_exact"] < 1e-10


# ---------------------------------------------------------------------------
# awesometmc-gui
# ---------------------------------------------------------------------------
def test_gui_without_pyqt(monkeypatch, capsys):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("PyQt6") or name == "awesometmc.gui":
            raise ImportError("No module named 'PyQt6'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert cli.main_gui([]) == 2
    assert "[gui]" in capsys.readouterr().err


def test_legacy_simulate_honours_the_output_name(tmp_path, monkeypatch):
    """python -m awesometmc.simulate --output dir/name.csv used to write an
    auto-named file in dir/ and ignore name.csv."""
    import sys

    from awesometmc import simulate

    monkeypatch.chdir(tmp_path)  # the module writes its log under ./logs
    out = tmp_path / "out" / "my_run.csv"
    argv = ["simulate", "--model", "model_gss_K2_q1_s1", "-N", "50", "--seed", "0"]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(out), "-v", "0"])
    simulate.main()
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["my_run.csv"]


def test_broken_columns_are_refused_and_json_stays_valid(tmp_path, capsys):
    """NaN in u, x or r was not detected (NaN scores, and --json wrote NaN,
    which is not JSON); a simulated CSV could not be reused as --input."""
    model = "model_gss_K2_q1_s1_consigne"
    sim = tmp_path / "sim.csv"
    assert cli.main_simulate(["-m", model, "-N", "40", "--seed", "1", "--input", "sin(10)",
                              "-o", str(sim)]) == 0  # fmt: skip
    again = tmp_path / "again.csv"  # the simulated CSV as --input: its u_0 column
    assert cli.main_simulate(["-m", model, "-N", "40", "--seed", "2", "--input", str(sim),
                              "-o", str(again)]) == 0  # fmt: skip
    np.testing.assert_allclose(pd.read_csv(again)["u_0"], pd.read_csv(sim)["u_0"])
    capsys.readouterr()
    for col, value in (("u_0", np.nan), ("x_0", np.nan), ("r", np.nan), ("r", 0.5)):
        df = pd.read_csv(sim)
        df[col] = df[col].astype(float)
        df.loc[3, col] = value
        bad = tmp_path / f"bad_{col}.csv"
        df.to_csv(bad, index=False)
        assert cli.main_filter(["-m", model, str(bad)]) == 2, col
        assert "error" in capsys.readouterr().err
    cli._dump_json({"a": float("nan"), "b": [float("inf"), 1.0]})
    out = capsys.readouterr().out
    assert json.loads(out, parse_constant=lambda c: pytest.fail(c)) == {"a": None, "b": [None, 1.0]}
