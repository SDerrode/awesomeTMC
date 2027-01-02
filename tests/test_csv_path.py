"""From a user's CSV file to a fitted model and its filter (audit of 2027-01-02)."""

from __future__ import annotations

import logging
import sys

import numpy as np
import pytest

from awesometmc.classes.GSSParams import GSSParams
from awesometmc.cli import (
    _relabelled_error_rate,
    load_params,
    main_filter,
    run_filter,
    simulate_frame,
)
from awesometmc.filter import GSSFilter
from awesometmc.learning import semi_supervised, supervised
from awesometmc.learning.semi_supervised import _initialize_blocks, fit_semi_supervised
from awesometmc.utils.csv_checks import step_problem
from awesometmc.utils.input_signal import make_input


@pytest.fixture(scope="module")
def m1():
    params, _ = load_params("M1")
    return params, simulate_frame(params, 400, 0)


def learn(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", ["learn", *map(str, argv)])
    module.main()


# --- starting points of the semi-supervised EM -------------------------------


def _log_liks(P, N, seed):
    """log L of 2 runs (blocks, k-means), and of a run started at the true regimes."""
    model, _ = load_params("M1" if P is None else "model_gss_K2_q1_s1_contrast")
    if P is not None:
        k = range(2)
        model = GSSParams(
            2, 1, 1, np.array(P), model.f_matrix, model.noise_cov, None,
            [model.mu_z0(i) for i in k], [model.Sigma_z0(i) for i in k], [model.b(i) for i in k],
        )  # fmt: skip
    d = simulate_frame(model, N, seed)
    x, y = d[["x_0"]].to_numpy(), d[["y_0"]].to_numpy()
    _, info = fit_semi_supervised(x, y, 2, n_inits=2, seed=0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(semi_supervised, "_initialize_blocks", lambda Z, K, seed: d["r"].to_numpy())
        _, truth = fit_semi_supervised(x, y, 2, n_inits=1, seed=0)
    return info["best_log_lik"], truth["best_log_lik"]


@pytest.mark.parametrize(
    "P, N, seed",
    [
        (None, 1000, 0),  # regimes that last: k-means ends 72 nats below
        ([[0.1, 0.9], [0.9, 0.1]], 1000, 11),  # fast alternation: blocks end far below
    ],
)
def test_em_reaches_the_best_solution(P, N, seed):
    best, truth = _log_liks(P, N, seed)
    assert best > truth - 1.0


@pytest.mark.parametrize("N, K", [(4, 2), (30, 3), (1000, 2), (1000, 4)])
def test_block_start_uses_every_regime(N, K):
    R = _initialize_blocks(np.zeros((N, 2)), K, seed=0)
    assert R.shape == (N,)
    assert set(R) == set(range(K))


def test_em_says_when_it_has_not_converged(m1, caplog):
    _, d = m1
    with caplog.at_level(logging.WARNING):
        fit_semi_supervised(d[["x_0"]].to_numpy(), d[["y_0"]].to_numpy(), 2, n_inits=1, max_iter=2)
    assert "had not converged" in caplog.text


# --- a regime that never comes back ------------------------------------------


def test_regime_left_for_good_is_reported():
    with pytest.warns(UserWarning, match=r"Regime\(s\) \[0\] have probability 0"):
        pi = GSSParams._compute_stationary(np.array([[0.99, 0.01], [0.0, 1.0]]))
    np.testing.assert_allclose(pi, [0, 1], atol=1e-12)


# --- column n ----------------------------------------------------------------


def test_step_problem():
    assert step_problem([5, 6, 7]) is None
    assert step_problem([3]) is None
    assert "1 is followed by 3" in step_problem([0, 1, 3, 4])
    assert step_problem([0, np.nan, 2]) is not None


@pytest.mark.parametrize("change", [lambda d: d[d.n != 7], lambda d: d.iloc[::-1]])
def test_rows_must_be_consecutive(m1, tmp_path, caplog, capsys, change):
    params, d = m1
    f = tmp_path / "gap.csv"
    change(d).to_csv(f, index=False)
    for need_r in (True, False):
        with pytest.raises(ValueError, match="column n must go up by 1"):
            supervised._read_csv(f, need_r)
    with caplog.at_level(logging.WARNING):
        GSSFilter(params, mode="ngh_kf").run_csv(f)
    assert "column n must go up by 1" in caplog.text
    assert main_filter(["-m", "M1", str(f), "-f", "exact", "-o", str(tmp_path / "o.csv")]) == 0
    assert "column n must go up by 1" in capsys.readouterr().err


# --- files that used to be misread -------------------------------------------


def test_excel_utf8_file(m1, tmp_path):
    f = tmp_path / "excel.csv"
    m1[1].to_csv(f, index=False, encoding="utf-8-sig")
    assert supervised._read_csv(f)[1].shape == (400, 1)
    u = tmp_path / "u.csv"
    u.write_text("1.0\n2.0\n3.0\n", encoding="utf-8-sig")  # no header: row 1 was skipped
    np.testing.assert_array_equal(make_input(str(u), 2, 1), [[1.0], [2.0]])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_value_names_the_row(m1, tmp_path, bad):
    params, d = m1
    d = d.copy()
    d.loc[9, "y_0"] = bad
    f = tmp_path / "hole.csv"
    d.to_csv(f, index=False, na_rep="nan")
    with pytest.raises(ValueError, match="row 11: missing or infinite"):  # 1 for the header
        supervised._read_csv(f)
    with pytest.raises(ValueError, match="data row 10"):
        GSSFilter(params, mode="ngh_kf").run_csv(f)


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("n,r,x_0,y_0\n,,,\n", "empty"),
        ("n;r;x_0;y_0\n0;0;0,1;0,2\n", "separated by commas"),
        ("n,r,x_0,y_0\n0,1,0.1,0.2\n1,2,0.1,0.2\n", "numbered from 0"),
        ("n,r,x_0,y_0,y_0\n0,0,0.1,0.2,0.3\n", "each one once"),
        ("n,r,x_0,y_1\n0,0,0.1,0.2\n", "must be y_0"),
    ],
)
def test_reader_says_what_is_wrong(tmp_path, text, message):
    f = tmp_path / "f.csv"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        supervised._read_csv(f)


def test_reader_skips_blank_lines_and_other_columns(tmp_path):
    f = tmp_path / "f.csv"
    f.write_text("n,r,x_0,y_0,x_pos\n0,0,1,2,9\n1,1,3,4,9\n\n,,,,\n", encoding="utf-8")
    rs, xs, ys, K, q, s = supervised._read_csv(f)
    assert (K, q, s) == (2, 1, 1)
    np.testing.assert_array_equal(np.column_stack([rs, xs, ys]), [[0, 1, 2], [1, 3, 4]])


def test_filter_command_says_what_is_wrong(m1, tmp_path, capsys):
    f = tmp_path / "f.csv"
    args = ["-m", "M1", str(f), "-f", "exact", "-o", str(tmp_path / "o.csv")]
    for text, message in (("n,y_0\n", "no data row"), ("n;y_0\n0;1\n", "separated by commas")):
        f.write_text(text, encoding="utf-8")
        assert main_filter(args) == 2
        assert message in capsys.readouterr().err
    d = m1[1]
    d.assign(r=d.r + 1, y_1=0.0).to_csv(f, index=False)
    assert main_filter(args) == 0
    out = capsys.readouterr()
    assert "only y_0 is used" in out.err and "from 1 to 2" in out.err
    assert "regime_error" not in out.out
    d.to_csv(f, index=False)
    assert main_filter(args) == 0
    out = capsys.readouterr()
    assert out.err == "" and "regime_error_relabelled" in out.out


def test_relabelled_error_rate():
    R = np.array([0, 0, 1, 1, 2, 2])
    assert _relabelled_error_rate(np.array([2, 2, 0, 0, 1, 1]), R, 3) == 0
    assert _relabelled_error_rate(np.array([2, 2, 0, 0, 1, 0]), R, 3) == pytest.approx(1 / 6)


# --- model file --------------------------------------------------------------


@pytest.mark.parametrize("name", ["my-model.py", "2026_flow.py", "final model.py", "no_suffix"])
def test_learned_model_loads_whatever_its_name(m1, tmp_path, monkeypatch, capsys, name):
    csv = tmp_path / 'a "b" \\Users.csv' if sys.platform != "win32" else tmp_path / "a.csv"
    m1[1].to_csv(csv, index=False)
    out = tmp_path / name
    learn(monkeypatch, supervised, csv, "--constraint", "ab", "--output", out)
    out = out if out.suffix else out.with_name(out.name + ".py")
    assert str(out) in capsys.readouterr().out
    params, _ = load_params(str(out))
    assert np.isfinite(run_filter("exact", params, m1[1][["y_0"]].to_numpy())["E_x"]).all()


@pytest.mark.parametrize("stem, name", [("none", "ModelNone"), ("--", "Model"), ("m_K2", "MK2")])
def test_class_name_is_valid(stem, name):
    assert supervised._class_name_from_stem(stem) == name


def test_semi_supervised_command_without_regimes(m1, tmp_path, monkeypatch, capsys):
    """No column r; the model goes to the current directory and is never overwritten."""
    csv = tmp_path / "xy.csv"
    m1[1].drop(columns="r").to_csv(csv, index=False)
    monkeypatch.chdir(tmp_path)
    args = (csv, "-K", 2, "--n-inits", 1, "--max-iter", 3, "--seed", 0)
    learn(monkeypatch, semi_supervised, *args)
    text = (tmp_path / "model_em_K2_q1_s1.py").read_text(encoding="utf-8")
    assert "Baum-Welch EM" in text
    with pytest.raises(SystemExit):
        learn(monkeypatch, semi_supervised, *args)
    assert "exists" in capsys.readouterr().err
    assert (tmp_path / "model_em_K2_q1_s1.py").read_text(encoding="utf-8") == text


def test_gui_refuses_or_reports_a_bad_file(m1, tmp_path, monkeypatch, request):
    pytest.importorskip("PyQt6")
    qtbot = request.getfixturevalue("qtbot")
    from awesometmc.gui import main_window

    shown: list[str] = []
    for kind in ("critical", "warning"):
        monkeypatch.setattr(main_window.QMessageBox, kind, lambda *a, **k: shown.append(a[2]))
    win = main_window.GSSMainWindow(K=2, q=1, s=1)
    qtbot.addWidget(win)
    monkeypatch.setattr(win, "_push_recent_csv", lambda path: None)
    f = tmp_path / "f.csv"
    d = m1[1]
    d.to_csv(f, index=False, encoding="utf-8-sig")
    win._load_csv_from(str(f))
    assert shown == [] and win._state.can_filter()
    d[d.n != 7].to_csv(f, index=False)
    win._load_csv_from(str(f))
    assert "must go up by 1" in shown.pop()
    d.assign(y_0=d.y_0.where(d.n != 7)).to_csv(f, index=False, na_rep="nan")
    win._load_csv_from(str(f))
    assert "missing or infinite" in shown.pop()
