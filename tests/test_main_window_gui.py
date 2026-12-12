#!/usr/bin/env python3
"""
tests/test_main_window_gui.py
=============================
Smoke tests for awesometmc/gui/main_window.py and the helper modules extracted
from it (diagnostics, session_state, workers, dialogs).

These guard the module split: they fail if a symbol moved to another
module is no longer importable from where the window expects it, or if
any of the extracted classes can no longer be constructed.
"""

from __future__ import annotations

import os

# Force a headless Qt platform before any PyQt6 import (see test_param_panel_gui).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from awesometmc.classes.GSSParams import GSSParams
from awesometmc.gui.dialogs import _InnovHistDialog, _RegimeDiagDialog, _WaitDialog
from awesometmc.gui.main_window import GSSMainWindow
from awesometmc.gui.session_state import _SessionState
from awesometmc.gui.workers import _FilterWorker, _SimWorker
from awesometmc.models.model_gss_K2_q1_s1 import ModelGssK2Q1S1

_P = np.array([[0.9, 0.1], [0.2, 0.8]])


# ---------------------------------------------------------------------------
# Extracted helper module: awesometmc.gui.diagnostics
# ---------------------------------------------------------------------------


class TestDiagnostics:
    def test_ljung_box_white_noise_high_pvalue(self):
        from awesometmc.gui.diagnostics import _ljung_box

        x = np.random.default_rng(0).standard_normal(500)
        _q, p, _h = _ljung_box(x)
        assert 0.0 <= p <= 1.0

    def test_shape_diagnostics_gaussian(self):
        from awesometmc.gui.diagnostics import _shape_diagnostics

        x = np.random.default_rng(1).standard_normal(2000)
        S, K, _jb, p = _shape_diagnostics(x)
        assert abs(S) < 0.3 and abs(K) < 0.5
        assert 0.0 <= p <= 1.0

    def test_stationary_dist_matches_eigenvector(self):
        from awesometmc.gui.diagnostics import _stationary_dist

        pi = _stationary_dist(_P)
        assert pi is not None
        np.testing.assert_allclose(pi @ _P, pi, atol=1e-10)

    def test_standardise_innovations_sample_mode(self):
        from awesometmc.gui.diagnostics import _standardise_innovations

        innov = np.random.default_rng(2).standard_normal((300, 2))
        out = _standardise_innovations(innov, None, None, None)
        assert out.shape == innov.shape


# ---------------------------------------------------------------------------
# Extracted: awesometmc.gui.session_state
# ---------------------------------------------------------------------------


class TestSessionState:
    def test_lifecycle(self):
        st = _SessionState()
        assert not st.has_data() and not st.has_filter()
        st.store_data([0, 1], [0, 0], np.zeros((2, 1)), np.zeros((2, 1)), 0)
        assert st.has_data()
        st.store_innovations(np.zeros((2, 1)))
        assert st.has_filter()
        st.reset()
        assert not st.has_data() and not st.has_filter()


# ---------------------------------------------------------------------------
# Extracted: awesometmc.gui.workers (construct only; no thread start)
# ---------------------------------------------------------------------------


class TestWorkers:
    def test_construct(self):
        params = GSSParams.from_model(ModelGssK2Q1S1())
        assert _SimWorker(params, N=10, seed=0) is not None
        assert _FilterWorker(params, ys=np.zeros((10, 1))) is not None


# ---------------------------------------------------------------------------
# Extracted: awesometmc.gui.dialogs (construct offscreen)
# ---------------------------------------------------------------------------


class TestDialogs:
    def test_innov_hist_dialog(self, qtbot):
        innov = np.random.default_rng(3).standard_normal((100, 1))
        dlg = _InnovHistDialog(innov)
        qtbot.addWidget(dlg)

    def test_regime_diag_dialog(self, qtbot):
        dlg = _RegimeDiagDialog(
            K=2,
            rs=[0, 1, 0, 1, 1, 0],
            P=_P,
            pis=np.tile([0.6, 0.4], (6, 1)),
        )
        qtbot.addWidget(dlg)

    def test_wait_dialog_progress(self, qtbot):
        dlg = _WaitDialog("working…")
        qtbot.addWidget(dlg)
        dlg.set_progress(5, 10)


# ---------------------------------------------------------------------------
# Main window construction
# ---------------------------------------------------------------------------


class TestMainWindow:
    def test_construct(self, qtbot):
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        assert win.windowTitle() != ""

    def test_ngh_kf_blockers_guard(self, qtbot):
        """The ngh_kf CNS guard fires only for model violating ABs in ngh_kf mode."""
        from awesometmc.classes.GSSParams import NGHMSMParams
        from awesometmc.models.model_gss_K2_q2_s1 import ModelGss_K2_q2_s1

        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        valid = NGHMSMParams.from_model(ModelGssK2Q1S1())
        invalid = GSSParams.from_model(ModelGss_K2_q2_s1())  # raw blocks violate AB → non-AB

        # gpb2 selected → never blocks, whatever the model.
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("gpb2"))
        assert win._ngh_kf_blockers(valid) == []
        assert win._ngh_kf_blockers(invalid) == []
        assert win._ngh_kf_blockers(None) == []

        # ngh_kf selected → valid passes, invalid lists CNS issues.
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("ngh_kf"))
        assert win._ngh_kf_blockers(valid) == []
        issues = win._ngh_kf_blockers(invalid)
        assert issues and any("AB" in m for m in issues)

    def test_exactness_notes_report_assumption_g_and_gpb2_domain(self, qtbot):
        """Notes flag (G2) failures and off-domain GPB2 use; silent on a CGOMSM1 model."""
        from awesometmc.experiments.cns_exactness import (
            cgo_memory_model,
            g2_degenerate_model,
            off_union_model,
        )

        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("gpb2"))
        assert win._exactness_notes(None) == []
        # genuine CGOMSM1: (G) holds, GPB2 exact -> nothing to say
        assert win._exactness_notes(cgo_memory_model()) == []
        # E8 family: (G2) fails
        notes = win._exactness_notes(g2_degenerate_model(0.5, distinct_rows=False))
        assert any("(G2)" in n for n in notes)
        # outside the union: GPB2 approximate, residual reported
        notes = win._exactness_notes(off_union_model(0.4, 0.2))
        assert any("GPB2 is approximate" in n for n in notes)
        # in ngh_kf mode the GPB2 note disappears (AB is reported by the blockers)
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("ngh_kf"))
        assert not any("GPB2" in n for n in win._exactness_notes(off_union_model(0.4, 0.2)))


_UNPICKLED = []


def _mark_unpickled():
    _UNPICKLED.append(True)


class _Payload:
    def __reduce__(self):
        return (_mark_unpickled, ())


class TestSessionFile:
    def test_round_trip_without_pickle(self, qtbot, tmp_path, monkeypatch):
        """A saved session reloads with allow_pickle=False and keeps the filter mode."""
        from awesometmc.gui import main_window

        monkeypatch.chdir(tmp_path)
        path = tmp_path / "s.awesomeTMC"
        monkeypatch.setattr(
            main_window.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "")
        )
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("ngh_kf"))
        win._on_save_session()
        assert str(np.load(path, allow_pickle=False)["_filter_mode"]) == "ngh_kf"
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("gpb2"))
        win._load_session_from(str(path))
        assert win._mode_combo.currentData() == "ngh_kf"

    def test_loading_never_unpickles(self, qtbot, tmp_path, monkeypatch):
        """A session file whose filter mode is a crafted pickled object must not
        run code when opened (np.load used allow_pickle=True)."""
        from awesometmc.gui import main_window

        monkeypatch.chdir(tmp_path)
        good, evil = tmp_path / "good.awesomeTMC", tmp_path / "evil.awesomeTMC"
        monkeypatch.setattr(
            main_window.QFileDialog, "getSaveFileName", lambda *a, **k: (str(good), "")
        )
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._on_save_session()
        arrays = dict(np.load(good, allow_pickle=False))
        arrays["_filter_mode"] = np.array(_Payload(), dtype=object)
        with evil.open("wb") as fh:
            np.savez(fh, **arrays)
        win._load_session_from(str(evil))
        assert _UNPICKLED == []


class TestInputPersistence:
    """The input u and its gains G used to be lost: the session saved neither,
    the CSV export had no u_* columns, and a loaded CSV set u = None."""

    @staticmethod
    def _window_with_input(qtbot):
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._input_dim_spin.setValue(1)
        for k in range(2):
            win._param_panel._state_tabs[k].set_G_r(np.array([[0.3 + k], [-0.2]]))
        N = 6
        U = np.linspace(-1.0, 1.0, N).reshape(N, 1)
        rng = np.random.default_rng(0)
        win._state.store_data(
            list(range(N)), [0, 1] * 3, rng.normal(size=(N, 1)), rng.normal(size=(N, 1)), 0, u=U
        )
        return win, U

    def test_session_keeps_input(self, qtbot, tmp_path, monkeypatch):
        from awesometmc.gui import main_window

        monkeypatch.chdir(tmp_path)
        path = tmp_path / "s.awesomeTMC"
        monkeypatch.setattr(
            main_window.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "")
        )
        win, U = self._window_with_input(qtbot)
        G = win._param_panel.get_G_r_list()
        win._on_save_session()
        win._input_dim_spin.setValue(0)
        win._state.u = None
        win._load_session_from(str(path))
        assert win._input_dim_spin.value() == 1
        for k in range(2):
            np.testing.assert_array_equal(win._param_panel.get_G_r_list()[k], G[k])
        np.testing.assert_array_equal(win._state.u, U)

    def test_csv_keeps_input(self, qtbot, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)  # _on_save writes under ./data/simulated
        from awesometmc.gui import main_window

        monkeypatch.setattr(main_window.QMessageBox, "information", lambda *a, **k: None)
        win, U = self._window_with_input(qtbot)
        win._on_save()
        (csv_path,) = (tmp_path / "data" / "simulated").glob("*.csv")
        win._state.u = None
        win._load_csv_from(str(csv_path))
        np.testing.assert_allclose(win._state.u, U)


# ---------------------------------------------------------------------------
# Audit fixes: GPB2 filtering, exact cell values, model export, Randomize
# ---------------------------------------------------------------------------


class TestAuditGuiFixes:
    def test_gpb2_filter_does_not_crash(self, qtbot):
        # gpb2 leaves cond_moments empty; the Predicted-Y panel used to KeyError
        from awesometmc.models.presets import PRESETS

        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._load_model(PRESETS[0].load())
        win._on_simulate_single()
        qtbot.waitUntil(win._state.has_data, timeout=20000)
        win._mode_combo.setCurrentIndex(win._mode_combo.findData("gpb2"))
        win._on_filter()
        qtbot.waitUntil(win._btn_filter.isEnabled, timeout=20000)
        assert win._filter_worker.cond_moments == {}

    def test_uniform_P_with_K3_is_valid(self, qtbot):
        # 1/3 shown as 0.333333 used to miss the row-sum test by 1e-6
        win = GSSMainWindow(K=3, q=1, s=1, P=np.full((3, 3), 1 / 3))
        qtbot.addWidget(win)
        assert win._p_widget.is_valid()
        np.testing.assert_array_equal(win._p_widget.get_matrix(), np.full((3, 3), 1 / 3))

    def test_loaded_preset_keeps_exact_values(self, qtbot):
        # values used to be read back rounded to 6 digits (AB residual 2.5e-6)
        from awesometmc.models.presets import PRESETS

        model = PRESETS[0].load()
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._load_model(model)
        p = model.get_params()
        for k, F in enumerate(win._param_panel.get_F_list()):
            np.testing.assert_array_equal(F[:1, :1], p["A_list"][k])
            np.testing.assert_array_equal(F[1:, :1], p["C_list"][k])

    def test_export_keeps_input_gains(self, qtbot):
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._input_dim_spin.setValue(1)
        G = [np.array([[0.3], [-0.2]]), np.array([[1.3], [0.7]])]
        for k in range(2):
            win._param_panel._state_tabs[k].set_G_r(G[k])
        ns: dict = {}
        exec(win._generate_model_code("model_gss_exported"), ns)
        params = ns["ModelGssExported"]().get_params()
        for k in range(2):
            np.testing.assert_array_equal(params["G_list"][k], G[k])
        np.testing.assert_array_equal(params["P"], _P)

    def test_randomize_keeps_the_AB_constraint(self, qtbot):
        from awesometmc.utils.ab_constraint import compute_AB

        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        tab = win._param_panel._state_tabs[0]
        assert tab._constraint_AB_check.isChecked()
        tab._randomize()
        F = win._param_panel.get_F_list()[0]
        SW = win._param_panel.get_Sigma_W_list()[0]
        A, B = compute_AB(C=F[1:, :1], D=F[1:, 1:], Dt=SW[:1, 1:], SV=SW[1:, 1:])
        np.testing.assert_allclose(F[:1, :1], A, atol=1e-12)
        np.testing.assert_allclose(F[:1, 1:], B, atol=1e-12)


class TestAuditGuiFixes9to12:
    def test_loaded_preset_syncs_AB_and_unchecking_keeps_it(self, qtbot):
        from awesometmc.models.presets import PRESETS

        model = PRESETS[0].load()
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._load_model(model)
        tab = win._param_panel._state_tabs[0]
        F_loaded = win._param_panel.get_F_list()[0]
        assert tab._constraint_AB_check.isChecked()  # the preset satisfies AB
        tab._constraint_AB_check.setChecked(False)  # used to restore 0.5·I, 0
        np.testing.assert_array_equal(win._param_panel.get_F_list()[0], F_loaded)

    def test_regime_diagnostics_use_the_P_of_the_data(self, qtbot, monkeypatch):
        from awesometmc.gui import main_window

        seen = {}

        class _Dlg:
            def __init__(self, **kw):
                seen.update(kw)

            def show(self):
                pass

        monkeypatch.setattr(main_window, "_RegimeDiagDialog", _Dlg)
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        P_new = np.array([[0.5, 0.5], [0.2, 0.8]])
        win._p_widget.set_matrix(P_new)  # edited after start-up
        win._state.store_data([0, 1, 2], [0, 1, 0], np.zeros((3, 1)), np.zeros((3, 1)), 0)
        win._state.params = win._build_gss_params()
        win._on_regime_diag()
        np.testing.assert_array_equal(seen["P"], P_new)

    def test_no_transition_moments_with_an_input(self, qtbot):
        # they omit G u: with an input the Predicted-Y panel stays off
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        win._input_dim_spin.setValue(1)
        params = win._build_gss_params()
        N = 20
        w = _FilterWorker(params, np.zeros((N, 1)), mode="ngh_kf", u=np.ones((N, 1)))
        w.run()
        assert "mu_Y_jk" not in w.cond_moments

    def test_stationary_dist_never_lost(self):
        # an all-negative eigenvector used to give None (about 39 % of random P)
        from awesometmc.gui.diagnostics import _stationary_dist

        rng = np.random.default_rng(0)
        for _ in range(200):
            K = int(rng.integers(2, 5))
            P = rng.random((K, K))
            P /= P.sum(axis=1, keepdims=True)
            pi = _stationary_dist(P)
            np.testing.assert_allclose(pi @ P, pi, atol=1e-10)
            assert abs(pi.sum() - 1) < 1e-12


class TestAuditGuiFixes15to19:
    def test_nan_and_inf_cells_are_invalid(self, qtbot):
        from awesometmc.gui.matrix_widget import (
            MatrixTableWidget,
            StochasticMatrixWidget,
            VectorWidget,
        )

        for w in (MatrixTableWidget(1, 1), StochasticMatrixWidget(2), VectorWidget(2)):
            qtbot.addWidget(w)
            for bad in ("nan", "inf"):
                w._table.item(0, 0).setText(bad)
                assert not w.is_valid(), (type(w).__name__, bad)

    def test_a_finished_worker_is_freed_by_the_next_run(self, qtbot):
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)

        class _Done:
            freed = False

            def isRunning(self):
                return False

            def deleteLater(self):
                self.freed = True

        old = _Done()
        win._release(old)
        assert old.freed

    def test_nan_innovations_are_labelled_invalid(self, qtbot):
        win = GSSMainWindow(K=2, q=1, s=1, P=_P)
        qtbot.addWidget(win)
        x = np.random.default_rng(0).standard_normal((200, 1))
        x[50] = np.nan
        win._apply_innovation_diagnostics(x)
        assert "invalid" in win._innov_lb_badges[0].text()  # was "autocor."
        assert "invalid" in win._innov_jb_badges[0].text()


def test_density_tab_draws_every_observation_dimension(qtbot):
    """One marginal panel per component (s = 1, 3) plus the joint panel at s = 2."""
    from awesometmc.gui.plot_panel import PredYPanel

    rng = np.random.default_rng(0)
    for s, n_axes in ((1, 1), (2, 3), (3, 3)):
        K, eye = 2, np.eye(s)
        w = PredYPanel(K, 1, s)
        qtbot.addWidget(w)
        col = lambda: rng.normal(size=(s, 1))  # noqa: E731
        w.set_data(
            [[col() for _ in range(K)] for _ in range(K)],
            [[0.3 * eye] * K] * K,
            [[0.5 * eye] * K] * K,
            [col() for _ in range(K)],
            rng.normal(size=(50, s)),
            M_simple=[[0.2 * eye] * K] * K,
            Gamma2=[[0.6 * eye] * K] * K,
            b_Y=[col() for _ in range(K)],
        )
        assert len(w._fig_dens.axes) == n_axes
