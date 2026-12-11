"""run_simulations.run_all must not overwrite results with NaN rows when an
optional dependency is missing (every trial would fail the same way)."""

from __future__ import annotations

import builtins

import pytest

from awesometmc.experiments.run_simulations import run_all


def test_missing_optional_dependency_stops_the_run(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def no_statsmodels(name, *args, **kwargs):
        if name.startswith("statsmodels"):
            raise ImportError("No module named 'statsmodels'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_statsmodels)
    with pytest.raises(ImportError):
        run_all(models=("M1",), N_list=(50,), n_runs=1, output_dir=tmp_path, verbose=False)
    assert not list(tmp_path.glob("*.csv"))
