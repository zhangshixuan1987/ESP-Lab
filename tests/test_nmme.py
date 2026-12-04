"""NMME models load in parallel for any number of models, in model order."""

from __future__ import annotations

import argparse
import importlib.util
import os
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from esp_lab.utils import calendar_utils as cal
from workflows.modes_of_variability import analysis


@pytest.mark.parametrize(
    ("requested", "models", "expected"),
    [
        (0, 0, 0),    # no models: nothing to load (caller reports the error)
        (0, 1, 1),    # one model: sequential
        (0, 5, 5),    # fewer than the cap: one worker per model
        (0, 23, 23),
        (0, 40, analysis.NMME_MAX_WORKERS),  # more than the cap: the rest queue
        (1, 23, 1),   # explicit sequential
        (8, 23, 8),
        (64, 5, 5),   # never more workers than models
        (-1, 3, 3),
    ],
)
def test_worker_count_for_any_number_of_models(requested, models, expected):
    assert analysis.nmme_worker_count(requested, models) == expected


def test_cli_default_is_one_worker_per_model():
    args = analysis.parse_args(["--modes", "PDO", "--sources", "obs", "--outdir", "/tmp/unused"])
    assert args.nmme_workers == 0


def test_sequential_path_keeps_order_and_reports_failures(monkeypatch):
    def fake(model, init_month, settings, args, grid):
        if model == "bad":
            raise RuntimeError("broken archive")
        return f"{model}-{init_month}"

    monkeypatch.setattr(analysis, "_prepare_nmme_model", fake)
    args = argparse.Namespace(nmme_workers=1)
    out = list(analysis._load_nmme_models(["a", "bad", "c"], 5, {}, args, None))
    assert [m for m, _, _ in out] == ["a", "bad", "c"]
    assert out[0][1] == "a-5" and out[2][1] == "c-5"
    assert out[1][1] is None and "broken archive" in str(out[1][2])


def test_args_without_the_option_stay_sequential(monkeypatch):
    calls = []
    monkeypatch.setattr(analysis, "_prepare_nmme_model", lambda m, *a: calls.append(m) or m)
    out = list(analysis._load_nmme_models(["x", "y"], 11, {}, argparse.Namespace(), None))
    assert calls == ["x", "y"] and [r for _, r, _ in out] == ["x", "y"]


def test_broken_worker_pool_falls_back_to_sequential(monkeypatch):
    from concurrent.futures import Future, process as futures_process

    class BrokenPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, *args, **kwargs):
            future = Future()
            future.set_exception(futures_process.BrokenProcessPool("worker died"))
            return future

    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", BrokenPool)
    monkeypatch.setattr(analysis, "_prepare_nmme_model", lambda m, *a: f"{m}-ok")
    out = list(analysis._load_nmme_models(["a", "b", "c"], 5, {}, argparse.Namespace(nmme_workers=0), None))
    assert [(m, r, e) for m, r, e in out] == [("a", "a-ok", None), ("b", "b-ok", None), ("c", "c-ok", None)]


# ------------------------------------------------------------------------
# Opt-in real-cache NMME source-adapter smoke test
# ------------------------------------------------------------------------
def test_cmc1_prmsl_native_leads_are_not_padded():
    root = os.environ.get("ESP_LAB_NMME_SMOKE_ROOT")
    if not root:
        pytest.skip("Set ESP_LAB_NMME_SMOKE_ROOT to run the real NMME cache smoke test.")
    args = Namespace(
        nmme_root=Path(root), nmme_models=["CMC1-CanCM3"], nmme_field="auto",
        nmme_chunks="", nmme_sst_land_mask=True, nmme_fixed_dir=analysis.NMME_FIXED_DIR,
        start_year=1991, end_year=2009, monthly_nlead=12,
    )
    raw = analysis.nmme_field_dataset(2, analysis.mode_settings("NAO"), args)
    assert list(raw.L.values) == list(range(1, 13))
    assert list(raw.M.values) == [f"CMC1-CanCM3:M{i:03d}" for i in range(1, 11)]
    assert raw["PSL"].attrs["units"] == "Pa"

    seasonal = cal.mon_to_seas_dask(raw)
    seasonal, psl = analysis.drop_empty_leads(seasonal, seasonal["PSL"])
    assert list(psl.L.values) == [3, 6, 9]
    assert np.isfinite(psl.values).any()


def test_cmc1_sst_native_leads_and_mask_are_not_padded(tmp_path):
    """Exercise the notebook-confirmed temperature-mode NMME adapter path."""
    root = os.environ.get("ESP_LAB_NMME_SMOKE_ROOT")
    if not root:
        pytest.skip("Set ESP_LAB_NMME_SMOKE_ROOT to run the real NMME cache smoke test.")
    args = Namespace(
        nmme_root=Path(root), nmme_models=["CMC1-CanCM3"], nmme_field="auto",
        nmme_chunks="", nmme_sst_land_mask=True, nmme_fixed_dir=tmp_path,
        start_year=1991, end_year=2009, monthly_nlead=12,
    )
    raw = analysis.nmme_field_dataset(2, analysis.mode_settings("PDO"), args)

    assert list(raw.L.values) == list(range(1, 13))
    assert list(raw.M.values) == [f"CMC1-CanCM3:M{i:03d}" for i in range(1, 11)]
    assert raw["SST"].attrs["nmme_sst_land_mask"] == "True"
    assert "nmme_sst_mask_version" in raw["SST"].attrs

    seasonal = cal.mon_to_seas_dask(raw)
    seasonal, sst = analysis.drop_empty_leads(seasonal, seasonal["SST"])
    assert list(sst.L.values) == [3, 6, 9]
    assert np.isfinite(sst.values).any()


# ------------------------------------------------------------------------
# Defaults and anomaly re-centering of scripts/render_nmme_comparison.py
# ------------------------------------------------------------------------
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_nmme_comparison.py"
SPEC = importlib.util.spec_from_file_location("render_nmme_comparison", SCRIPT)
render = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(render)


def test_defaults_are_the_recommended_cohort():
    args = render.parse_args(["--diag-root", "d", "--nmme-root", "n", "--outdir", "o"])
    assert args.years == [1982, 2010]
    assert args.models == "auto"
    assert args.single_model is None
    assert args.init_months == [5, 11]
    assert args.min_members == 4


def test_explicit_models_and_years_pass_through():
    args = render.parse_args([
        "--diag-root", "d", "--nmme-root", "n", "--outdir", "o",
        "--years", "1991", "2009", "--models", "CMC1-CanCM3", "CanCM4i",
    ])
    assert args.years == [1991, 2009]
    assert args.models == ["CMC1-CanCM3", "CanCM4i"]


def test_recenter_removes_each_models_own_mean_over_the_cohort():
    values = np.array([[[1.0, 3.0, 10.0]], [[3.0, 5.0, 14.0]]])  # (Y=2, L=1, M=3)
    index = xr.DataArray(values, dims=("Y", "L", "M"),
                         coords={"Y": [1990, 1991], "L": [1], "M": ["A:1", "A:2", "B:1"]})
    centered = render.recenter_by_model(index)
    np.testing.assert_allclose(centered.sel(M=["A:1", "A:2"]).mean(("Y", "M")), 0.0)
    np.testing.assert_allclose(centered.sel(M="B:1").values.ravel(), [-2.0, 2.0])


def test_product_paths_follow_the_processor_layout(tmp_path):
    path = render.mode_index_path(tmp_path, "NMME", "PDO", 11)
    assert path == tmp_path / "NMME/modes_variability/modes/pdo/indices/NMME_init11_pdo.nc"


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc to count open files")
def test_closing_an_nmme_member_releases_its_file(tmp_path):
    import os

    from workflows.modes_of_variability.analysis import nmme_member_dataset

    member_dir = tmp_path / "MODEL" / "prmsl" / "M001"
    member_dir.mkdir(parents=True)
    path = member_dir / "prmsl_MODEL_M001_S198005.nc"
    xr.Dataset(
        {"prmsl": (("S", "L", "Y", "X"), np.ones((1, 2, 2, 2)))},
        coords={"S": ("S", [245.0], {"units": "months since 1960-01-01", "calendar": "360_day"}),
                "L": [0.5, 1.5], "Y": [0.0, 1.0], "X": [0.0, 1.0]},
    ).to_netcdf(path)

    def open_files():
        return sum(os.path.realpath(f"/proc/self/fd/{fd}") == str(path) for fd in os.listdir("/proc/self/fd"))

    member = nmme_member_dataset(member_dir, model="MODEL", member="M001", field="prmsl", chunks={})
    member["prmsl"].load()
    assert open_files() == 1
    member.close()
    assert open_files() == 0
