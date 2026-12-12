"""Tests for reusable modes-of-variability teleconnection products."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from workflows.diagnostics import mov_teleconnections as mov_telecon
from workflows.modes_of_variability import teleconnections


def _reference_products(tmp_path: Path) -> dict[str, dict[str, str]]:
    root = tmp_path / "observations" / "modes_variability"
    field_path = root / "fields" / "era5_psl.nc"
    index_path = root / "modes" / "nam" / "indices" / "era5_nam_reference.nc"
    field_path.parent.mkdir(parents=True)
    index_path.parent.mkdir(parents=True)
    time = pd.date_range("2000-01-01", "2004-12-01", freq="MS")
    signal = (
        np.sin(np.arange(time.size) * 2 * np.pi / 12)
        + np.repeat(np.arange(5, dtype=float), 12)
    )
    spatial = np.array([[1.0, 2.0], [-1.0, -2.0]])
    field = signal[:, None, None] * spatial[None, :, :]
    xr.Dataset(
        {"PSL_anom": (("time", "lat", "lon"), field)},
        coords={"time": time, "lat": [-30.0, 30.0], "lon": [0.0, 180.0]},
    ).to_netcdf(field_path)
    xr.Dataset(
        {
            "mode_index": ("time", signal),
            "mode_pattern": (
                ("target_month", "lat", "lon"), np.ones((12, 2, 2))
            ),
        },
        coords={
            "time": time, "target_month": np.arange(1, 13),
            "lat": [-30.0, 30.0], "lon": [0.0, 180.0],
        },
    ).to_netcdf(index_path)
    return {"NAM:reference": {"field": str(field_path), "index": str(index_path)}}


def test_auto_writes_and_reuses_reference_teleconnection(tmp_path):
    products = _reference_products(tmp_path)
    first = teleconnections.ensure_products(products, ensure_mode="auto", fdr=False)
    second = teleconnections.ensure_products(products, ensure_mode="auto", fdr=False)

    assert first == {"NAM:reference": "written"}
    assert second == {"NAM:reference": "reused"}
    details = products["NAM:reference"]
    path = teleconnections.output_path(
        "NAM:reference", Path(details["index"]), Path(details["field"])
    )
    with xr.open_dataset(path) as dataset:
        assert dataset["mode_global_regression_pattern"].dims == (
            "target_month", "lat", "lon"
        )
        assert bool(
            (dataset["mode_global_regression_sample_size"] >= 3).all()
        )


def test_require_rejects_stale_teleconnection(tmp_path):
    products = _reference_products(tmp_path)
    teleconnections.ensure_products(products, ensure_mode="auto", fdr=False)
    field_path = Path(products["NAM:reference"]["field"])
    field_path.touch()

    with pytest.raises(RuntimeError, match="incompatible"):
        teleconnections.ensure_products(products, ensure_mode="require", fdr=False)


def test_output_filename_leads_with_source_token():
    assert (
        teleconnections.output_filename("AMO:JRA55_FOSIRL_init05")
        == "JRA55_FOSIRL_init05_AMO_global_teleconnection.nc"
    )
    assert (
        teleconnections.output_filename("NAM:reference")
        == "reference_NAM_global_teleconnection.nc"
    )


# ------------------------------------------------------------------------
# Unit tests for MOV teleconnections diagnostics workflow
# ------------------------------------------------------------------------
def test_mov_modes_registry():
    assert "NAM" in mov_telecon.MOV_MODES
    assert "NAO" in mov_telecon.MOV_MODES
    assert "SAM" in mov_telecon.MOV_MODES
    assert "PNA" in mov_telecon.MOV_MODES
    assert "PDO" in mov_telecon.MOV_MODES
    assert mov_telecon.MOV_MODES["NAM"]["kind"] == "pressure"
    assert mov_telecon.MOV_MODES["PDO"]["kind"] == "temperature"


def test_upstream_mov_paths_default():
    diag_root = Path("/tmp/mock_diag_root")
    fcst, obs = mov_telecon.upstream_mov_paths("E3SM-FOSIRL", 5, "NAM", diag_root=diag_root)
    assert fcst == diag_root / "JRA55_FOSIRL/modes_variability/modes/nam/indices/JRA55_FOSIRL_init05_nam.nc"
    assert obs == diag_root / "observations/modes_variability/modes/nam/indices/era5_nam_reference.nc"


def test_upstream_mov_paths_with_manifest(tmp_path):
    manifest_fcst = tmp_path / "custom_fcst.nc"
    manifest_obs = tmp_path / "custom_obs.nc"
    manifest_fcst.touch()
    manifest_obs.touch()

    manifest = {
        "products": {
            "NAM:JRA55_FOSIRL_init05": {"index": str(manifest_fcst)},
            "NAM:reference": {"index": str(manifest_obs)},
        }
    }
    fcst, obs = mov_telecon.upstream_mov_paths("E3SM-FOSIRL", 5, "NAM", manifest=manifest)
    assert fcst == manifest_fcst
    assert obs == manifest_obs


def test_mov_provenance_fingerprint():
    config = {
        "selection": {"upstream_mode": "NAM", "systems": ["E3SM-FOSIRL"]},
        "analysis": {"detrend": True},
    }
    with tempfile.NamedTemporaryFile() as tmp:
        p = Path(tmp.name)
        fp1 = mov_telecon.compute_mov_provenance_fingerprint(config, [p])
        fp2 = mov_telecon.compute_mov_provenance_fingerprint(config, [p])
        assert fp1 == fp2
        assert len(fp1) == 16


def test_mov_cache_path_is_descriptive_and_stable(tmp_path):
    config = {
        "paths": {"output_dir": str(tmp_path)},
        "selection": {
            "upstream_mode": "npo",
            "downstream_variable": "H2OSOI",
            "verification_years": [1981, 2011],
        },
    }

    assert mov_telecon.mov_teleconnection_cache_path(config) == (
        tmp_path / "teleconnection_NPO_H2OSOI_verify1981_2011_1x1deg.nc"
    )
    # The resolution tag keeps 1-degree and 5-degree products apart.
    config["regrid"] = {"target_dlat": 5.0, "target_dlon": 5.0, "method": "conservative", "periodic": True}
    assert mov_telecon.mov_teleconnection_cache_path(config) == (
        tmp_path / "teleconnection_NPO_H2OSOI_verify1981_2011_5x5deg.nc"
    )


def test_open_mov_cache_requires_matching_schema_and_fingerprint(tmp_path):
    cache = tmp_path / "teleconnection_NPO_H2OSOI_verify1981_2011.nc"
    xr.Dataset({"value": ("x", [1.0])}, attrs={
        "schema": "mov_teleconnection_metrics_v1",
        "fingerprint": "current",
    }).to_netcdf(cache)

    loaded = mov_telecon._open_compatible_mov_cache(cache, "current")
    assert loaded is not None
    loaded.close()
    assert mov_telecon._open_compatible_mov_cache(cache, "stale") is None


def test_build_inventory_reports_missing_upstream_index(tmp_path):
    assert mov_telecon.E3SM_CASES["E3SM-4DEnVarOcn"]["supports_land"] is True

    config = {
        "paths": {"diag_root": str(tmp_path)},
        "selection": {
            "upstream_mode": "NAM",
            "systems": ["E3SM-4DEnVarOcn"],
            "init_months": [5],
            "downstream_variables": ["H2OSNO", "TREFHT"],
            "target_grid": "latlon_1.0x1.0_periodic-True",
        },
        "cache": {"allow_ambiguous_matches": False},
    }

    inv = mov_telecon.build_mov_teleconnection_inventory(config)
    assert len(inv) == 2

    # A requested experiment must not disappear silently when its MOV index is absent.
    h2osno_row = inv.query("variable == 'H2OSNO'").iloc[0]
    assert h2osno_row["status"] == "missing"
    assert "NAM index not computed" in h2osno_row["detail"]

    # Atmospheric rows follow the same strict missing-input policy.
    trefht_row = inv.query("variable == 'TREFHT'").iloc[0]
    assert trefht_row["status"] == "missing"
    assert "NAM index not computed" in trefht_row["detail"]


def test_ensure_upstream_products_prepares_missing_downstream_fields(tmp_path, monkeypatch):
    index_forecast = tmp_path / "index-model.nc"
    index_observed = tmp_path / "index-obs.nc"
    index_forecast.touch()
    index_observed.touch()
    missing = pd.DataFrame([{
        "system": "E3SM-FOSIRL", "init_month": 5, "mode": "NAM",
        "variable": "TREFHT", "index_forecast": str(index_forecast),
        "index_observed": str(index_observed), "field_forecast": None,
        "field_observed": None, "status": "missing", "detail": "missing field",
    }])
    ready = missing.assign(
        field_forecast=str(tmp_path / "field-model.nc"),
        field_observed=str(tmp_path / "field-obs.nc"), status="ready", detail="",
    )
    inventories = iter([missing, ready])
    monkeypatch.setattr(
        mov_telecon, "build_mov_teleconnection_inventory", lambda config: next(inventories)
    )

    from workflows.diagnostics import teleconnection_inputs as preparation

    calls = []
    monkeypatch.setattr(
        preparation, "prepare_atmospheric_observation",
        lambda *args, **kwargs: calls.append(("obs", args, kwargs)),
    )
    monkeypatch.setattr(
        preparation, "prepare_atmospheric_model",
        lambda *args, **kwargs: calls.append(("model", args, kwargs)),
    )
    config = {"inputs": {"mode": "auto"}}

    result = mov_telecon.ensure_upstream_products(config)

    assert result.status.tolist() == ["ready"]
    assert [call[0] for call in calls] == ["obs", "model"]


def _synthetic_mov_inputs(obs_start_year):
    """MOV index and a field for starts 1980-2018 (May), observations of the
    field only from ``obs_start_year`` (C3S TWSA starts 2002)."""
    import pandas as pd

    rng = np.random.default_rng(0)
    years = np.arange(1980, 2019)
    leads = np.array([1, 2, 3])
    valid = np.array([[np.datetime64(f"{y}-{5 + l - 1:02d}-15") for l in leads] for y in years])
    time = xr.DataArray(valid, dims=("Y", "L"), coords={"Y": years, "L": leads})
    signal = rng.standard_normal((years.size, 2, leads.size))
    idx_fcst = xr.DataArray(signal, dims=("Y", "M", "L"), coords={"Y": years, "L": leads})
    lat, lon = np.array([-2.5, 2.5]), np.array([2.5, 7.5])
    field = signal[..., None, None] + 0.5 * rng.standard_normal((years.size, 2, leads.size, 2, 2))
    fld_fcst = xr.DataArray(field, dims=("Y", "M", "L", "lat", "lon"),
                            coords={"Y": years, "L": leads, "lat": lat, "lon": lon})
    obs_time = pd.date_range("1979-01-15", "2020-12-15", freq="MS") + pd.Timedelta(days=14)
    idx_obs = xr.DataArray(rng.standard_normal(obs_time.size), dims="time", coords={"time": obs_time})
    fld = idx_obs.values[:, None, None] + 0.5 * rng.standard_normal((obs_time.size, 2, 2))
    fld_obs = xr.DataArray(fld, dims=("time", "lat", "lon"),
                           coords={"time": obs_time, "lat": lat, "lon": lon})
    fld_obs = fld_obs.where(fld_obs.time.dt.year >= obs_start_year)
    return idx_fcst, time, idx_obs, fld_fcst, time, fld_obs, []


def test_short_observed_record_uses_the_per_variable_minimum(monkeypatch):
    monkeypatch.setattr(mov_telecon, "open_mov_inputs", lambda *a, **k: _synthetic_mov_inputs(2002))
    config = {
        "selection": {"climatology_years": (1981, 2010), "verification_years": (1980, 2018), "leads": "all"},
        "analysis": {"detrend": False, "minimum_years": 20, "area_weighted": False,
                     "minimum_years_by_variable": {}},
    }
    flat = mov_telecon.compute_system_mov_teleconnection("E3SM-FOSIRL", 5, "TWS", config)
    assert flat.observed_correlation.isnull().all()      # 17 GRACE-era years < 20
    assert flat.model_correlation.notnull().all()

    config["analysis"]["minimum_years_by_variable"] = {"TWS": 7}
    tws = mov_telecon.compute_system_mov_teleconnection("E3SM-FOSIRL", 5, "TWS", config)
    assert tws.observed_correlation.notnull().all()
    assert int(tws.observed_sample_count.max()) == 17


def test_teleconnection_notebooks_share_the_per_variable_minimum_years():
    """3b, 4c and 5b use one threshold per variable, the shared module values."""
    import ast
    import json
    import re
    from pathlib import Path

    from workflows.diagnostics import sst_teleconnections as st

    root = Path(__file__).resolve().parents[1] / "jupyter"
    for name in ("3b_sst_telecon", "4c_eli_telecon", "5b_atm_mov_telecon", "5b_ocn_mov_telecon"):
        source = "".join(
            "".join(cell["source"])
            for cell in json.loads((root / f"{name}.ipynb").read_text())["cells"]
            if cell["cell_type"] == "code"
        )
        default = re.search(r'"minimum_years":\s*([^,\n]+),', source).group(1)
        by_variable = re.search(r'"minimum_years_by_variable":\s*(\{[^}]*\})', source).group(1)
        assert ast.literal_eval(default) == st.DEFAULT_MINIMUM_YEARS, name
        assert ast.literal_eval(by_variable) == st.MINIMUM_YEARS_BY_VARIABLE, name


def test_minimum_years_defaults_follow_the_observational_record():
    from workflows.diagnostics import sst_teleconnections as st

    assert st.minimum_years_for_variable({}, "TWS") == 7
    assert st.minimum_years_for_variable({}, "PRECT") == 20
    config = {"analysis": {"minimum_years": 15, "minimum_years_by_variable": {"TWS": 10}}}
    assert st.minimum_years_for_variable(config, "TWS") == 10
    assert st.minimum_years_for_variable(config, "SST") == 15


def test_regression_pvalue_uses_student_t_with_n_minus_two_dof():
    from scipy import stats

    index = xr.DataArray([-2.0, -1.0, 0.0, 1.0, 2.0], dims="time")
    field = xr.DataArray([[-1.0], [-1.5], [0.5], [0.0], [2.0]], dims=("time", "lat"),
                         coords={"lat": [0.0]})

    result = teleconnections.regression_map(
        field, index, standardize_index=True, alpha=0.05, fdr=False
    )

    r = result["regression_r"].item()
    t_value = r * np.sqrt(3.0 / (1.0 - r * r))
    np.testing.assert_allclose(result["regression_pvalue"], 2.0 * stats.t.sf(abs(t_value), 3))
    assert result["regression_sample_size"].item() == 5


def test_regression_map_uses_paired_samples_at_each_cell():
    index = xr.DataArray([0.0, 1.0, 2.0, 3.0, 4.0], dims="time")
    field = xr.DataArray(
        [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [np.nan, 6.0], [np.nan, 8.0]],
        dims=("time", "lon"),
        coords={"lon": [0.0, 1.0]},
    )

    result = teleconnections.regression_map(
        field, index, standardize_index=False, alpha=0.05, fdr=False
    )

    np.testing.assert_allclose(result["regression_beta"].values, [1.0, 2.0])
    np.testing.assert_allclose(result["regression_r"].values, [1.0, 1.0])
    assert result["regression_sample_size"].values.tolist() == [3, 5]
    # An exact linear fit with at least three pairs is significant (p = 0).
    np.testing.assert_array_equal(result["regression_pvalue"].values, [0.0, 0.0])
    assert result["regression_significant"].values.all()


def test_regression_map_leaves_p_missing_with_two_pairs():
    index = xr.DataArray([0.0, 1.0, 2.0], dims="time")
    field = xr.DataArray([[0.0], [1.0], [np.nan]], dims=("time", "lon"), coords={"lon": [0.0]})

    result = teleconnections.regression_map(
        field, index, standardize_index=False, alpha=0.05, fdr=False
    )
    assert np.isnan(result["regression_pvalue"].item())
    assert not bool(result["regression_significant"].item())
