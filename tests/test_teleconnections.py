"""Unit tests for SST teleconnections diagnostics workflow."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.base import is_dask_collection

from esp_lab.utils.resource_utils import ResourceTracker
from workflows.diagnostics import (
    sst_teleconnections as telecon,
    telecon_summary_figure as figures,
    teleconnection_inputs as inputs,
)


def test_tws_is_registered_with_anomaly_reference():
    assert telecon.DOWNSTREAM_VARIABLES["TWS"] == {
        "realm": "lnd",
        "family": "land",
        "label": "total water storage anomaly",
        "reference": "C3S_TWSA",
        "units": "mm",
        "reference_is_anomaly": True,
    }


def test_monthly_anomaly_preserves_precomputed_reference_anomaly():
    time = pd.date_range("2002-01-01", periods=24, freq="MS")
    anomaly = xr.DataArray(
        np.arange(24, dtype=float),
        dims="time",
        coords={"time": time},
        attrs={"reference_is_anomaly": "true"},
    )

    result = telecon.monthly_anomaly(anomaly, (1981, 2010))

    assert result.identical(anomaly)


def test_upstream_eli_paths_support_regridded_and_native_caches(tmp_path):
    regridded, observed = telecon.upstream_sst_paths(
        "E3SM-4DEnVarOcn", 5, "ELI", diag_root=tmp_path
    )
    native, native_observed = telecon.upstream_sst_paths(
        "E3SM-4DEnVarOcn", 11, "ELI", diag_root=tmp_path, eli_grid="native"
    )

    assert regridded == (
        tmp_path / "4DEnVarOcn/sst_index/timeseries/4DEnVarOcn_init05_ELI_y1980-2011_N10_M24_seas.nc"
    )
    assert native == (
        tmp_path / "4DEnVarOcn/sst_index/timeseries/4DEnVarOcn_init11_ELI_native_y1980-2011_N10_M24_seas.nc"
    )
    assert observed == tmp_path / "observations/sst_index/timeseries/HadISST1.1_sst_ELI_seas.nc"
    assert native_observed == observed
    assert "ELI" in telecon.SUPPORTED_UPSTREAM_INDICES


def test_open_inputs_reads_eli_variable(monkeypatch, tmp_path):
    paths = [tmp_path / name for name in ("index-model.nc", "index-obs.nc", "field-model.nc", "field-obs.nc")]
    datasets = {
        paths[0]: xr.Dataset({"eli": ("sample", [180.0]), "time": ("sample", [0])}),
        paths[1]: xr.Dataset({"eli": ("time", [181.0])}),
        paths[2]: xr.Dataset({"anomaly": ("sample", [1.0]), "time": ("sample", [0])}),
        paths[3]: xr.Dataset({"observation": ("time", [2.0])}),
    }
    monkeypatch.setattr(telecon, "upstream_sst_paths", lambda *args, **kwargs: tuple(paths[:2]))
    monkeypatch.setattr(telecon, "resolve_downstream_paths", lambda *args, **kwargs: tuple(paths[2:]))
    monkeypatch.setattr(telecon, "open_dataset_readonly", lambda path: datasets[Path(path)])
    config = {
        "paths": {"diag_root": str(tmp_path)},
        "selection": {"upstream_index": "ELI"},
        "regrid": {"target_dlat": 5.0, "target_dlon": 5.0, "method": "conservative", "periodic": True},
        "cache": {"allow_ambiguous_matches": False},
        "inputs": {"eli_grid": "regridded"},
    }

    index_forecast, _, index_observed, *_ = telecon.open_inputs(
        "E3SM-FOSIRL", 5, "PRECT", config
    )

    assert index_forecast.name == "eli"
    assert index_observed.name == "eli"


def test_open_inputs_supports_tracked_dask_reads(monkeypatch, tmp_path):
    paths = [
        tmp_path / name
        for name in ("index-model.nc", "index-obs.nc", "field-model.nc", "field-obs.nc")
    ]
    xr.Dataset({"eli": ("Y", [180.0]), "time": ("Y", [0])}).to_netcdf(paths[0])
    xr.Dataset({"eli": ("time", [181.0])}).to_netcdf(paths[1])
    xr.Dataset({"anomaly": ("Y", [1.0]), "time": ("Y", [0])}).to_netcdf(paths[2])
    xr.Dataset({"observation": ("time", [2.0])}).to_netcdf(paths[3])
    monkeypatch.setattr(
        telecon, "upstream_sst_paths", lambda *args, **kwargs: tuple(paths[:2])
    )
    monkeypatch.setattr(
        telecon, "resolve_downstream_paths", lambda *args, **kwargs: tuple(paths[2:])
    )
    config = {
        "paths": {"diag_root": str(tmp_path)},
        "selection": {"upstream_index": "ELI"},
        "regrid": {
            "target_dlat": 5.0,
            "target_dlon": 5.0,
            "method": "conservative",
            "periodic": True,
        },
        "cache": {"allow_ambiguous_matches": False},
        "inputs": {"eli_grid": "regridded"},
        "dask": {"chunks": "auto"},
    }
    tracker = ResourceTracker()

    index_forecast, _, index_observed, field_forecast, *_ = telecon.open_inputs(
        "E3SM-FOSIRL", 5, "PRECT", config, resource_tracker=tracker
    )

    assert is_dask_collection(index_forecast.data)
    assert is_dask_collection(index_observed.data)
    assert is_dask_collection(field_forecast.data)
    tracker.close()


def test_downstream_target_grid_supports_independent_and_family_settings():
    config = {
        "selection": {
            "target_grids": {
                "atmosphere": "atm-family-grid",
                "land": "land-family-grid",
                "PRECT": "prect-specific-grid",
            }
        }
    }

    assert telecon.downstream_target_grid(config, "TREFHT") == "atm-family-grid"
    assert telecon.downstream_target_grid(config, "PRECT") == "prect-specific-grid"
    assert telecon.downstream_target_grid(config, "H2OSOI") == "land-family-grid"


def test_downstream_target_grid_builds_cache_identity_from_resolution():
    atmosphere = {
        "selection": {
            "target_grids": {
                "TREFHT": {"dlat": 1.0, "dlon": 2.5, "periodic": True}
            }
        }
    }
    land = {
        "selection": {
            "target_grids": {
                "H2OSOI": {"dlat": 1.0, "dlon": 1.0, "periodic": True}
            }
        }
    }

    assert (
        telecon.downstream_target_grid(atmosphere, "TREFHT")
        == "latlon_1.0x2.5_periodic-True"
    )
    assert telecon.downstream_target_grid(land, "H2OSOI") == "1x1deg_cell_centered"


def test_top_level_regrid_controls_grid_identity_and_method():
    config = {
        "selection": {},
        "regrid": {
            "target_dlat": 5.0,
            "target_dlon": 5.0,
            "method": "conservative",
            "periodic": True,
        },
    }

    assert (
        telecon.downstream_target_grid(config, "TREFHT")
        == "latlon_5.0x5.0_periodic-True"
    )
    assert telecon.downstream_target_grid(config, "H2OSOI") == "5x5deg_cell_centered"
    assert telecon.downstream_regrid_method(config) == "conservative"


def test_top_level_regrid_requires_complete_valid_settings():
    with pytest.raises(ValueError, match="missing required settings"):
        telecon.downstream_target_grid(
            {"selection": {}, "regrid": {"target_dlat": 1.0}}, "TREFHT"
        )
    with pytest.raises(TypeError, match="periodic must be boolean"):
        telecon.downstream_target_grid(
            {
                "selection": {},
                "regrid": {
                    "target_dlat": 1.0,
                    "target_dlon": 1.0,
                    "method": "conservative",
                    "periodic": "yes",
                },
            },
            "TREFHT",
        )


def test_downstream_target_grid_legacy_setting_only_applies_to_atmosphere():
    config = {"selection": {"target_grid": "legacy-atm-grid"}}

    assert telecon.downstream_target_grid(config, "TREFHT") == "legacy-atm-grid"
    assert (
        telecon.downstream_target_grid(config, "H2OSOI")
        == telecon.DEFAULT_DOWNSTREAM_TARGET_GRIDS["land"]
    )


def test_inventory_accepts_one_explicit_teleconnection_pair(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("index-model.nc", "index-obs.nc", "field-model.nc", "field-obs.nc")]
    for path in paths:
        path.touch()

    monkeypatch.setattr(telecon, "upstream_sst_paths", lambda *args, **kwargs: tuple(paths[:2]))
    monkeypatch.setattr(telecon, "resolve_downstream_paths", lambda *args, **kwargs: tuple(paths[2:]))
    config = {
        "paths": {"diag_root": str(tmp_path)},
        "selection": {
            "upstream_index": "Nino3.4",
            "downstream_variable": "TREFHT",
            "systems": ["E3SM-FOSIRL"],
            "init_months": [5],
        },
        "regrid": {
            "target_dlat": 1.0,
            "target_dlon": 1.0,
            "method": "conservative",
            "periodic": True,
        },
        "cache": {"allow_ambiguous_matches": False},
    }

    inventory = telecon.build_teleconnection_inventory(config)
    assert inventory[["index", "variable", "status"]].to_dict("records") == [
        {"index": "Nino3.4", "variable": "TREFHT", "status": "ready"}
    ]


def test_ensure_upstream_products_prepares_only_missing_dependencies(tmp_path, monkeypatch):
    index_forecast = tmp_path / "index-model.nc"
    index_observed = tmp_path / "index-obs.nc"
    index_forecast.touch()
    index_observed.touch()
    missing = pd.DataFrame([{
        "system": "E3SM-FOSIRL", "init_month": 5, "index": "Nino3.4",
        "variable": "TREFHT", "index_forecast": str(index_forecast),
        "index_observed": str(index_observed), "field_forecast": None,
        "field_observed": None, "status": "missing", "detail": "missing field",
    }])
    ready = missing.assign(
        field_forecast=str(tmp_path / "field-model.nc"),
        field_observed=str(tmp_path / "field-obs.nc"), status="ready", detail="",
    )
    inventories = iter([missing, ready])
    monkeypatch.setattr(telecon, "build_teleconnection_inventory", lambda config: next(inventories))

    from workflows.diagnostics import teleconnection_inputs as preparation

    calls = []
    monkeypatch.setattr(
        preparation, "ensure_sst_indices",
        lambda *args, **kwargs: calls.append(("sst", args, kwargs)),
    )
    monkeypatch.setattr(
        preparation, "prepare_atmospheric_observation",
        lambda *args, **kwargs: calls.append(("obs", args, kwargs)),
    )
    monkeypatch.setattr(
        preparation, "prepare_atmospheric_model",
        lambda *args, **kwargs: calls.append(("model", args, kwargs)),
    )
    config = {
        "inputs": {"mode": "auto"},
        "selection": {"upstream_index": "Nino3.4"},
    }

    result = telecon.ensure_upstream_products(config)

    assert result.status.tolist() == ["ready"]
    assert [call[0] for call in calls] == ["obs", "model"]


def test_ensure_upstream_products_require_mode_is_read_only(monkeypatch):
    inventory = pd.DataFrame([{"status": "missing"}])
    monkeypatch.setattr(
        telecon, "build_teleconnection_inventory", lambda config: inventory
    )

    assert telecon.ensure_upstream_products(
        {"inputs": {"mode": "require"}}
    ) is inventory


def test_open_dataset_readonly_falls_back_on_hdf_error(monkeypatch):
    sentinel = object()
    calls = []

    def fake_open(path, **kwargs):
        calls.append((path, kwargs))
        if not kwargs:
            raise RuntimeError("NetCDF: HDF error")
        return sentinel

    monkeypatch.setattr(telecon.xr, "open_dataset", fake_open)
    assert telecon.open_dataset_readonly("cache.nc") is sentinel
    assert calls == [("cache.nc", {}), ("cache.nc", {"engine": "h5netcdf"})]


def test_select_cache_uses_resilient_reader(tmp_path, monkeypatch):
    path = tmp_path / "prepared.nc"
    path.touch()
    opened = []

    def fake_open(candidate):
        opened.append(Path(candidate))
        return xr.Dataset({"anomaly": ("sample", [1.0])}, attrs={"target_grid": "grid"})

    monkeypatch.setattr(telecon, "open_dataset_readonly", fake_open)
    selected = telecon.select_cache(
        [path], required_vars=("anomaly",), expected_attrs={"target_grid": "grid"}
    )

    assert selected == path
    assert opened == [path]


def test_parse_init_years():
    raw_strings = ["1980050100", "1981050100", "2011110100", "1995"]
    parsed = telecon.parse_init_years(raw_strings)
    np.testing.assert_array_equal(parsed, [1980, 1981, 2011, 1995])

    raw_ints = [1980, 1985, 2010]
    parsed_ints = telecon.parse_init_years(raw_ints)
    np.testing.assert_array_equal(parsed_ints, [1980, 1985, 2010])

    raw_timestamps = pd.to_datetime(["1980-05-01", "2015-11-01"])
    parsed_ts = telecon.parse_init_years(raw_timestamps)
    np.testing.assert_array_equal(parsed_ts, [1980, 2015])


def test_requested_leads_accepts_readable_all_and_explicit_values():
    assert telecon.requested_leads({"leads": "all"}) is None
    assert telecon.requested_leads({"leads": None}) is None
    assert telecon.requested_leads({"leads": [3, "6"]}) == {3, 6}
    with pytest.raises(ValueError, match="must be 'all'"):
        telecon.requested_leads({"leads": "3,6"})


def test_time_year_month():
    dates = pd.to_datetime(["1980-07-15", "1981-08-15", "1982-01-15"])
    years, months = telecon.time_year_month(dates)
    np.testing.assert_array_equal(years, [1980, 1981, 1982])
    np.testing.assert_array_equal(months, [7, 8, 1])


def test_lead_signature_and_matching():
    # Construct synthetic valid_time for index (39 starts) and field (32 starts)
    idx_starts = np.array([f"{y:04d}050100" for y in range(1980, 2019)])
    fld_starts = np.array([f"{y:04d}050100" for y in range(1980, 2012)])

    leads = [3, 6, 9, 12]
    # L=3 target is July (offset 0), L=6 is Oct (offset 0), L=9 is Jan next year (offset 1), L=12 is Apr next year (offset 1)
    def make_times(starts):
        arrays = []
        for L, (off, m) in zip(leads, [(0, 7), (0, 10), (1, 1), (1, 4)]):
            dates = [pd.Timestamp(f"{int(s[:4]) + off:04d}-{m:02d}-15") for s in starts]
            arrays.append(dates)
        return xr.DataArray(
            np.array(arrays).T,
            dims=("Y", "L"),
            coords={"Y": starts, "L": leads},
        )

    idx_time = make_times(idx_starts)
    fld_time = make_times(fld_starts)

    pairs = telecon.match_leads(idx_time, fld_time, init_dim="Y")
    expected = [(3, 3), (6, 6), (9, 9), (12, 12)]
    assert pairs == expected


def test_corr_and_p():
    n_sample = 25
    x_vals = np.linspace(1.0, 10.0, n_sample)
    y_vals = 2.0 * x_vals + 1.0  # Perfect linear relationship

    x = xr.DataArray(x_vals, dims=("sample",))
    y = xr.DataArray(
        np.tile(y_vals[:, None, None], (1, 2, 2)),
        dims=("sample", "lat", "lon"),
        coords={"lat": [10.0, 20.0], "lon": [100.0, 110.0]},
    )

    r, p, n = telecon.corr_and_p(x, y, minimum_years=10)
    assert np.allclose(r.values, 1.0)
    assert np.all(p.values < 1e-6)
    assert np.all(n.values == n_sample)

    # Test minimum sample threshold
    r_masked, _, _ = telecon.corr_and_p(x, y, minimum_years=30)
    assert np.all(np.isnan(r_masked.values))


def test_minimum_years_supports_tws_only_override():
    config = {
        "analysis": {
            "minimum_years": 20,
            "minimum_years_by_variable": {"TWS": 7},
        }
    }

    assert telecon.minimum_years_for_variable(config, "TWS") == 7
    assert telecon.minimum_years_for_variable(config, "H2OSNO") == 20
    assert telecon.minimum_years_for_variable(config, "TREFHT") == 20


@pytest.mark.parametrize("value", [True, 2, 7.5])
def test_minimum_years_rejects_invalid_override(value):
    config = {
        "analysis": {
            "minimum_years": 20,
            "minimum_years_by_variable": {"TWS": value},
        }
    }

    with pytest.raises(ValueError, match="at least 3"):
        telecon.minimum_years_for_variable(config, "TWS")


def test_weighted_spatial_metrics():
    lat = np.array([-45.0, 0.0, 45.0])
    lon = np.array([0.0, 180.0])

    # Model and obs identical
    model_map = xr.DataArray(np.array([[0.5, 0.5], [1.0, 1.0], [-0.5, -0.5]]), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    obs_map = model_map.copy()
    model_p = xr.full_like(model_map, 0.01)
    obs_p = xr.full_like(obs_map, 0.01)

    metrics = telecon.weighted_spatial_metrics(model_map, obs_map, model_p, obs_p, latitude_bounds=(-80.0, 80.0))
    assert np.isclose(float(metrics["pattern_correlation"]), 1.0)
    assert np.isclose(float(metrics["centered_rmse"]), 0.0)
    assert np.isclose(float(metrics["amplitude_ratio"]), 1.0)
    assert np.isclose(float(metrics["sign_agreement_fraction"]), 1.0)
    assert np.isclose(float(metrics["significant_overlap_area_fraction"]), 1.0)


def test_system_fingerprint_ignores_other_systems_and_tracks_own_inputs(tmp_path):
    source = tmp_path / "field_fc.nc"
    source.write_text("v1")
    inventory = pd.DataFrame([
        {"system": "E3SM-FOSIRL", "status": "ready", "field_forecast": str(source)},
    ])
    config = {
        "selection": {"upstream_index": "Nino3.4", "systems": ["E3SM-FOSIRL"], "init_months": [5]},
        "analysis": {"detrend": True},
    }
    first = telecon.system_fingerprint(config, inventory, "E3SM-FOSIRL")
    assert first == telecon.system_fingerprint(config, inventory, "E3SM-FOSIRL")
    assert len(first) == 16

    config["selection"]["systems"] = ["E3SM-FOSIRL", "E3SM-Reanalysis"]
    assert telecon.system_fingerprint(config, inventory, "E3SM-FOSIRL") == first

    source.write_text("changed input")
    assert telecon.system_fingerprint(config, inventory, "E3SM-FOSIRL") != first


def test_bruteforce_names_resolve_to_reanalysis():
    assert telecon.canonical_system("BruteForce") == "E3SM-Reanalysis"
    assert telecon.canonical_system("E3SM-BruteForce") == "E3SM-Reanalysis"
    assert telecon.canonical_systems(
        ["E3SM-Reanalysis", "E3SM-BruteForce", "E3SM-FOSIRL"]
    ) == ["E3SM-Reanalysis", "E3SM-FOSIRL"]
    assert "E3SM-BruteForce" not in telecon.E3SM_CASES


def test_prepared_candidates_match_start_month_token_not_year_digits(tmp_path):
    root = tmp_path / "JRA55_FOSIRL" / "leadtime_acc" / "prepared_skill" / "atm" / "TREFHT"
    root.mkdir(parents=True)
    may = root / "JRA55_FOSIRL_init05_TREFHT_seasonal_anomaly_y1980-2011_ny32.nc"
    nov = root / "JRA55_FOSIRL_init11_TREFHT_seasonal_anomaly_y1980-2011_ny32.nc"
    for path in (may, nov):
        path.write_text("x")

    model, _ = telecon.atmospheric_candidates("E3SM-FOSIRL", 11, "TREFHT", diag_root=tmp_path)
    assert model == [nov]
    model, _ = telecon.atmospheric_candidates("E3SM-FOSIRL", 5, "TREFHT", diag_root=tmp_path)
    assert model == [may]


def test_select_cache_rejects_files_missing_an_expected_attribute(tmp_path):
    path = tmp_path / "JRA55_FOSIRL_init05_TREFHT_seasonal_anomaly.nc"
    xr.Dataset(
        {"anomaly": ("x", [1.0]), "time": ("x", [0.0])}, attrs={"variable": "TREFHT"}
    ).to_netcdf(path)
    with pytest.raises(FileNotFoundError, match="metadata attribute mismatch"):
        telecon.select_cache(
            [path], required_vars=("anomaly",),
            expected_attrs={"variable": "TREFHT", "initialization_month": 5},
        )


def test_teleconnection_cache_path_matches_provenance(tmp_path):
    sources = []
    for name in ("index_fc.nc", "index_obs.nc", "field_fc.nc", "field_obs.nc"):
        path = tmp_path / name
        path.write_text(name)
        sources.append(path)
    inventory = pd.DataFrame([{
        "status": "ready",
        "index_forecast": str(sources[0]),
        "index_observed": str(sources[1]),
        "field_forecast": str(sources[2]),
        "field_observed": str(sources[3]),
    }])
    config = {
        "selection": {
            "upstream_index": "Nino3.4",
            "downstream_variable": "TREFHT",
            "verification_years": [1981, 2011],
        },
        "analysis": {"detrend": True},
        "paths": {"output_dir": str(tmp_path / "cache")},
    }

    assert telecon.teleconnection_cache_path(config, inventory) == (
        tmp_path / "cache" / "teleconnection_Nino34_TREFHT_verify1981_2011_1x1deg.nc"
    )
    config["regrid"] = {"target_dlat": 5.0, "target_dlon": 5.0, "method": "conservative", "periodic": True}
    assert telecon.teleconnection_cache_path(config, inventory).name == (
        "teleconnection_Nino34_TREFHT_verify1981_2011_5x5deg.nc"
    )


def test_standardize_spatial_grid_and_assemble():
    target_lat = np.linspace(-90.0, 90.0, 181)
    target_lon = np.linspace(0.0, 359.0, 360)

    # Atmosphere part on node grid with leads 3, 6
    da_atm = xr.DataArray(
        np.ones((1, 1, 1, 2, 181, 360)),
        dims=("system", "init_month", "variable", "L", "lat", "lon"),
        coords={
            "system": ["E3SM-FOSIRL"], "init_month": [5], "variable": ["TREFHT"],
            "L": [3, 6], "lat": target_lat, "lon": target_lon
        }
    )
    ds_atm = xr.Dataset({"model_correlation": da_atm, "pattern_correlation": xr.DataArray([1.0, 1.0], dims="L", coords={"L": [3, 6]}).expand_dims(system=["E3SM-FOSIRL"], init_month=[5], variable=["TREFHT"])})

    # Land part on cell-centered grid with lead 6 only
    land_lat = np.arange(-89.5, 90.0, 1.0)
    land_lon = np.arange(0.5, 360.0, 1.0)
    da_lnd = xr.DataArray(
        np.full((1, 1, 1, 1, 180, 360), 2.0),
        dims=("system", "init_month", "variable", "L", "lat", "lon"),
        coords={
            "system": ["E3SM-FOSIRL"], "init_month": [5], "variable": ["H2OSNO"],
            "L": [6], "lat": land_lat, "lon": land_lon
        }
    )
    ds_lnd = xr.Dataset({"model_correlation": da_lnd, "pattern_correlation": xr.DataArray([0.8], dims="L", coords={"L": [6]}).expand_dims(system=["E3SM-FOSIRL"], init_month=[5], variable=["H2OSNO"])})

    std_lnd = telecon.standardize_spatial_grid(ds_lnd, target_lat, target_lon)
    assert std_lnd["model_correlation"].shape == (1, 1, 1, 1, 181, 360)
    assert np.allclose(std_lnd["model_correlation"].values, 2.0)

    assembled = telecon.assemble_teleconnection_dataset([ds_atm, ds_lnd])
    assert set(assembled.variable.values) == {"TREFHT", "H2OSNO"}
    assert list(assembled.L.values) == [3, 6]
    assert assembled["model_correlation"].shape == (1, 1, 2, 2, 181, 360)
    # At L=3, H2OSNO should be NaN because it was only computed for L=6
    assert np.isnan(assembled["model_correlation"].sel(variable="H2OSNO", L=3).values).all()
    # At L=6, H2OSNO should be 2.0
    assert np.allclose(assembled["model_correlation"].sel(variable="H2OSNO", L=6).values, 2.0)


def _write_system_slices(tmp_path, *, analysis=None):
    """Write per-system teleconnection caches stamped with their own fingerprints."""
    diag_root = tmp_path / "s2d_diag"
    filename = "teleconnection_Nino34_TREFHT_verify1981_2011_1x1deg.nc"
    systems = ["E3SM-FOSIRL", "E3SM-Reanalysis"]
    dirs = ["JRA55_FOSIRL", "Reanalysis"]
    config = {
        "paths": {"diag_root": str(diag_root)},
        "selection": {
            "upstream_index": "Nino3.4",
            "downstream_variable": "TREFHT",
            "systems": systems,
            "init_months": [5],
            "verification_years": [1981, 2011],
            "leads": [3],
        },
        "cache": {"mode": "auto"},
        "analysis": dict(analysis or {"alpha": 0.1}),
    }
    inv = pd.DataFrame([
        {"system": "E3SM-FOSIRL", "init_month": 5, "variable": "TREFHT", "status": "ready"},
        {"system": "E3SM-Reanalysis", "init_month": 5, "variable": "TREFHT", "status": "ready"},
    ])
    for sys_name, dir_name in zip(systems, dirs):
        fingerprint = telecon.system_fingerprint(config, inv, sys_name)
        sys_dir = diag_root / dir_name / "leadtime_telec"
        sys_dir.mkdir(parents=True, exist_ok=True)
        ds = xr.Dataset(
            {
                "model_correlation": xr.DataArray(
                    np.ones((1, 1, 1, 1, 10, 20)),
                    dims=("init_month", "system", "variable", "L", "lat", "lon"),
                    coords={
                        "init_month": [5],
                        "system": [sys_name],
                        "variable": ["TREFHT"],
                        "L": [3],
                        "lat": np.linspace(-90, 90, 10),
                        "lon": np.linspace(0, 360, 20),
                    },
                )
            },
            attrs={
                "schema": telecon.TELECONNECTION_SCHEMA,
                "upstream_index": "Nino3.4",
                "fingerprint": fingerprint,
            },
        )
        ds.to_netcdf(sys_dir / f"{dir_name}_{filename}")
    return config, inv, diag_root, filename


def test_ensure_teleconnection_dataset_assembles_single_system_slices(tmp_path):
    config, inv, diag_root, filename = _write_system_slices(tmp_path)

    metrics_ds, out_file, status = telecon.ensure_teleconnection_dataset(config, inventory=inv)

    assert status == "loaded"
    assert out_file == diag_root / "JRA55_FOSIRL" / "leadtime_telec" / f"JRA55_FOSIRL_{filename}"
    assert set(metrics_ds.system.values) == {"E3SM-FOSIRL", "E3SM-Reanalysis"}
    assert metrics_ds["model_correlation"].shape == (1, 2, 1, 1, 10, 20)


class _Recompute(Exception):
    pass


def _fake_system_result(system, init_month, variable, config, **kwargs):
    return xr.Dataset(
        {
            "model_correlation": xr.DataArray(
                np.full((1, 1, 1, 1, 10, 20), 2.0),
                dims=("init_month", "system", "variable", "L", "lat", "lon"),
                coords={
                    "init_month": [init_month], "system": [system], "variable": [variable],
                    "L": [3], "lat": np.linspace(-90, 90, 10), "lon": np.linspace(0, 360, 20),
                },
            )
        }
    )


def test_adding_a_system_computes_only_that_system(tmp_path, monkeypatch):
    config, inv, diag_root, filename = _write_system_slices(tmp_path)
    config["selection"]["systems"].append("E3SM-4DEnVarOcn")
    inv = pd.concat([inv, pd.DataFrame([
        {"system": "E3SM-4DEnVarOcn", "init_month": 5, "variable": "TREFHT", "status": "ready"},
    ])], ignore_index=True)
    computed = []

    def fake_compute(system, *args, **kwargs):
        computed.append(system)
        return _fake_system_result(system, *args, **kwargs)

    monkeypatch.setattr(telecon, "compute_system_teleconnection", fake_compute)
    assert telecon.stale_teleconnection_systems(config, inv) == ["E3SM-4DEnVarOcn"]
    metrics_ds, _, status = telecon.ensure_teleconnection_dataset(config, inventory=inv)

    assert computed == ["E3SM-4DEnVarOcn"]
    assert status == "updated"
    assert set(metrics_ds.system.values) == {"E3SM-FOSIRL", "E3SM-Reanalysis", "E3SM-4DEnVarOcn"}
    saved = diag_root / "4DEnVarOcn" / "leadtime_telec" / f"4DEnVarOcn_{filename}"
    assert saved.is_file()
    assert telecon.stale_teleconnection_systems(config, inv) == []
    assert not (diag_root / "observations" / "leadtime_telec").exists()


def test_changed_input_recomputes_only_its_system(tmp_path, monkeypatch):
    config, inv, _, _ = _write_system_slices(tmp_path)
    source = tmp_path / "reanalysis_field.nc"
    source.write_text("new input")
    inv.loc[inv["system"] == "E3SM-Reanalysis", "field_forecast"] = str(source)

    computed = []

    def fake_compute(system, *args, **kwargs):
        computed.append(system)
        return _fake_system_result(system, *args, **kwargs)

    monkeypatch.setattr(telecon, "compute_system_teleconnection", fake_compute)
    _, _, status = telecon.ensure_teleconnection_dataset(config, inventory=inv)
    assert computed == ["E3SM-Reanalysis"]
    assert status == "updated"


def test_ensure_teleconnection_dataset_recomputes_after_settings_change(tmp_path, monkeypatch):
    config, inv, _, _ = _write_system_slices(tmp_path, analysis={"alpha": 0.1})
    config["analysis"]["detrend"] = True

    def fake_compute(*args, **kwargs):
        raise _Recompute

    monkeypatch.setattr(telecon, "compute_system_teleconnection", fake_compute)
    with pytest.raises(_Recompute):
        telecon.ensure_teleconnection_dataset(config, inventory=inv)


def test_ensure_teleconnection_dataset_require_mode_rejects_stale_cache(tmp_path):
    config, inv, _, _ = _write_system_slices(tmp_path)
    config["selection"]["leads"] = [3, 6]
    config["cache"]["mode"] = "require"

    with pytest.raises(FileNotFoundError, match="different settings"):
        telecon.ensure_teleconnection_dataset(config, inventory=inv)


def test_saved_result_without_fingerprint_is_not_reused(tmp_path):
    config, inv, diag_root, filename = _write_system_slices(tmp_path)
    path = diag_root / "Reanalysis" / "leadtime_telec" / f"Reanalysis_{filename}"
    with xr.open_dataset(path) as ds:
        stripped = ds.load()
    del stripped.attrs["fingerprint"]
    stripped.to_netcdf(path)

    assert telecon.stale_teleconnection_systems(config, inv) == ["E3SM-Reanalysis"]


def test_system_init_years_follow_case_coverage_and_overrides():
    from workflows.diagnostics import sst_teleconnections as telecon

    config = {
        "inputs": {"initialization_years": (1980, 1995)},
        "selection": {"systems": ["E3SM-FOSIRL", "E3SM-4DEnVarLnd"], "init_months": [5, 11]},
    }
    assert telecon.system_init_years(config, "E3SM-FOSIRL", 5) == list(range(1980, 1996))
    assert telecon.system_init_years(config, "E3SM-4DEnVarLnd", 5) == list(range(1980, 1990))
    assert telecon.system_init_years(config, "E3SM-4DEnVarLnd", 11) is None
    assert telecon.shared_init_years(config, 5) == list(range(1980, 1990))
    assert telecon.shared_init_years(config, 11) == list(range(1980, 1996))

    config["selection"]["init_years_by_system"] = {"E3SM-4DEnVarLnd": {5: range(1982, 1985)}}
    assert telecon.system_init_years(config, "E3SM-4DEnVarLnd", 5) == [1982, 1983, 1984]

    inventory = telecon.build_teleconnection_inventory({
        **config, "paths": {"diag_root": "/nonexistent"}, "cache": {},
        "selection": {**config["selection"], "upstream_index": "Nino3.4",
                      "downstream_variable": "TS", "climatology_years": (1980, 1995)},
    })
    skipped = inventory.query("status == 'skipped'")
    assert set(zip(skipped.system, skipped.init_month)) == {("E3SM-4DEnVarLnd", 11)}


def test_reanalysis_feb_aug_years_come_from_notebook_case_table(monkeypatch):
    from workflows.diagnostics import sst_teleconnections as telecon

    monkeypatch.setattr(telecon, "E3SM_CASES", {k: dict(v) for k, v in telecon.E3SM_CASES.items()})
    config = {"inputs": {"initialization_years": (1980, 2018)}, "selection": {}}
    assert telecon.system_init_years(config, "E3SM-Reanalysis", 2) is None
    assert telecon.system_init_years(config, "E3SM-Reanalysis", 5) == list(range(1980, 2019))

    feb_aug = [1980, 1982, 1987, 1988, 2015]
    config["e3sm_cases"] = {
        "E3SM-Reanalysis": {"init_years_by_month": {2: feb_aug, 5: None, 8: feb_aug, 11: None}}
    }
    assert telecon.system_init_years(config, "E3SM-Reanalysis", 8) == feb_aug
    # Keys the notebook omits keep the module defaults.
    assert telecon.E3SM_CASES["E3SM-Reanalysis"]["cache_tag"] == "Reanalysis"


def test_fingerprint_tracks_case_table_start_years_only_when_sparse(monkeypatch):
    from workflows.diagnostics import sst_teleconnections as telecon

    monkeypatch.setattr(telecon, "E3SM_CASES", {k: dict(v) for k, v in telecon.E3SM_CASES.items()})

    def fingerprint(init_months, feb_years=None):
        cases = {"E3SM-Reanalysis": {"init_years_by_month": {2: feb_years, 5: None}}} if feb_years else {}
        return telecon.system_fingerprint({
            "inputs": {"initialization_years": (1980, 2018)}, "analysis": {}, "e3sm_cases": cases,
            "selection": {"systems": ["E3SM-Reanalysis"], "init_months": init_months},
        }, None, "E3SM-Reanalysis")

    # May coverage is the same with or without the Feb entry in the case table.
    assert fingerprint([5]) == fingerprint([5], feb_years=[1980, 1985])
    assert fingerprint([2, 5], feb_years=[1980, 1985]) != fingerprint([2, 5], feb_years=[1980, 1987])


# ------------------------------------------------------------------------
# Tests for on-demand teleconnection input preparation orchestration
# ------------------------------------------------------------------------
def _config():
    return {
        "paths": {"diag_root": "/diagnostics"},
        "inputs": {
            "initialization_years": (1980, 2011),
            "raw_model_root": "/raw/e3sm",
            "ensemble_member_count": 10,
            "monthly_nlead": 24,
            "workers": 2,
            "sst_land_mask": True,
        },
        "selection": {
            "upstream_index": "Nino3.4",
            "init_months": [5, 11],
            "climatology_years": (1981, 2010),
        },
        "regrid": {
            "target_dlat": 5.0,
            "target_dlon": 5.0,
            "method": "conservative",
            "periodic": True,
        },
    }


def test_target_grid_identity_matches_prepared_atmospheric_contract():
    assert inputs._target_grid_identity(_config()) == "latlon_5.0x5.0_periodic-True"


def test_tws_reference_contract_matches_land_workflow():
    reference = inputs.LAND_REFERENCES["TWS"]

    assert reference["product"] == "C3S_TWSA"
    assert reference["variable"] == "twsa"
    assert reference["is_anomaly"] is True
    assert reference["restrict_model_to_reference_months"] is True


def test_atmospheric_expected_uses_selected_run_and_regrid_contract():
    path, expected = inputs._atmospheric_expected(
        _config(), "E3SM-FOSIRL", 5, "TREFHT"
    )

    assert path.name.startswith("JRA55_FOSIRL_init05_TREFHT_seasonal_anomaly_")
    assert expected["requested_year_count"] == 32
    assert expected["target_grid"] == "latlon_5.0x5.0_periodic-True"
    assert expected["regridding_method"] == "conservative"


def test_sst_index_preparation_invokes_only_requested_sources(monkeypatch):
    calls = []
    monkeypatch.setattr(
        inputs.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs))
    )

    inputs.ensure_sst_indices(
        _config(), ["E3SM-FOSIRL"], include_observation=False
    )

    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command[command.index("--sources") + 1] == "e3sm"
    assert command[command.index("--regions") + 1] == "Nino3.4"
    assert command[command.index("--e3sm-cache-tag") + 1] == "JRA55_FOSIRL"
    assert kwargs["check"] is True


def test_eli_preparation_passes_selected_grid(monkeypatch):
    calls = []
    monkeypatch.setattr(
        inputs.subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    config = _config()
    config["selection"]["upstream_index"] = "ELI"
    config["inputs"]["eli_grid"] = "native"
    config["inputs"]["eli_mesh_file"] = "/mesh.nc"
    config["inputs"]["eli_raw_model_root"] = "/raw/native"

    inputs.ensure_sst_indices(config, ["E3SM-FOSIRL"], include_observation=False)

    command = calls[0]
    assert command[command.index("--eli-grid") + 1] == "native"
    assert command[command.index("--mesh-file") + 1] == "/mesh.nc"
    assert command[command.index("--e3sm-raw-dir") + 1] == "/raw/native"


# ------------------------------------------------------------------------
# telecon summary figure
# ------------------------------------------------------------------------
NAMES = {"E3SM-FOSIRL": "E3SMv3-FOSIRL", "E3SM-Reanalysis": "E3SMv3-Reanalysis"}


def _metrics(low_corr=-0.13):
    rng = np.random.default_rng(0)
    shape = (1, 2, 2, 7)
    data = {
        "pattern_correlation": rng.uniform(low_corr, 0.3, shape),
        "centered_rmse": rng.uniform(0.2, 0.3, shape),
        "amplitude_ratio": rng.uniform(1.0, 1.7, shape),
        "sign_agreement_fraction": rng.uniform(0.45, 0.6, shape),
    }
    dims = ("variable", "system", "init_month", "L")
    return xr.Dataset({k: (dims, v) for k, v in data.items()},
                      coords={"variable": ["TS"], "system": list(NAMES), "init_month": [5, 11],
                              "L": [3, 6, 9, 12, 15, 18, 21]})


def _kwargs():
    return dict(variable="TS", index_display="NAM", systems=list(NAMES), display_names=NAMES,
                init_months=[5, 11], initialization_years=(1980, 2018))


def test_summary_uses_skill_figure_layout():
    fig = figures.plot_fidelity_summary(_metrics(), **_kwargs())
    axes = np.asarray(fig.axes).reshape(2, 4)
    assert axes[0, 0].get_title(loc="left") == "(a) MAY init"
    assert axes[1, 0].get_title(loc="left") == "(e) NOV init"
    assert [t.get_text() for t in axes[0, 0].get_xticklabels()][:3] == ["1:JJA", "2:SON", "3:DJF"]
    assert [t.get_text() for t in axes[1, 0].get_xticklabels()][0] == "1:DJF"
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == list(NAMES.values())
    colors = [line.get_color() for line in axes[0, 0].lines if line.get_label() in NAMES.values()]
    assert colors == ["black", "tab:blue"]
    assert "Forecasts started 1980–2018" in fig._suptitle.get_text()


def test_taylor_extent_fits_the_data():
    theta, r_max, ticks = figures._taylor_extent(np.array([0.2, 0.5]), np.array([1.2]))
    assert theta == 90.0 and r_max == 1.5 and ticks.min() == 0.0
    theta, r_max, ticks = figures._taylor_extent(np.array([-0.13, 0.3]), np.array([1.74]))
    assert 95 < theta < 105                     # just past -0.13, not a half circle
    assert r_max == 2.0 and ticks.min() == -0.2
    fig = figures.plot_taylor_diagram(_metrics(), **_kwargs())
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["(a) MAY init", "(b) NOV init"]
    numbers = {t.get_text() for t in fig.axes[0].texts}
    assert {str(k) for k in range(1, 8)} <= numbers   # every point carries its lead season


def test_telecon_notebooks_use_the_shared_figures():
    root = Path(__file__).resolve().parents[1] / "jupyter"
    for name in ("3b_sst_telecon", "4c_eli_telecon", "5b_atm_mov_telecon", "5b_ocn_mov_telecon"):
        source = "\n".join("".join(c["source"]) for c in json.loads((root / f"{name}.ipynb").read_text())["cells"])
        assert "telecon_figures.plot_fidelity_summary(" in source, name
        assert "telecon_figures.plot_taylor_diagram(" in source, name
        assert "METHOD_STYLES" not in source, name


def test_lead_labels_do_not_overlap_when_points_cluster():
    import numpy as np

    from workflows.diagnostics.telecon_summary_figure import _repel_label_offsets

    # Six markers within 3 points of each other, two of them identical.
    points = np.array([[100, 100], [100, 100], [102, 101], [101, 103], [103, 102], [99, 102]], float)
    labels = points + _repel_label_offsets(points)
    gaps = [np.hypot(*(labels[i] - labels[j])) for i in range(6) for j in range(i + 1, 6)]
    assert min(gaps) > 7.0                                  # no two numbers on top of each other
    assert np.hypot(*(labels - points).T).max() < 40.0      # each stays near its marker
    assert np.array_equal(_repel_label_offsets(points), _repel_label_offsets(points))  # deterministic


def test_land_teleconnection_references_follow_esp_lab_data_root(tmp_path):
    import os
    import subprocess
    import sys

    code = (
        "from workflows.diagnostics.teleconnection_inputs import LAND_REFERENCES as R;"
        "print('\\n'.join(cfg['path'] for cfg in R.values()))"
    )
    env = {**os.environ, "ESP_LAB_DATA_ROOT": str(tmp_path)}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
        cwd=Path(__file__).parents[1],
    ).stdout.split()
    assert out and all(path.startswith(f"{tmp_path}/") for path in out)
