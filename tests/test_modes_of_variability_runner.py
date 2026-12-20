import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import xarray as xr

from scripts.run_process_modes_of_variability import (
    add_skill_lead_subset,
    cached_product_matches,
    configuration_signature,
    expected_products,
    reference_digest,
    validate_args,
    write_manifest,
    write_product,
)
from workflows.modes_of_variability import analysis as modes_analysis, monthly_skill as ms


def _args(**overrides):
    values = {
        "start_year": 1980,
        "end_year": 2018,
        "obs_start_year": 1979,
        "obs_end_year": 2019,
        "eof_reference_start_year": 1980,
        "eof_reference_end_year": 2018,
        "eof_reference_source": "obs",
        "clim_start": 1981,
        "clim_end": 2010,
        "init_months": [5, 11],
        "monthly_nlead": 24,
        "target_dlat": 2.5,
        "target_dlon": 2.5,
        "regrid_method": "conservative",
        "no_periodic": False,
        "dask_workers": 8,
        "e3sm_nens": 10,
        "smyle_nens": 20,
        "e3sm_data_dir": "/data/e3sm",
        "e3sm_case_prefix": "case",
        "e3sm_engine": "netcdf4",
        "e3sm_grid": "180x360_aave",
        "smyle_benchmark_dir": "/data/smyle",
        "nmme_root": "/data/nmme",
        "nmme_models": ["model-a"],
        "nmme_field": "auto",
        "nmme_chunks": "",
        "nmme_sst_land_mask": True,
        "model_sst_land_mask": True,
        "nmme_fixed_dir": "/data/fixed",
        "obs_dir": "/data/obs",
        "eof_scaling": True,
        "remove_domain_mean": True,
        "eof_bootstrap_iterations": 0,
        "eof_bootstrap_seed": 42,
        "eof_bootstrap_confidence": 0.90,
        "eof_strategy": "fixed_obs_projection",
        "regression_confidence": 0.95,
        "legacy_nao_layout": False,
        "modes": ["NAO"],
        "sources": ["obs"],
    }
    values.update(overrides)
    return Namespace(**values)


def _settings():
    return {
        "mode": "NAO",
        "eof_number": 1,
        "domain_mode": "NAO",
        "field": "PSL",
        "frequency": "seasonal",
        "obs_product": "ERA5",
        "obs_var": "psl",
    }


def test_configuration_signature_invalidates_changed_inputs():
    baseline = configuration_signature(
        "e3sm", _settings(), _args(), include_mode=True
    )
    changed = configuration_signature(
        "e3sm", _settings(), _args(monthly_nlead=18), include_mode=True
    )
    assert baseline != changed


def test_nmme_sst_mask_version_invalidates_only_temperature_fields():
    pressure = json.loads(
        configuration_signature("nmme", _settings(), _args(), include_mode=False)
    )
    temperature_settings = {
        **_settings(),
        "mode": "PDO",
        "domain_mode": "PDO",
        "field": "SST",
        "frequency": "monthly",
        "obs_product": "HadISST1.1",
        "obs_var": "sst",
    }
    temperature = json.loads(
        configuration_signature(
            "nmme", temperature_settings, _args(), include_mode=False
        )
    )

    assert "nmme_sst_mask_version" not in pressure
    assert temperature["nmme_sst_mask_version"] == (
        modes_analysis.nmme_access.NMME_SST_MASK_VERSION
    )
    assert temperature["nmme_sst_land_mask"] is True
    assert temperature["nmme_fixed_dir"] == "/data/fixed"


def test_nmme_signature_records_resolved_archive_field():
    pressure = json.loads(
        configuration_signature("nmme", _settings(), _args(), include_mode=False)
    )
    temperature_settings = {
        **_settings(),
        "mode": "PDO",
        "domain_mode": "PDO",
        "field": "SST",
        "frequency": "monthly",
        "obs_product": "HadISST1.1",
        "obs_var": "sst",
    }
    temperature = json.loads(
        configuration_signature(
            "nmme", temperature_settings, _args(), include_mode=False
        )
    )

    assert pressure["nmme_field"] == "auto"
    assert pressure["nmme_archive_field"] == "prmsl"
    assert temperature["nmme_archive_field"] == "sst"


def test_temperature_index_signature_tracks_projection_mask_algorithm():
    temperature_settings = {
        **_settings(),
        "mode": "AMO",
        "domain_mode": "AMO",
        "field": "SST",
        "frequency": "monthly",
        "obs_product": "HadISST1.1",
        "obs_var": "sst",
    }
    signature = json.loads(
        configuration_signature(
            "smyle", temperature_settings, _args(), include_mode=True
        )
    )

    assert signature["fixed_basis_projection_mask_version"] == (
        modes_analysis.FIXED_BASIS_PROJECTION_MASK_VERSION
    )


def test_nmme_chunk_choice_does_not_invalidate_products():
    native = configuration_signature(
        "nmme", _settings(), _args(nmme_chunks=""), include_mode=False
    )
    custom = configuration_signature(
        "nmme",
        _settings(),
        _args(nmme_chunks="S:1,L:1,Y:45,X:90"),
        include_mode=False,
    )

    assert native == custom


def test_cached_product_accepts_legacy_nmme_chunk_signature(tmp_path):
    expected = configuration_signature(
        "nmme", _settings(), _args(), include_mode=False
    )
    legacy_payload = json.loads(expected)
    legacy_payload["nmme_chunks"] = "S:12,L:12,Y:45,X:72"
    path = tmp_path / "legacy-nmme-field.nc"
    xr.Dataset(
        {"value": ("x", [1.0])},
        attrs={"field_configuration": json.dumps(legacy_payload)},
    ).to_netcdf(path)

    assert cached_product_matches(path, "field_configuration", expected)


def test_cached_product_option_accepts_only_an_enclosing_year_range(tmp_path):
    expected = configuration_signature(
        "smyle", _settings(), _args(end_year=2011), include_mode=False
    )
    superset_payload = json.loads(expected)
    superset_payload["years"] = [1980, 2018]
    path = tmp_path / "longer-cache.nc"
    xr.Dataset(
        {"value": ("x", [1.0])},
        attrs={"field_configuration": json.dumps(superset_payload)},
    ).to_netcdf(path)

    assert not cached_product_matches(path, "field_configuration", expected)
    assert cached_product_matches(
        path,
        "field_configuration",
        expected,
        allow_year_superset=True,
    )

    missing_payload = json.loads(expected)
    missing_payload["years"] = [1981, 2018]
    xr.Dataset(
        {"value": ("x", [1.0])},
        attrs={"field_configuration": json.dumps(missing_payload)},
    ).to_netcdf(path)
    assert not cached_product_matches(
        path,
        "field_configuration",
        expected,
        allow_year_superset=True,
    )


def test_cached_smyle_product_accepts_legacy_benchmark_layout(tmp_path):
    expected = configuration_signature(
        "smyle", _settings(), _args(), include_mode=False
    )
    expected_payload = json.loads(expected)
    expected_payload["benchmark_inputs"] = [
        {
            "init_month": 5,
            "path": "/data/smyle/leadtime_acc/inputs/atm/PSL/file.nc",
            "size": 123,
            "mtime_ns": 456,
        }
    ]
    legacy_payload = json.loads(json.dumps(expected_payload))
    legacy_payload["benchmark_inputs"][0]["path"] = (
        "/data/smyle/leadtime_acc/inputs/PSL/file.nc"
    )
    path = tmp_path / "legacy-smyle-field.nc"
    xr.Dataset(
        {"value": ("x", [1.0])},
        attrs={"field_configuration": json.dumps(legacy_payload)},
    ).to_netcdf(path)

    assert cached_product_matches(
        path,
        "field_configuration",
        json.dumps(expected_payload, sort_keys=True, separators=(",", ":")),
    )


def test_nmme_products_use_canonical_uppercase_directory(tmp_path):
    settings = {
        **_settings(),
        "mode": "PDO",
        "field": "SST",
        "frequency": "monthly",
    }

    field_path, index_path = modes_analysis.product_paths(
        tmp_path,
        "PDO",
        "nmme",
        2,
        "2p5x2p5deg",
        settings,
        False,
    )

    expected_root = tmp_path / "NMME" / "modes_variability"
    assert field_path.parent == expected_root / "fields"
    assert index_path.parent == expected_root / "modes" / "pdo" / "indices"
    # File prefix matches the source folder name.
    assert field_path.name.startswith("NMME_init02_")
    assert index_path.name == "NMME_init02_pdo.nc"


def test_nmme_fixed_fields_live_under_canonical_nmme_directory():
    assert modes_analysis.NMME_FIXED_DIR == (
        modes_analysis.S2D_DIAG_ROOT / "NMME" / "fixed"
    )


def test_nmme_fields_are_materialized_one_model_at_a_time(monkeypatch):
    calls = []

    def fake_nmme_field_dataset(init_month, settings, args):
        model = args.nmme_models[0]
        calls.append(list(args.nmme_models))
        years = np.array([2000, 2001]) if model == "model-a" else np.array([2001, 2002])
        values = np.full((2, 1, 1, 2, 2), len(calls), dtype="float32")
        valid_time = xr.DataArray(
            np.array(
                [[cftime.DatetimeNoLeap(int(year), init_month, 15)] for year in years],
                dtype=object,
            ),
            dims=("Y", "L"),
            coords={"Y": years, "L": [1]},
        )
        return xr.Dataset(
            {
                "SST": xr.DataArray(
                    values,
                    dims=("Y", "L", "M", "lat", "lon"),
                    coords={
                        "Y": years,
                        "L": [1],
                        "M": [f"{model}:M001"],
                        "lat": [-1.0, 1.0],
                        "lon": [0.0, 2.0],
                    },
                    attrs={"units": "degC"},
                ),
                "time": valid_time,
            }
        )

    class IdentityRegridder:
        def __call__(self, dataset):
            return dataset

    monkeypatch.setattr(modes_analysis, "nmme_field_dataset", fake_nmme_field_dataset)
    monkeypatch.setattr(
        modes_analysis.regrid,
        "make_regridder",
        lambda *args, **kwargs: IdentityRegridder(),
    )

    settings = {
        **_settings(),
        "mode": "PDO",
        "field": "SST",
        "archive_field": "TS",
        "frequency": "monthly",
    }
    args = _args(
        start_year=2000,
        end_year=2002,
        clim_start=2000,
        clim_end=2002,
        monthly_nlead=1,
        nmme_models=["model-a", "model-b"],
    )
    destination = xr.Dataset(coords={"lat": [-1.0, 1.0], "lon": [0.0, 2.0]})

    result = modes_analysis.model_field_dataset("nmme", 5, settings, args, destination)

    assert calls == [["model-a"], ["model-b"]]
    assert list(result.M.values) == ["model-a:M001", "model-b:M001"]
    assert result["SST"].dtype == np.float32
    # Each model is constant (1 and 2), so per-model drift removal leaves zero
    # anomalies; a pooled multi-model climatology would leave -0.5 and +0.5.
    np.testing.assert_allclose(result["SST_anom"].fillna(0.0).values, 0.0)
    # Model B alone has 2002: its target date must survive the merge.
    assert list(result["valid_time"].Y.values) == [2000, 2001, 2002]
    assert result["valid_time"].sel(Y=2002).item().year == 2002
    assert list(result["SST_drift_climatology"].model.values) == ["model-a", "model-b"]
    np.testing.assert_allclose(
        result["SST_drift_climatology"].isel(lat=0, lon=0).values.ravel(), [1.0, 2.0]
    )


def test_reference_ocean_mask_accepts_cli_resolution_tokens(monkeypatch):
    requested = []

    class FakeLand:
        def mask(self, lon, lat):
            return xr.DataArray(
                np.full((lat.size, lon.size), np.nan),
                dims=("lat", "lon"),
                coords={"lat": lat, "lon": lon},
            )

    class FakeNaturalEarth:
        def __getattr__(self, name):
            requested.append(name)
            return FakeLand()

    class FakeDefinedRegions:
        natural_earth_v5_0_0 = FakeNaturalEarth()

    class FakeRegionmask:
        defined_regions = FakeDefinedRegions()

    monkeypatch.setitem(__import__("sys").modules, "regionmask", FakeRegionmask())
    data = xr.DataArray(
        np.ones((2, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": [-1.0, 1.0], "lon": [0.0, 2.0]},
    )

    for resolution in ("110m", "50m", "10m"):
        mask = modes_analysis.generate_reference_ocean_mask(
            data,
            natural_earth_resolution=resolution,
        )
        assert bool(mask.all())

    assert requested == ["land_110", "land_50", "land_10"]


def test_add_skill_lead_subset_keeps_full_monthly_leads():
    dataset = xr.Dataset(
        {
            "mode_index": (
                ("Y", "L", "M"),
                np.arange(2 * 12 * 3, dtype=float).reshape(2, 12, 3),
            ),
            "valid_time": (
                ("Y", "L"),
                np.array(
                    [
                        np.arange("2000-11", "2001-11", dtype="datetime64[M]"),
                        np.arange("2001-11", "2002-11", dtype="datetime64[M]"),
                    ]
                ),
            ),
            "target_month": ("L", [11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
        },
        coords={"Y": [2000, 2001], "L": np.arange(1, 13), "M": [1, 2, 3]},
    )

    result = add_skill_lead_subset(dataset, "NPGO")

    assert result.sizes["L"] == 12
    assert result.sizes["skill_L"] == 4
    np.testing.assert_array_equal(result["mode_index_skill"].skill_L, [3, 6, 9, 12])
    np.testing.assert_array_equal(result["target_month_skill"], [1, 4, 7, 10])
    xr.testing.assert_equal(
        result["mode_index_skill"].rename(skill_L="L"),
        dataset["mode_index"].sel(L=[3, 6, 9, 12]),
    )


def test_cached_product_requires_matching_signature(tmp_path):
    signature = configuration_signature(
        "obs", _settings(), _args(), include_mode=False
    )
    path = tmp_path / "field.nc"
    xr.Dataset({"value": ("x", [1.0])}, attrs={"field_configuration": signature}).to_netcdf(
        path
    )

    assert cached_product_matches(path, "field_configuration", signature)
    assert not cached_product_matches(
        path, "field_configuration", signature + "-changed"
    )


def test_validate_args_rejects_incompatible_ranges():
    validate_args(_args())

    for invalid in (
        _args(clim_start=1970),
        _args(obs_end_year=2000),
        _args(monthly_nlead=0),
        _args(target_dlat=0),
        _args(e3sm_nens=0),
        _args(eof_bootstrap_iterations=-1),
        _args(eof_bootstrap_confidence=1),
        _args(eof_reference_start_year=1970),
        _args(eof_reference_end_year=2025),
    ):
        try:
            validate_args(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected validation failure for {invalid}")


def test_atomic_to_netcdf_uses_independent_temporary_files(tmp_path):
    destination = tmp_path / "shared.nc"
    temporary_paths = []

    class FakeDataset:
        def to_netcdf(self, path, encoding):
            temporary_paths.append(Path(path))
            Path(path).write_text("complete")

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(modes_analysis.atomic_to_netcdf, FakeDataset(), destination)
            for _ in range(4)
        ]
        for future in futures:
            future.result()

    assert destination.read_text() == "complete"
    assert len(set(temporary_paths)) == 4
    assert not list(tmp_path.glob("*.tmp.*"))


def test_manifest_merge_preserves_parallel_task_products(tmp_path):
    args = _args(
        outdir=str(tmp_path),
        sources=["obs", "e3sm", "smyle"],
        merge_manifest=True,
    )
    station = modes_analysis.StationNaoDefinition()
    nao = _settings()
    pdo = {
        **_settings(),
        "mode": "PDO",
        "field": "SST",
        "frequency": "monthly",
        "domain_mode": "PDO",
        "obs_product": "HadISST1.1",
        "obs_var": "sst",
    }

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                write_manifest,
                args,
                {"NAO": nao},
                {"NAO:reference": {"status": "ok"}},
                station,
            ),
            executor.submit(
                write_manifest,
                args,
                {"PDO": pdo},
                {"PDO:reference": {"status": "ok"}},
                station,
            ),
        ]
        paths = [future.result() for future in futures]

    manifest = json.loads(paths[0].read_text())
    assert set(manifest["modes"]) == {"NAO", "PDO"}
    assert set(manifest["products"]) == {"NAO:reference", "PDO:reference"}


def test_eof_analysis_retries_svd_nonconvergence(monkeypatch):
    attempts = []

    def fake_eof_analysis():
        attempts.append(True)
        if len(attempts) == 1:
            raise ValueError("error encountered in SVD")
        values = np.linalg.svd(np.eye(2), compute_uv=False)
        return values

    def failing_numpy_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(
        modes_analysis, "eof_analysis_get_variance_mode", fake_eof_analysis
    )
    monkeypatch.setattr(modes_analysis, "_NUMPY_SVD", failing_numpy_svd)

    result = modes_analysis.eof_analysis_with_svd_fallback()

    assert len(attempts) == 2
    np.testing.assert_allclose(result, [1.0, 1.0])


def test_eof_ready_dataset_applies_complete_case_spatial_mask():
    field = xr.DataArray(
        [
            [[1.0, 2.0, np.inf, 8.0]],
            [[3.0, np.nan, 4.0, 9.0]],
            [[5.0, 6.0, 7.0, 10.0]],
        ],
        dims=("time", "lat", "lon"),
        coords={
            "time": [0, 1, 2],
            "lat": [0.0],
            "lon": [0.0, 1.0, 2.0, 3.0],
        },
        name="mode_field",
    )

    result = modes_analysis.eof_ready_dataset(field.to_dataset(), "mode_field")

    assert result["mode_field"].sel(lon=0.0).notnull().all()
    assert result["mode_field"].sel(lon=1.0).isnull().all()
    assert result["mode_field"].sel(lon=2.0).isnull().all()
    assert result["mode_field"].sel(lon=3.0).notnull().all()


def test_fixed_basis_projection_field_matches_reference_mask():
    field = xr.DataArray(
        [
            [[1.0, np.nan, 9.0]],
            [[2.0, np.nan, 8.0]],
        ],
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": [30.0], "lon": [0.0, 2.5, 5.0]},
        name="mode_field",
    )
    reference_mask = xr.DataArray(
        [[True, True, False]],
        dims=("lat", "lon"),
        coords={"lat": [30.0], "lon": [0.0, 2.5, 5.0]},
    )

    result = modes_analysis.fixed_basis_projection_field(
        field,
        reference_mask,
        mode="AMO",
        lead=1,
    )

    np.testing.assert_allclose(result.sel(lon=0.0).squeeze(), [1.0, 2.0])
    np.testing.assert_allclose(result.sel(lon=2.5).squeeze(), [0.0, 0.0])
    assert result.sel(lon=5.0).isnull().all()
    assert result.attrs["projection_missing_values_filled"] == 2
    assert result.attrs["projection_grid_points_filled"] == 1


def test_regression_pattern_preserves_spatial_missing_mask():
    field = xr.DataArray(
        [
            [[1.0, np.nan]],
            [[2.0, np.nan]],
            [[4.0, np.nan]],
        ],
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1, 2], "lat": [30.0], "lon": [0.0, 2.5]},
    )
    pc = xr.DataArray([0.0, 1.0, 2.0], dims="time", coords={"time": field.time})

    result = modes_analysis.regression_pattern_from_projected_pc(field, pc)

    assert np.isfinite(result["mode_regression_pattern"].sel(lon=0.0))
    assert np.isnan(result["mode_regression_pattern"].sel(lon=2.5))


def test_write_product_rejects_all_nan_mode_index(tmp_path, monkeypatch):
    dataset = xr.Dataset(
        {
            "mode_index": (("Y", "L", "M"), np.full((2, 1, 1), np.nan)),
        },
        coords={"Y": [2000, 2001], "L": [1], "M": [1]},
    )
    monkeypatch.setattr(
        modes_analysis, "validate_spatial_coordinates", lambda *_: None
    )

    try:
        write_product(
            dataset,
            tmp_path / "invalid.nc",
            "smyle",
            _settings(),
            _args(),
            modes_analysis.StationNaoDefinition(),
            "index",
        )
    except ValueError as error:
        assert "contains no finite values" in str(error)
    else:
        raise AssertionError("Expected an all-NaN mode index to be rejected.")


def test_mode_pcs_of_missing_samples_stay_nan():
    """A (year, member) with no forecast data is NaN, not a zero PC."""
    from workflows.modes_of_variability.analysis import _scatter_samples

    present = np.array([True, False, True, True, False, True])
    result = _scatter_samples([1.0, 2.0, 3.0, 4.0], present, (3, 2))
    np.testing.assert_array_equal(
        result, [[1.0, np.nan], [2.0, 3.0], [np.nan, 4.0]]
    )


def test_pressure_gap_at_pole_is_zero_filled_but_large_gaps_are_not():
    import xarray as xr

    from workflows.modes_of_variability.analysis import _fill_small_pressure_gaps

    lat = np.arange(20.0, 91.0, 10.0)
    lon = np.arange(0.0, 360.0, 30.0)
    rng = np.random.default_rng(0)
    field = xr.DataArray(
        rng.normal(size=(6, lat.size, lon.size)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(6), "lat": lat, "lon": lon},
    )
    mask = xr.ones_like(field.isel(time=0), dtype=bool)

    polar = field.copy()
    polar.loc[{"lat": 90.0}] = np.nan
    filled = _fill_small_pressure_gaps(polar.to_dataset(name="mode_field"), mask, mode="NAM", lead=3)
    assert bool(filled["mode_field"].notnull().all())
    assert float(filled["mode_field"].sel(lat=90.0).max()) == 0.0

    wide = field.copy()
    wide.loc[{"lat": 30.0}] = np.nan
    untouched = _fill_small_pressure_gaps(wide.to_dataset(name="mode_field"), mask, mode="NAM", lead=3)
    assert bool(untouched["mode_field"].sel(lat=30.0).isnull().all())


def test_all_zero_nmme_maps_are_treated_as_missing():
    import xarray as xr

    from workflows.modes_of_variability.analysis import mask_all_zero_fields

    values = np.full((2, 3, 2, 4, 5), 1010.0)  # Y, L, M, lat, lon
    values[:, :, 1] = 0.0            # one member stored as zeros
    values[0, 0, 0, 0, 0] = 0.0      # a single zero point is kept
    data = xr.Dataset({"psl": (("Y", "L", "M", "lat", "lon"), values)})
    result = mask_all_zero_fields(data, "PSL", label="test")["psl"]
    assert bool(result.isel(M=1).isnull().all())
    assert float(result.isel(Y=0, L=0, M=0, lat=0, lon=0)) == 0.0


# ------------------------------------------------------------------------
# 5a monthly skill row: scoring helpers and averaging
# ------------------------------------------------------------------------
YEARS = range(1980, 2000)
OBS_TIMES = pd.date_range("1979-01-01", "2003-12-01", freq="MS") + pd.Timedelta(days=14)
OBS = xr.DataArray(np.random.default_rng(1).standard_normal(OBS_TIMES.size), dims="time",
                   coords={"time": OBS_TIMES})


def _time(init_month=5, leads=24):
    times = [[pd.Timestamp(year, init_month, 15) + pd.DateOffset(months=lead - 1) for lead in range(1, leads + 1)]
             for year in YEARS]
    return xr.DataArray(np.array(times, dtype="datetime64[ns]"), dims=("Y", "L"),
                        coords={"Y": list(YEARS), "L": np.arange(1, leads + 1)})


def _index(time, members=3, noise=0.3):
    """Forecasts = the observed value at each target month plus member noise."""
    truth = OBS.sel(time=time.values.ravel()).values.reshape(time.shape)
    rng = np.random.default_rng(0)
    data = truth[..., None] + noise * rng.standard_normal((*time.shape, members))
    return xr.DataArray(data, dims=("Y", "L", "M"),
                        coords={**time.coords, "M": [f"EN{i}" for i in range(members)]})


def test_monthly_skill_scores_every_lead_and_averages():
    time = _time()
    index = _index(time)
    leads = ms.common_leads({"a": index, "b": index}, 24)
    assert leads == list(range(1, 25))
    skill, cohorts = ms.monthly_lead_skill({"a": index}, {"a": time}, OBS, leads=leads,
                                           climatology=(1981, 1998), detrend=False,
                                           require_all_members=False)
    assert skill["a"].sizes["L"] == 24 and len(cohorts[1]) == 20
    assert float(skill["a"].corr.min()) > 0.8
    average = ms.all_init_average({5: skill, 11: skill})
    assert set(average["a"].data_vars) == {"corr", "rmse"}   # no averaged p value
    np.testing.assert_allclose(average["a"].corr, skill["a"].corr)


def test_single_model_band_survives_a_member_without_qualifying_leads():
    from workflows.modes_of_variability.cross_source import nmme_skill

    time = _time(leads=6)
    index = _index(time).assign_coords(M=["CanCM4:EN0", "CanCM4:EN1", "CanCM4:EN2"])
    index[2:, :, 2] = np.nan  # EN2 has only 2 valid starts at every lead
    cohorts = {lead: list(YEARS) for lead in range(1, 7)}
    score = ms.nmme_score_function(time, OBS, cohorts, climatology=(1981, 1998), detrend=False)

    empty = score(index.isel(M=[2]))
    assert list(empty.L.values) == list(range(1, 7))
    assert bool(empty.corr.isnull().all())

    result = nmme_skill(index, score, model="CanCM4", keep_units=True)
    assert result.corr_by_member.sel(member="CanCM4:EN2").isnull().all()
    assert result.corr_by_member.sel(member="CanCM4:EN0").notnull().all()
    assert (result.member_count == 2).all()


def test_index_signature_covers_observed_basis_and_ocean_mask_but_keeps_defaults():
    sst = {**_settings(), "mode": "PDO", "domain_mode": "PDO", "field": "SST",
           "frequency": "monthly", "obs_product": "HadISST1.1", "obs_var": "sst"}

    def sig(source, settings, **args):
        return configuration_signature(source, settings, _args(**args), include_mode=True)

    # Defaults add nothing, so existing caches stay valid.
    assert "sst_ocean_mask" not in sig("e3sm", sst)
    assert '"product"' not in sig("e3sm", _settings())
    # Changing the observed basis or the SST ocean mask invalidates indices.
    assert sig("e3sm", _settings()) != sig("e3sm", {**_settings(), "obs_product": "JRA55"})
    assert sig("e3sm", sst) != sig("e3sm", sst, sst_ocean_mask_min_valid_fraction=0.9)
    assert sig("obs", sst) != sig("obs", sst, sst_ocean_mask_resolution="10m")


def _write_hadisst(root, sic_value=0.0):
    folder = root / "HadISST1.1"
    folder.mkdir(exist_ok=True)
    time = pd.date_range("2000-01-01", periods=3, freq="MS")
    coords = {"time": time, "lat": [0.0, 60.0], "lon": [0.0, 1.0]}
    xr.Dataset({"sst": (("time", "lat", "lon"), np.ones((3, 2, 2)))}, coords=coords).to_netcdf(
        folder / "sst_200001_200003.nc")
    xr.Dataset({"sic": (("time", "lat", "lon"), np.full((3, 2, 2), sic_value))}, coords=coords).to_netcdf(
        folder / "sic_200001_200003.nc")
    return folder


def test_observed_sst_signature_tracks_input_files_and_sea_ice_mask(tmp_path, monkeypatch):
    sst = {**_settings(), "mode": "PDO", "domain_mode": "PDO", "field": "SST",
           "frequency": "monthly", "obs_product": "HadISST1.1", "obs_var": "sst"}
    folder = _write_hadisst(tmp_path)
    args = _args(obs_dir=str(tmp_path))
    before = configuration_signature("obs", sst, args, include_mode=False)
    assert '"sic_file":"sic_200001_200003.nc"' in before

    # A regenerated sea-ice file (new size) or a new mask rule makes the field stale.
    xr.Dataset({"sic": (("time", "lat", "lon"), np.zeros((4, 2, 2)))},
               coords={"time": pd.date_range("2000-01-01", periods=4, freq="MS"),
                       "lat": [0.0, 60.0], "lon": [0.0, 1.0]}).to_netcdf(folder / "sic_200001_200003.nc")
    assert configuration_signature("obs", sst, args, include_mode=False) != before
    regenerated = configuration_signature("obs", sst, args, include_mode=False)
    monkeypatch.setattr("esp_lab.data_access_obs.SEA_ICE_SST_MASK_VERSION", 99)
    assert configuration_signature("obs", sst, args, include_mode=False) != regenerated

    # PSL modes and model fields do not read HadISST, so they are unchanged.
    assert "obs_inputs" not in configuration_signature("obs", _settings(), args, include_mode=False)
    assert "obs_inputs" not in configuration_signature("e3sm", sst, args, include_mode=False)


def _reference(pattern, reverse=False):
    da = xr.DataArray(np.asarray(pattern, dtype=float), dims=("lat", "lon"))
    return {"pattern": da, "valid_mask": da.notnull(), "ocean_mask": da.notnull(), "reverse_sign": reverse}


def test_model_sst_index_signature_carries_observed_basis_digest():
    sst = {**_settings(), "mode": "PDO", "domain_mode": "PDO", "field": "SST",
           "frequency": "monthly", "obs_product": "HadISST1.1", "obs_var": "sst"}
    base = {1: _reference([[1.0, 2.0], [3.0, np.nan]])}
    same = {1: _reference([[1.0 + 1e-9, 2.0], [3.0, np.nan]])}
    moved = {1: _reference([[1.0, 2.0], [3.1, np.nan]])}
    masked = {1: _reference([[1.0, 2.0], [np.nan, np.nan]])}
    flipped = {1: _reference([[1.0, 2.0], [3.0, np.nan]], reverse=True)}

    digest = reference_digest(base)
    assert digest == reference_digest(same)  # recomputing the same basis
    assert len({digest, reference_digest(moved), reference_digest(masked), reference_digest(flipped)}) == 4
    assert reference_digest(None) is None

    def sig(settings, value):
        return configuration_signature("e3sm", settings, _args(), include_mode=True, reference_digest=value)

    # Model SST indices projected on a different basis are not reused.
    assert sig(sst, digest) != sig(sst, reference_digest(moved))
    assert sig(sst, None) == configuration_signature("e3sm", sst, _args(), include_mode=True)
    # Observed references and PSL modes do not take the digest.
    assert sig(_settings(), digest) == sig(_settings(), None)
    assert configuration_signature("obs", sst, _args(), include_mode=True, reference_digest=digest) == \
        configuration_signature("obs", sst, _args(), include_mode=True)


def test_expected_products_use_digest_stored_in_observed_reference(tmp_path, monkeypatch):
    sst = {**_settings(), "mode": "PDO", "domain_mode": "PDO", "field": "SST",
           "frequency": "monthly", "obs_product": "HadISST1.1", "obs_var": "sst"}
    args = _args(outdir=str(tmp_path))
    monkeypatch.setattr("scripts.run_process_modes_of_variability.validate_args", lambda a: None)
    monkeypatch.setattr("scripts.run_process_modes_of_variability.configured_mode_settings",
                        lambda a: {"PDO": sst})
    args.sources, args.modes, args.init_months = ["obs", "e3sm"], ["PDO"], [5]
    args.e3sm_cache_tag, args.legacy_nao_layout = "e3sm", False
    products = expected_products(args)
    obs_key = next(key for key in products if key.endswith(":reference"))
    model_key = next(key for key in products if not key.endswith(":reference"))
    without = products[model_key]["index_configuration"]
    obs_index = Path(products[obs_key]["index"])
    obs_index.parent.mkdir(parents=True)
    xr.Dataset(attrs={"eof_reference_digest": "abc123"}).to_netcdf(obs_index)
    with_digest = expected_products(args)[model_key]["index_configuration"]
    assert '"digest":"abc123"' in with_digest and with_digest != without


def test_reference_sst_domain_mean_excludes_masked_land(monkeypatch):
    """The observed SST domain mean uses ocean cells only, as on the model side."""
    lat = np.arange(22.5, 70.0, 5.0)
    lon = np.arange(112.5, 260.0, 5.0)
    time = pd.date_range("1990-01-01", periods=6, freq="MS")
    values = np.ones((time.size, lat.size, lon.size))
    land = dict(lat=3, lon=4)
    values[:, land["lat"], land["lon"]] = 101.0  # finite fill on a land cell
    sample = xr.DataArray(
        values, dims=("time", "lat", "lon"),
        coords={"time": time, "lat": lat, "lon": lon},
    )

    def fake_ocean_mask(data, **kwargs):
        mask = data.notnull().all("time")
        mask[land["lat"], land["lon"]] = False
        return mask

    monkeypatch.setattr(modes_analysis, "generate_reference_ocean_mask", fake_ocean_mask)
    settings = {"mode": "PDO", "lat_s": 20, "lat_n": 70, "lon_w": 110, "lon_e": 260}
    args = Namespace(remove_domain_mean=True)

    prepared, ocean_mask = modes_analysis.prepare_reference_domain(sample, settings, args)

    field = prepared["mode_field"]
    assert bool(field.isel(lat=land["lat"], lon=land["lon"]).isnull().all())
    np.testing.assert_allclose(field.where(ocean_mask).fillna(0.0).values, 0.0, atol=1e-12)
    assert ocean_mask.dims == ("lat", "lon")
    assert int(ocean_mask.sum()) == lat.size * lon.size - 1


def test_regression_pattern_uses_paired_samples_at_each_cell():
    field = xr.DataArray(
        [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [np.nan, 6.0], [np.nan, 8.0]],
        dims=("time", "lon"),
        coords={"time": np.arange(5), "lon": [0.0, 1.0]},
    )
    pc = xr.DataArray(np.arange(5.0), dims="time", coords={"time": field.time})
    field = field + 0.01 * xr.DataArray([0.0, 1.0, -1.0, 1.0, -1.0], dims="time")

    result = modes_analysis.regression_pattern_from_projected_pc(field, pc)

    slope = result["mode_regression_pattern"].values
    assert abs(slope[0] - 1.0) < 0.02
    assert abs(slope[1] - 2.0) < 0.02
    intercept = result["mode_regression_intercept"].values
    assert abs(intercept[0]) < 0.02
    # The gappy cell's p-value uses 3 pairs (1 degree of freedom), so it is
    # less significant than the complete cell with the same fit quality.
    pvalue = result["mode_regression_pvalue"].values
    assert pvalue[0] > pvalue[1]
