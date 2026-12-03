import importlib.util
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from esp_lab.data_access_obs import (
    crop_time,
    drop_feb29,
    preprocessor_monthly,
    transform_to_mid_month,
)

_MODULE_PATH = Path(__file__).resolve().parents[1] / "esp_lab" / "data_access_obs.py"
_SPEC = importlib.util.spec_from_file_location("data_access_obs", _MODULE_PATH)
obs_access = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(obs_access)


def _write_monthly_obs(path, var_name="PRECT"):
    time = [pd.Timestamp(2000, month, 15) for month in range(1, 13)]
    ds = xr.Dataset(
        {
            var_name: (
                ("time", "lat", "lon"),
                np.ones((12, 2, 3), dtype=np.float32),
            )
        },
        coords={
            "time": time,
            "lat": [-45.0, 45.0],
            "lon": [0.0, 120.0, 240.0],
        },
    )
    ds.to_netcdf(path)


def test_get_monthly_data_falls_back_to_native_obs_filename(tmp_path):
    product_dir = tmp_path / "GPCP_v2.3"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "PRECT_200001_200012.nc")

    ds = obs_access.get_monthly_data(
        obs_dir=str(tmp_path),
        product="GPCP_v2.3",
        field="PRECT",
        field_map={"PRECT": "pr"},
        start_year=2000,
        end_year=2000,
        harmonize_time=False,
    )

    assert list(ds.data_vars) == ["pr"]
    assert ds["pr"].sizes == {"time": 12, "lat": 2, "lon": 3}


def test_get_monthly_data_can_preserve_native_obs_variable_name(tmp_path):
    product_dir = tmp_path / "GPCP_v2.3"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "PRECT_200001_200012.nc")

    ds = obs_access.get_monthly_data(
        obs_dir=str(tmp_path),
        product="GPCP_v2.3",
        field="PRECT",
        field_map={"PRECT": "PRECT"},
        start_year=2000,
        end_year=2000,
        harmonize_time=False,
    )

    assert list(ds.data_vars) == ["PRECT"]
    assert ds["PRECT"].sizes == {"time": 12, "lat": 2, "lon": 3}


def test_obs_region_mask_treats_zero_to_360_as_full_longitude():
    da = xr.DataArray(
        np.ones((3, 4)),
        dims=("lat", "lon"),
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]},
    )

    mask = obs_access.obs_region_mask(da, [0.0, 360.0, -20.0, 20.0])

    assert mask.sel(lat=0.0).all()
    assert not mask.sel(lat=-30.0).any()
    assert not mask.sel(lat=30.0).any()


def test_hadisst2_sst_reads_project_tos_file(tmp_path):
    # The shared archive stores HadISST2 "sst" (degC) in tos_*.nc next to a
    # Kelvin ts_*.nc; the lookup must take tos and never fall back to ts.
    product_dir = tmp_path / "HadISST2"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "tos_200001_200012.nc", var_name="sst")
    _write_monthly_obs(product_dir / "ts_200001_200012.nc", var_name="ts")

    for field in ("TS", "SST"):  # SST-index script and modes-of-variability callers
        ds = obs_access.get_monthly_data(
            obs_dir=str(tmp_path), product="HadISST2", field=field,
            field_map={field: "sst"},
        )
        assert "sst" in ds
        assert "ts" not in ds

    assert obs_access.obs_file_pattern(tmp_path, "HadISST2", "sst") == f"{tmp_path}/HadISST2/tos_*.nc"
    assert obs_access.obs_file_pattern(tmp_path, "ERA5", "tas") == f"{tmp_path}/ERA5/tas_*.nc"


def test_hadisst2_sst_without_tos_file_does_not_use_ts(tmp_path):
    product_dir = tmp_path / "HadISST2"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "ts_200001_200012.nc", var_name="ts")

    try:
        obs_access.get_monthly_data(
            obs_dir=str(tmp_path), product="HadISST2", field="TS", field_map={"TS": "sst"},
        )
    except FileNotFoundError:
        return
    raise AssertionError("HadISST2 sst must not be read from the Kelvin ts file")


# ------------------------------------------------------------------------
# observation monthly preprocessing
# ------------------------------------------------------------------------
def test_preprocessor_monthly_datetime64():
    time_pd = pd.date_range("1999-01-01", periods=24, freq="MS")
    ds = xr.Dataset({"obs_var": ("time", np.random.rand(24))}, coords={"time": time_pd})
    res = preprocessor_monthly(ds, field="obs_var", start_year=2000, end_year=2000, harmonize_time=True)
    # Month-start observational timestamps should stay in their represented
    # month instead of being shifted backward.
    assert len(res.time) == 12


def test_preprocessor_monthly_cftime():
    time_cf = [cftime.DatetimeNoLeap(y, m, 1) for y in [1999, 2000] for m in range(1, 13)]
    ds = xr.Dataset({"obs_var": ("time", np.random.rand(24))}, coords={"time": time_cf})
    res = preprocessor_monthly(ds, field="obs_var", start_year="2000", end_year="2000", harmonize_time=True)
    assert len(res.time) == 12


def test_transform_to_mid_month_keeps_existing_midmonth():
    time_cf = [cftime.DatetimeNoLeap(2000, m, 15) for m in range(1, 4)]
    ds = xr.Dataset({"obs_var": ("time", np.arange(3))}, coords={"time": time_cf})

    res = transform_to_mid_month(ds)

    assert list(res.time.values) == time_cf


def test_transform_to_mid_month_uses_bounds_for_following_month_start():
    ds = xr.Dataset(
        {
            "obs_var": ("time", np.arange(2)),
            "time_bnds": (
                ("time", "bnds"),
                [
                    [cftime.DatetimeNoLeap(2000, 1, 1), cftime.DatetimeNoLeap(2000, 2, 1)],
                    [cftime.DatetimeNoLeap(2000, 2, 1), cftime.DatetimeNoLeap(2000, 3, 1)],
                ],
            ),
        },
        coords={
            "time": [
                cftime.DatetimeNoLeap(2000, 2, 1),
                cftime.DatetimeNoLeap(2000, 3, 1),
            ],
            "bnds": [0, 1],
        },
    )
    ds["time"].attrs["bounds"] = "time_bnds"

    res = transform_to_mid_month(ds)

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(2000, 1, 15),
        cftime.DatetimeNoLeap(2000, 2, 15),
    ]


def test_transform_to_mid_month_preserves_datetime64_calendar():
    time_pd = pd.date_range("2000-01-01", periods=2, freq="MS")
    ds = xr.Dataset({"obs_var": ("time", np.arange(2))}, coords={"time": time_pd})

    res = transform_to_mid_month(ds)

    assert np.issubdtype(res.time.dtype, np.datetime64)
    assert list(res.time.values) == [
        np.datetime64("2000-01-15T00:00:00.000000000"),
        np.datetime64("2000-02-15T00:00:00.000000000"),
    ]


def test_drop_feb29_datetime64():
    time_pd = pd.to_datetime(["2000-02-28", "2000-02-29", "2000-03-01"])
    ds = xr.Dataset({"obs_var": ("time", np.arange(3))}, coords={"time": time_pd})

    res = drop_feb29(ds)

    assert list(res.time.values) == [
        np.datetime64("2000-02-28T00:00:00.000000000"),
        np.datetime64("2000-03-01T00:00:00.000000000"),
    ]


def test_preprocessor_monthly_preserves_feb29_month_end():
    time_pd = pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"])
    ds = xr.Dataset({"obs_var": ("time", np.arange(3))}, coords={"time": time_pd})

    res = preprocessor_monthly(ds, field="obs_var", harmonize_time=True)

    assert list(res.time.dt.month.values) == [1, 2, 3]
    assert list(res.time.dt.day.values) == [15, 15, 15]
    assert list(res.obs_var.values) == [0, 1, 2]


# ------------------------------------------------------------------------
# observation time selection
# ------------------------------------------------------------------------
@pytest.mark.parametrize("bounds", [(2000, 2002), ("2000", "2002")])
def test_crop_time_datetime64_accepts_integer_and_string_years(bounds):
    ds = xr.Dataset(
        {"data": ("time", [1, 2, 3, 4, 5])},
        coords={"time": pd.date_range("1999-01-01", periods=5, freq="YS")}
    )
    result = crop_time(ds, start_year=bounds[0], end_year=bounds[1])

    np.testing.assert_array_equal(result.time.dt.year, [2000, 2001, 2002])
    np.testing.assert_array_equal(result.data, [2, 3, 4])


def test_crop_time_cftime():
    time_cftime = [cftime.DatetimeNoLeap(y, 1, 1) for y in [1999, 2000, 2001, 2002, 2003]]
    ds = xr.Dataset({"data": ("time", [1, 2, 3, 4, 5])}, coords={"time": time_cftime})
    result = crop_time(ds, start_year="2000", end_year="2002")

    np.testing.assert_array_equal(result.time.dt.year, [2000, 2001, 2002])
    np.testing.assert_array_equal(result.data, [2, 3, 4])


def test_crop_time_integer_coords():
    ds = xr.Dataset(
        {"data": ("time", [1, 2, 3, 4, 5])},
        coords={"time": [1999, 2000, 2001, 2002, 2003]}
    )
    result = crop_time(ds, start_year=2000, end_year=2002)

    np.testing.assert_array_equal(result.time, [2000, 2001, 2002])
    np.testing.assert_array_equal(result.data, [2, 3, 4])


def test_crop_time_without_time_coordinate_returns_equivalent_dataset():
    source = xr.Dataset({"data": ("station", [1, 2, 3])})

    result = crop_time(source, start_year=2000, end_year=2002)

    xr.testing.assert_identical(result, source)


def test_crop_time_rejects_reversed_year_bounds():
    source = xr.Dataset(
        {"data": ("time", [1, 2])},
        coords={"time": pd.date_range("2000-01-01", periods=2, freq="YS")},
    )

    with pytest.raises(ValueError, match="must be <="):
        crop_time(source, start_year=2002, end_year=2000)
