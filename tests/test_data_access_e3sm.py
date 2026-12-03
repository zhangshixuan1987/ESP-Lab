import cftime
import numpy as np
import pandas as pd
import xarray as xr

from esp_lab import data_access_e3sm
from esp_lab.data_access_e3sm import (
    drop_feb29,
    e3sm_region_mask,
    e3sm_regional_weights,
    time_set_midmonth,
)


def _dataset_with_time(times):
    return xr.Dataset(
        {"TS": ("time", np.arange(len(times), dtype=float))},
        coords={"time": times},
    )


def test_time_set_midmonth_keeps_represented_month_from_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 5, 1),
            cftime.DatetimeNoLeap(1980, 6, 1),
        ]
    )
    ds.encoding["source"] = "/tmp/TS_198005_198006.nc"

    res = time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_shifts_following_month_from_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 6, 1),
            cftime.DatetimeNoLeap(1980, 7, 1),
        ]
    )
    ds.encoding["source"] = "/tmp/TS_198005_198006.nc"

    res = time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_shifts_day_one_without_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 6, 1),
            cftime.DatetimeNoLeap(1980, 7, 1),
        ]
    )

    res = time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_keeps_end_of_month_without_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 5, 31),
            cftime.DatetimeNoLeap(1980, 6, 30),
        ]
    )

    res = time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_uses_bounds_before_filename():
    ds = xr.Dataset(
        {
            "TS": ("time", np.arange(2, dtype=float)),
            "time_bnds": (
                ("time", "bnds"),
                [
                    [cftime.DatetimeNoLeap(1980, 5, 1), cftime.DatetimeNoLeap(1980, 6, 1)],
                    [cftime.DatetimeNoLeap(1980, 6, 1), cftime.DatetimeNoLeap(1980, 7, 1)],
                ],
            ),
        },
        coords={
            "time": [
                cftime.DatetimeNoLeap(1980, 6, 1),
                cftime.DatetimeNoLeap(1980, 7, 1),
            ],
            "bnds": [0, 1],
        },
    )
    ds["time"].attrs["bounds"] = "time_bnds"
    ds.encoding["source"] = "/tmp/TS_198006_198007.nc"

    res = time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_preserves_datetime64_calendar():
    ds = _dataset_with_time(pd.date_range("1980-06-01", periods=2, freq="MS"))

    res = time_set_midmonth(ds, "time")

    assert np.issubdtype(res.time.dtype, np.datetime64)
    assert list(res.time.values) == [
        np.datetime64("1980-05-15T00:00:00.000000000"),
        np.datetime64("1980-06-15T00:00:00.000000000"),
    ]


def test_model_drop_feb29_datetime64():
    ds = _dataset_with_time(pd.to_datetime(["2000-02-28", "2000-02-29", "2000-03-01"]))

    res = drop_feb29(ds)

    assert list(res.time.values) == [
        np.datetime64("2000-02-28T00:00:00.000000000"),
        np.datetime64("2000-03-01T00:00:00.000000000"),
    ]


def test_time_set_midmonth_preserves_feb29_month_end():
    ds = _dataset_with_time(pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"]))

    res = time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        np.datetime64("2000-01-15T00:00:00.000000000"),
        np.datetime64("2000-02-15T00:00:00.000000000"),
        np.datetime64("2000-03-15T00:00:00.000000000"),
    ]


def test_get_monthly_data_uses_resolved_files_without_archive_discovery(monkeypatch):
    resolved = [["/archive/case/EN00/TWS_200005_200006.nc"]]

    def forbid_discovery(**kwargs):
        raise AssertionError("archive discovery should be skipped")

    def fake_open_mfdataset(files, **kwargs):
        assert files == resolved
        return xr.Dataset(
            {"TWS": (("Y", "M", "L"), np.ones((1, 1, 2)))},
            coords={"L": [1, 2]},
        )

    monkeypatch.setattr(data_access_e3sm, "nested_file_list_by_init", forbid_discovery)
    monkeypatch.setattr(data_access_e3sm.xr, "open_mfdataset", fake_open_mfdataset)

    result = data_access_e3sm.get_monthly_data(
        data_dir="/archive",
        case_prefix="case",
        members=["EN00"],
        init_tags=["2000050100"],
        field="TWS",
        nlead=2,
        resolved_files=resolved,
    )

    assert result.sizes == {"Y": 1, "L": 2, "M": 1}
    assert result.Y.values.tolist() == ["2000050100"]


# ------------------------------------------------------------------------
# e3sm mask
# ------------------------------------------------------------------------
def _make_da():
    lat = np.linspace(-90, 90, 100)
    lon = np.linspace(0, 359, 100)
    data = np.ones((100, 100))
    return xr.DataArray(data, coords={"lat": lat, "lon": lon}, dims=["lat", "lon"])


def test_e3sm_region_mask_shape():
    da = _make_da()
    mask = e3sm_region_mask(da, [-170, -120, -5, 5])
    assert mask.shape == da.shape


def test_e3sm_regional_weights_zero_outside_region():
    da = _make_da()
    mask = e3sm_region_mask(da, [-170, -120, -5, 5])
    weights = e3sm_regional_weights(da, [-170, -120, -5, 5])
    bool_mask = mask.astype(bool)
    assert (weights.where(~bool_mask).fillna(0) == 0).all()


def test_e3sm_regional_weights_nonzero_inside_region():
    da = _make_da()
    mask = e3sm_region_mask(da, [-170, -120, -5, 5])
    weights = e3sm_regional_weights(da, [-170, -120, -5, 5])
    bool_mask = mask.astype(bool)
    assert weights.where(bool_mask).count().values > 0


def test_e3sm_region_mask_treats_zero_to_360_as_full_longitude():
    da = xr.DataArray(
        np.ones((3, 4)),
        dims=("lat", "lon"),
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]},
    )

    mask = e3sm_region_mask(da, [0.0, 360.0, -20.0, 20.0])

    assert mask.sel(lat=0.0).all()
    assert not mask.sel(lat=-30.0).any()
    assert not mask.sel(lat=30.0).any()


# ------------------------------------------------------------------------
# e3sm regional statistics
# ------------------------------------------------------------------------
def _uniform_global_field():
    lat = np.linspace(-90, 90, 100)
    lon = np.linspace(0, 359, 100)
    return xr.DataArray(
        np.ones((lat.size, lon.size)),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
    )


def test_nino34_mask_is_nonempty_and_respects_latitude_bounds():
    field = _uniform_global_field()

    mask = e3sm_region_mask(field, [170, 240, -5, 5])

    assert int(mask.sum()) > 0, "Niño3.4 must contain grid cells on a 0–360 grid"
    selected_lat = field.lat.where(mask.any("lon"), drop=True)
    assert float(selected_lat.min()) >= -5
    assert float(selected_lat.max()) <= 5


def test_equivalent_longitude_conventions_select_identical_region():
    field = _uniform_global_field()

    positive = e3sm_region_mask(field, [190, 240, -5, 5])
    negative = e3sm_region_mask(field, [-170, -120, -5, 5])

    xr.testing.assert_identical(negative, positive)
