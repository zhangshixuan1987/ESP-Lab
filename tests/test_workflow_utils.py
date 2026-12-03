import os
import time

import cftime
import numpy as np
import pytest
import xarray as xr

from esp_lab.leadtime_validation import check_remove_drift_sample
from esp_lab.utils.netcdf_utils import atomic_to_netcdf, cleanup_netcdf_temp_files, load_netcdf
from esp_lab.utils.resource_utils import ResourceTracker
from esp_lab.utils.unit_conversion import (
    KELVIN_OFFSET,
    SEAWATER_DENSITY,
    SEAWATER_HEAT_CAPACITY,
    convert_kelvin_to_celsius,
    convert_mpas_ohc_to_jm2,
    convert_pa_to_hpa,
    convert_precip_mps_to_mmday,
    no_unit_conversion,
)


class _Resource:
    def __init__(self, name, closed):
        self.name = name
        self.closed = closed

    def close(self):
        self.closed.append(self.name)


def test_resource_tracker_closes_unique_resources_in_reverse_order():
    closed = []
    first = _Resource("first", closed)
    second = _Resource("second", closed)
    tracker = ResourceTracker(first, second)

    assert tracker.track(first) is first
    assert tracker.track(None) is None
    tracker.close()
    tracker.close()

    assert closed == ["first", "second"]
    with pytest.raises(RuntimeError, match="closed"):
        tracker.track(_Resource("late", closed))


def test_atomic_netcdf_round_trip_and_temp_cleanup(tmp_path):
    destination = tmp_path / "cache.nc"
    stale = tmp_path / ".cache.nc.tmp.stale"
    stale.write_text("incomplete")
    old_time = time.time() - 7200
    os.utime(stale, (old_time, old_time))

    removed = cleanup_netcdf_temp_files(destination, max_age_hours=1)
    assert removed == [stale]

    dataset = xr.Dataset({"value": ("x", [1.0, 2.0])})
    assert atomic_to_netcdf(dataset, destination) == destination
    xr.testing.assert_identical(load_netcdf(destination), dataset)
    assert not list(tmp_path.glob(".cache.nc.tmp.*"))


def test_unit_conversions_preserve_lazy_xarray_behavior():
    kelvin = xr.DataArray([273.15, 274.15], dims="x", attrs={"units": "K"})
    precip = xr.DataArray([1.0e-3], dims="x", attrs={"units": "m/s"})
    pressure = xr.DataArray([100000.0], dims="x", attrs={"units": "Pa"})

    np.testing.assert_allclose(convert_kelvin_to_celsius(kelvin), [0.0, 1.0])
    np.testing.assert_allclose(convert_precip_mps_to_mmday(precip), [86400.0])
    np.testing.assert_allclose(convert_pa_to_hpa(pressure), [1000.0])
    assert convert_kelvin_to_celsius(kelvin).attrs["units"] == r"$^\circ$C"
    assert convert_precip_mps_to_mmday(precip).attrs["units"] == "mm/day"
    assert convert_pa_to_hpa(pressure).attrs["units"] == "hPa"
    assert no_unit_conversion(kelvin, units="standardized").attrs["units"] == "standardized"


def test_sampled_drift_validation_accepts_consistent_anomaly(capsys):
    data = xr.DataArray(
        np.arange(8.0).reshape(2, 2, 2),
        dims=("Y", "M", "L"),
        coords={"Y": [2000, 2001], "M": [0, 1], "L": [1, 2]},
    )
    verification_time = xr.DataArray(
        [
            [cftime.DatetimeNoLeap(2000, 1, 15), cftime.DatetimeNoLeap(2000, 4, 15)],
            [cftime.DatetimeNoLeap(2001, 1, 15), cftime.DatetimeNoLeap(2001, 4, 15)],
        ],
        dims=("Y", "L"),
        coords={"Y": data.Y, "L": data.L},
    )
    climatology = data.mean(("Y", "M"))
    anomaly = data - climatology

    check_remove_drift_sample(
        data, verification_time, anomaly, climatology, 2000, 2001,
        sample={"Y": 0, "M": 0, "L": 0}, name="test",
    )

    assert "sample reconstruction PASS" in capsys.readouterr().out


def test_atomic_to_netcdf_computes_dask_data_before_writing(tmp_path):
    import dask.array as da
    import numpy as np
    import pytest
    import xarray as xr

    from esp_lab.utils.netcdf_utils import atomic_to_netcdf

    lazy = xr.Dataset({"x": (("t",), da.arange(10, chunks=3).astype("float32"))})
    out = atomic_to_netcdf(lazy, tmp_path / "small.nc")
    with xr.open_dataset(out) as ds:
        np.testing.assert_array_equal(ds["x"].values, np.arange(10))

    # Above the in-memory limit the write stays lazy and says so.
    with pytest.warns(RuntimeWarning, match="lazily"):
        atomic_to_netcdf(lazy, tmp_path / "big.nc", max_in_memory_bytes=1)
    assert (tmp_path / "big.nc").is_file()


# ------------------------------------------------------------------------
# MPAS cell-integrated OHC (J, kelvin) converts to EN4-style J m-2 per lat/lon box
# ------------------------------------------------------------------------
def _mesh(path, lat, lon, area, bottom_depth):
    xr.Dataset({
        "latCell": ("nCells", np.radians(lat)),
        "lonCell": ("nCells", np.radians(lon)),
        "areaCell": ("nCells", np.asarray(area, dtype=float)),
        "bottomDepth": ("nCells", np.asarray(bottom_depth, dtype=float)),
    }).to_netcdf(path)
    return path


def test_converts_cell_integrated_kelvin_ohc_to_jm2(tmp_path):
    # Two 10-degree boxes: a deep one (two cells) and a shelf box (one 200 m cell).
    mesh = _mesh(tmp_path / "mesh.nc", lat=[5, 5, 5], lon=[4, 6, 15],
                 area=[1.0e9, 3.0e9, 2.0e9], bottom_depth=[4000, 4000, 200])
    rho_cp = SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY
    ohc_degc = np.array([3.0e10, 1.0e10])  # target J m-2 (T in degC)
    mean_area = np.array([2.0e9, 2.0e9])
    depth = np.array([700.0, 200.0])
    # What MPAS reports: kelvin-based column heat times cell area.
    mpas = (ohc_degc + rho_cp * KELVIN_OFFSET * depth) * mean_area
    da = xr.DataArray(mpas[None, :], dims=("lat", "lon"), coords={"lat": [5.0], "lon": [5.0, 15.0]},
                      attrs={"units": "J"})

    out = convert_mpas_ohc_to_jm2(da, mesh_path=mesh)

    np.testing.assert_allclose(out.values[0], ohc_degc, rtol=1e-6)
    assert out.attrs["units"] == "J m-2"


def test_empty_boxes_use_nearest_cell_and_stay_lazy(tmp_path):
    mesh = _mesh(tmp_path / "mesh.nc", lat=[0.5], lon=[0.5], area=[1.0e9], bottom_depth=[5000])
    da = xr.DataArray(np.ones((2, 1, 2)), dims=("time", "lat", "lon"),
                      coords={"lat": [0.5], "lon": [0.5, 1.5]}).chunk({"time": 1})

    out = convert_mpas_ohc_to_jm2(da, mesh_path=mesh)

    assert out.chunks is not None  # still lazy
    values = out.compute().values
    assert np.isfinite(values).all() and np.allclose(values[..., 0], values[..., 1])
