import numpy as np
import pytest
import xarray as xr

from esp_lab import data_access_nmme
from esp_lab.utils import sst_utils


def _sst(values, units):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=("lat", "lon"),
        coords={"lat": [-1.0, 1.0], "lon": [120.0, 122.0]},
        attrs={"units": units},
        name="TS",
    )


def test_normalize_sst_respects_celsius_units():
    data = _sst([[20.0, 21.0], [22.0, 23.0]], "degC")
    actual = sst_utils.normalize_sst_to_degc(data)
    xr.testing.assert_allclose(actual, data)
    assert actual.attrs["units"] == "degC"


def test_normalize_sst_converts_kelvin_units():
    data = _sst([[293.15, 294.15], [295.15, 296.15]], "K")
    actual = sst_utils.normalize_sst_to_degc(data)
    np.testing.assert_allclose(actual, [[20.0, 21.0], [22.0, 23.0]])
    assert actual.attrs["units"] == "degC"


def test_normalize_sst_infers_missing_units():
    data = _sst([[293.15, 294.15], [295.15, 296.15]], "")
    actual = sst_utils.normalize_sst_to_degc(data)
    np.testing.assert_allclose(actual, [[20.0, 21.0], [22.0, 23.0]])
    assert actual.attrs["sst_unit_inference"].startswith("sample_mean=")


def test_normalize_sst_infers_missing_units_on_chunked_data():
    data = _sst([[293.15, 294.15], [295.15, 296.15]], "").chunk(
        {"lat": 1, "lon": 1}
    )
    actual = sst_utils.normalize_sst_to_degc(data)
    np.testing.assert_allclose(actual.compute(), [[20.0, 21.0], [22.0, 23.0]])


def test_prepare_sst_masks_nonphysical_values_and_land(tmp_path, monkeypatch):
    data = _sst([[293.15, 999.0], [295.15, 296.15]], "K")

    def fake_land_mask(data, *, lon_name, lat_name):
        return xr.DataArray(
            [[0, 0], [1, 0]],
            dims=(lat_name, lon_name),
            coords={lat_name: data[lat_name], lon_name: data[lon_name]},
            name="sftlf",
        ).astype("int8")

    monkeypatch.setattr(sst_utils, "_natural_earth_land_mask", fake_land_mask)
    path = tmp_path / "fixed" / "sftlf.test.nc"
    actual, land = sst_utils.prepare_sst(
        data,
        land_mask_path=path,
        source="test-source",
    )

    assert path.exists()
    assert bool(land.sel(lat=1.0, lon=120.0))
    assert np.isnan(actual.sel(lat=-1.0, lon=122.0))  # nonphysical
    assert np.isnan(actual.sel(lat=1.0, lon=120.0))  # land
    assert float(actual.sel(lat=-1.0, lon=120.0)) == 20.0


def test_cached_land_mask_is_rebuilt_for_a_different_grid(tmp_path, monkeypatch):
    calls = []

    def fake_land_mask(data, *, lon_name, lat_name):
        calls.append(tuple(float(v) for v in data[lon_name].values))
        return xr.zeros_like(
            data.isel({dim: 0 for dim in data.dims if dim not in {lat_name, lon_name}}),
            dtype="int8",
        ).rename("sftlf")

    monkeypatch.setattr(sst_utils, "_natural_earth_land_mask", fake_land_mask)
    path = tmp_path / "sftlf.test.nc"
    first = _sst([[20.0, 21.0], [22.0, 23.0]], "degC")
    second = first.assign_coords(lon=[121.0, 123.0])

    sst_utils.load_or_create_land_mask(first, path, source="test")
    sst_utils.load_or_create_land_mask(first, path, source="test")
    sst_utils.load_or_create_land_mask(second, path, source="test")

    assert calls == [(120.0, 122.0), (121.0, 123.0)]


# ------------------------------------------------------------------------
# Natural Earth SST land masks keep Western Hemisphere land on both grids
# ------------------------------------------------------------------------


LAT = np.arange(-87.5, 90, 5.0)
GRIDS = {"0..360": np.arange(2.5, 360, 5.0), "-180..180": np.arange(-177.5, 180, 5.0)}


def _lon(grid_lon, east_lon):
    """Express a longitude given in degrees east (0..360) on ``grid_lon``."""
    return east_lon if grid_lon.max() > 180 else (east_lon + 180) % 360 - 180


def _check(land, grid_lon):
    assert bool(land.sel(lat=37.5, lon=_lon(grid_lon, 262.5)))       # Kansas
    assert bool(land.sel(lat=-12.5, lon=_lon(grid_lon, 307.5)))      # Brazil
    assert bool(land.sel(lat=12.5, lon=_lon(grid_lon, 17.5)))        # Sahel
    assert not bool(land.sel(lat=2.5, lon=_lon(grid_lon, 202.5)))    # Pacific
    assert not bool(land.sel(lat=17.5, lon=_lon(grid_lon, 317.5)))   # Atlantic MDR


@pytest.mark.parametrize("name", GRIDS)
def test_sst_land_mask_covers_the_americas(name):
    pytest.importorskip("regionmask")
    lon = GRIDS[name]
    data = xr.DataArray(np.zeros((LAT.size, lon.size)), dims=("lat", "lon"),
                        coords={"lat": LAT, "lon": lon})
    land = sst_utils._natural_earth_land_mask(data, lon_name="lon", lat_name="lat").astype(bool)
    _check(land, lon)


@pytest.mark.parametrize("name", GRIDS)
def test_nmme_ocean_mask_covers_the_americas(name):
    pytest.importorskip("regionmask")
    lon = GRIDS[name]
    data = xr.DataArray(np.zeros((LAT.size, lon.size)), dims=("lat", "lon"),
                        coords={"lat": LAT, "lon": lon})
    land = ~data_access_nmme._natural_earth_ocean_mask(data, "lon", "lat")
    _check(land, lon)
