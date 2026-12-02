"""Natural Earth SST land masks keep Western Hemisphere land on both grids."""

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("regionmask")

from esp_lab import data_access_nmme  # noqa: E402
from esp_lab.utils import sst_utils  # noqa: E402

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
    lon = GRIDS[name]
    data = xr.DataArray(np.zeros((LAT.size, lon.size)), dims=("lat", "lon"),
                        coords={"lat": LAT, "lon": lon})
    land = sst_utils._natural_earth_land_mask(data, lon_name="lon", lat_name="lat").astype(bool)
    _check(land, lon)


@pytest.mark.parametrize("name", GRIDS)
def test_nmme_ocean_mask_covers_the_americas(name):
    lon = GRIDS[name]
    data = xr.DataArray(np.zeros((LAT.size, lon.size)), dims=("lat", "lon"),
                        coords={"lat": LAT, "lon": lon})
    land = ~data_access_nmme._natural_earth_ocean_mask(data, "lon", "lat")
    _check(land, lon)
