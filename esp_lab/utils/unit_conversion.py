"""Lazy unit conversions shared by prediction-skill workflows."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import xarray as xr

# MPAS-Ocean seawater constants (also used by the EN4 OHC700 product).
SEAWATER_DENSITY = 1026.0  # kg m-3
SEAWATER_HEAT_CAPACITY = 3996.0  # J kg-1 K-1
KELVIN_OFFSET = 273.15


def convert_kelvin_to_celsius(data):
    """Convert kelvin to degrees Celsius while preserving lazy evaluation."""
    converted = data - 273.15
    converted.attrs["units"] = r"$^\circ$C"
    return converted


# Model surface temperature (TS) standing in for SST: over sea ice TS is the ice
# surface temperature, while SST references such as HadISST1.1 hold
# sea-ice-covered ocean at -1.8 C, so TS is capped there the same way.
SEA_ICE_SST_DEGC = -1.8
SST_FROM_TS_VERSION = "ts_capped_at_sea_ice_sst_v1"


def cap_sst_at_sea_ice_value(data):
    """Raise SST (degC) below the sea-ice value to it, as HadISST1.1 does."""
    capped = data.where(data.isnull() | (data >= SEA_ICE_SST_DEGC), SEA_ICE_SST_DEGC)
    capped.attrs = dict(data.attrs)
    return capped


def convert_ts_to_sst_celsius(data):
    """Model TS (K) as SST in degC, capped at the sea-ice value."""
    converted = cap_sst_at_sea_ice_value(convert_kelvin_to_celsius(data))
    converted.attrs["sst_from_ts"] = SST_FROM_TS_VERSION
    return converted


def convert_precip_mps_to_mmday(data):
    """Convert precipitation from metres per second to millimetres per day."""
    converted = data * (1000.0 * 86400.0)
    converted.attrs["units"] = "mm/day"
    return converted


def convert_pa_to_hpa(data):
    """Convert pressure from pascals to hectopascals."""
    converted = data * 1.0e-2
    converted.attrs["units"] = "hPa"
    return converted


def no_unit_conversion(data, units=None):
    """Return a lazy copy and optionally standardize its unit attribute."""
    converted = data * 1.0
    if units is not None:
        converted.attrs["units"] = units
    return converted


# Weights of the map that produced the archive's 180x360_aave OHC fields.
DEFAULT_OHC_REMAP_FILE = (
    "/global/cfs/cdirs/e3sm/diagnostics/maps/"
    "map_IcoswISC30E3r5_to_cmip6_180x360_traave.20240221.nc"
)
# 2: box area and depth from the remap weights, water column below ice shelves,
# boxes with land ice or exactly zero heat content masked.
OHC_CONVERSION_VERSION = "mpas_ohc700_v2"


def _box_edges(centers):
    centers = np.asarray(centers, dtype=float)
    step = float(np.mean(np.diff(centers)))
    return np.concatenate([centers - step / 2.0, [centers[-1] + step / 2.0]])


def _mesh_columns(mesh, depth_m):
    """Per-cell area, water-column depth within the top ``depth_m``, and land-ice flag."""
    def cells(name):
        value = mesh[name]
        return (value.isel(Time=0) if "Time" in value.dims else value).values.astype(float)

    area = cells("areaCell")
    bottom = np.minimum(cells("bottomDepth"), float(depth_m))
    if "landIceDraft" in mesh:
        # Below an ice shelf the water starts at the ice base, not the sea surface.
        top = np.minimum(np.maximum(-cells("landIceDraft"), 0.0), float(depth_m))
        depth = np.maximum(bottom - top, 0.0)
    else:
        depth = bottom
    land_ice = cells("landIceMask") > 0 if "landIceMask" in mesh else np.zeros(area.size, bool)
    return area, depth, land_ice


def _remap_box_means(map_path, lat, lon, area, depth, land_ice):
    """Box means weighted exactly as the remap that produced the field."""
    with xr.open_dataset(map_path) as remap:
        row = remap["row"].values.astype(np.int64) - 1
        col = remap["col"].values.astype(np.int64) - 1
        weight = remap["S"].values.astype(float)
        covered = remap["frac_b"].values.astype(float)
        box_lat, box_lon = remap["yc_b"].values, np.mod(remap["xc_b"].values, 360.0)
    if col.max() >= area.size:
        raise ValueError("Remap source grid does not match the MPAS mesh.")
    iy = np.abs(box_lat[:, None] - lat[None, :]).argmin(axis=1)
    ix = np.abs(box_lon[:, None] - lon[None, :]).argmin(axis=1)
    if np.abs(lat[iy] - box_lat).max() > 1e-3 or np.abs(lon[ix] - box_lon).max() > 1e-3:
        raise ValueError("Data lat/lon do not match the remap destination grid.")
    with np.errstate(invalid="ignore", divide="ignore"):
        means = [np.bincount(row, weight * values[col], covered.size) / covered
                 for values in (area, depth, land_ice.astype(float))]
    grids = []
    for values in means:
        grid = np.full((lat.size, lon.size), np.nan)
        grid[iy, ix] = np.where(covered > 0, values, np.nan)
        grids.append(grid)
    return grids[0], grids[1], grids[2] > 0


def _binned_box_means(lat, lon, lat_cell, lon_cell, area, depth, land_ice):
    """Box means of the cells whose centres fall in each box (no remap file)."""
    from scipy.spatial import cKDTree

    order = np.argsort(lon)
    iy = np.clip(np.digitize(lat_cell, _box_edges(lat)) - 1, 0, lat.size - 1)
    ix_sorted = np.clip(np.digitize(lon_cell, _box_edges(lon[order])) - 1, 0, lon.size - 1)
    ix = order[ix_sorted]
    flat = iy * lon.size + ix
    count = np.bincount(flat, minlength=lat.size * lon.size).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_area = np.bincount(flat, area, lat.size * lon.size) / count
        mean_depth = np.bincount(flat, depth, lat.size * lon.size) / count
    has_ice = np.bincount(flat, land_ice.astype(float), lat.size * lon.size) > 0
    empty = count == 0
    if empty.any():
        # Boxes narrower than a cell (near the poles) take their nearest cell.
        def xyz(la, lo):
            la, lo = np.radians(la), np.radians(lo)
            return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

        box_lat, box_lon = np.meshgrid(lat, lon, indexing="ij")
        _, nearest = cKDTree(xyz(lat_cell, lon_cell)).query(xyz(box_lat.ravel()[empty], box_lon.ravel()[empty]))
        mean_area[empty] = area[nearest]
        mean_depth[empty] = depth[nearest]
        has_ice[empty] = land_ice[nearest]
    shape = (lat.size, lon.size)
    return mean_area.reshape(shape), mean_depth.reshape(shape), has_ice.reshape(shape)


@lru_cache(maxsize=8)
def _mpas_box_means(mesh_path, map_path, lat_key, lon_key, depth_m):
    """Native cell area, water-column depth (within depth_m) and land-ice flag per box."""
    lat = np.asarray(lat_key, dtype=float)
    lon = np.mod(np.asarray(lon_key, dtype=float), 360.0)
    with xr.open_dataset(mesh_path) as mesh:
        area, depth, land_ice = _mesh_columns(mesh, depth_m)
        if map_path is not None:
            return _remap_box_means(map_path, lat, lon, area, depth, land_ice)
        lat_cell = np.degrees(mesh["latCell"].values)
        lon_cell = np.mod(np.degrees(mesh["lonCell"].values), 360.0)
    return _binned_box_means(lat, lon, lat_cell, lon_cell, area, depth, land_ice)


def convert_mpas_ohc_to_jm2(data, *, depth_m=700.0, mesh_path=None, map_path=None):
    """Convert MPAS-Ocean ``oceanHeatContentSfcTo{depth}m`` to J m-2 like EN4.

    The MPAS diagnostic is cell-integrated (J, i.e. multiplied by the native
    cell area) and uses temperature in kelvin. On a regridded lat/lon field this
    divides by the mean native cell area of each box and removes the kelvin
    offset rho0*cp*273.15*D, where D is the water column within ``depth_m``
    (below the ice base under ice shelves), giving rho0*cp*sum(T dz) with T in
    degC, EN4's definition. Box means use the weights of the remap that made the
    field (``map_path``; by default the archive's map when ``mesh_path`` is also
    the default) or, failing that, the cells centred in each box.

    Boxes containing land ice, and boxes whose value is exactly zero (no ocean
    data), are masked: their offset cannot be matched to the remapped value.
    """
    if mesh_path is None:
        from esp_lab.diagnostics.native_eli import DEFAULT_MPAS_MESH_FILE

        mesh_path = DEFAULT_MPAS_MESH_FILE
        map_path = DEFAULT_OHC_REMAP_FILE if map_path is None else map_path
    area, depth, land_ice = _mpas_box_means(
        str(mesh_path), None if map_path is None else str(map_path),
        tuple(np.asarray(data["lat"].values, dtype=float)),
        tuple(np.asarray(data["lon"].values, dtype=float)), float(depth_m),
    )
    coords = {"lat": data["lat"], "lon": data["lon"]}
    area = xr.DataArray(area, dims=("lat", "lon"), coords=coords)
    offset = xr.DataArray(
        SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY * KELVIN_OFFSET * depth,
        dims=("lat", "lon"), coords=coords,
    )
    valid = xr.DataArray(~land_ice, dims=("lat", "lon"), coords=coords) & (data != 0)
    converted = (data / area - offset).where(valid)
    converted.attrs = dict(data.attrs)
    converted.attrs["units"] = "J m-2"
    converted.attrs["ohc_conversion_version"] = OHC_CONVERSION_VERSION
    return converted


# Caches keyed on the conversions they used read these versions.
convert_ts_to_sst_celsius.conversion_version = SST_FROM_TS_VERSION
convert_mpas_ohc_to_jm2.conversion_version = OHC_CONVERSION_VERSION


def conversion_versions(*converters) -> str:
    """Versions of the versioned conversions among ``converters`` ("" if none)."""
    versions = (getattr(fn, "conversion_version", None) for fn in converters)
    return ",".join(str(version) for version in versions if version)


def with_conversion_versions(identity: dict, *converters) -> dict:
    """``identity`` plus the versions of the corrected conversions a source uses,
    so its caches are rebuilt; other sources keep their identity unchanged."""
    versions = conversion_versions(*converters)
    return {**identity, "unit_conversion": versions} if versions else dict(identity)


__all__ = [
    "cap_sst_at_sea_ice_value",
    "convert_kelvin_to_celsius",
    "convert_mpas_ohc_to_jm2",
    "convert_pa_to_hpa",
    "convert_precip_mps_to_mmday",
    "convert_ts_to_sst_celsius",
    "conversion_versions",
    "with_conversion_versions",
    "no_unit_conversion",
]
