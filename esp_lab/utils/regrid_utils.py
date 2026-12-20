import xarray as xr
import numpy as np
import cf_xarray
import xesmf as xe


def add_grid_bounds(ds):
    """
    Add lat/lon bounds for structured 1D lat-lon grids using cf_xarray.
    Clip latitude bounds to [-90, 90].
    """
    # Only add bounds if they do not exist to avoid conflicting operations
    if 'lon_bounds' not in ds.variables or 'lat_bounds' not in ds.variables:
        ds = ds.cf.add_bounds(['lon', 'lat'])

    if 'lat_bounds' in ds.variables:
        lb = ds['lat_bounds']
        if ((lb < -90) | (lb > 90)).any():
            saveattrs = ds['lat'].attrs
            lb = xr.where(lb > 90, 90, lb)
            lb = xr.where(lb < -90, -90, lb)
            ds['lat_bounds'] = lb
            ds['lat'] = ds['lat'].assign_attrs(saveattrs)

    return ds


def make_latlon_grid(dlat=5.0, dlon=5.0, lon0=0.0, lon1=360.0, lat0=-90.0, lat1=90.0,
                     add_bounds=True, add_mask=True, add_area=True):
    """
    Create a regular structured lat-lon destination grid.
    """
    lat = np.arange(lat0, lat1 + dlat, dlat)
    lon = np.arange(lon0, lon1, dlon)

    ds = xr.Dataset({
        'lat': xr.DataArray(lat, dims='lat'),
        'lon': xr.DataArray(lon, dims='lon')
    })

    ny = ds.sizes['lat']
    nx = ds.sizes['lon']

    if add_mask:
        ds['mask'] = xr.DataArray(
            np.ones((ny, nx)),
            dims=['lat', 'lon'],
            coords={'lat': ds.lat, 'lon': ds.lon}
        )

    if add_area:
        # Spherical cell areas between the cell bounds (clipped at the poles), so
        # the total is the Earth's surface at any resolution and polar cells keep
        # their finite area.
        rEarth = 6378.1  # km
        lat_lower = np.deg2rad(np.maximum(lat - 0.5 * dlat, -90.0))
        lat_upper = np.deg2rad(np.minimum(lat + 0.5 * dlat, 90.0))
        cell_area = rEarth**2 * np.deg2rad(dlon) * (np.sin(lat_upper) - np.sin(lat_lower))
        ds['area'] = xr.DataArray(
            np.broadcast_to(cell_area[:, None], (ny, nx)).copy(),
            dims=['lat', 'lon'],
            coords={'lat': ds.lat, 'lon': ds.lon},
            attrs={'units': 'km2'},
        )

    ds['lat'] = ds['lat'].assign_attrs({'units': 'degrees_north', 'long_name': 'latitude'})
    ds['lon'] = ds['lon'].assign_attrs({'units': 'degrees_east', 'long_name': 'longitude'})

    if add_bounds:
        ds = add_grid_bounds(ds)

    return ds


def is_latlon_grid(ds, lat_name='lat', lon_name='lon'):
    """
    Return True if dataset has 1D structured lat/lon coordinates.
    """
    return (
        lat_name in ds.coords and lon_name in ds.coords
        and ds[lat_name].ndim == 1
        and ds[lon_name].ndim == 1
    )


def _order_latlon(obj, lon_name='lon', lat_name='lat'):
    """Return ``obj`` with longitude in [0, 360) and both coordinates increasing.

    Longitude cell bounds are shifted by the same per-cell offset as their
    centers so they stay aligned through the wrap and the subsequent sort.
    """
    if (obj[lon_name] < 0).any():
        wrapped = obj[lon_name] % 360
        if isinstance(obj, xr.Dataset):
            offset = wrapped - obj[lon_name]
            bound_names = {obj[lon_name].attrs.get('bounds'), f'{lon_name}_bounds', f'{lon_name}_bnds'}
            for name in bound_names:
                if name in obj.variables and lon_name in obj[name].dims:
                    shifted = (obj[name] + offset).transpose(*obj[name].dims)
                    obj = obj.assign({name: obj[name].copy(data=shifted.values)})
        obj = obj.assign_coords({lon_name: (lon_name, wrapped.values, obj[lon_name].attrs)})
    if np.any(np.diff(obj[lat_name].values) <= 0):
        obj = obj.sortby(lat_name)
    if np.any(np.diff(obj[lon_name].values) <= 0):
        obj = obj.sortby(lon_name)
    return obj


def prepare_latlon_ds(ds, lon_name='lon', lat_name='lat', add_bounds_if_missing=True):
    """
    Prepare a structured lat-lon dataset for xESMF:
    - ensure 1D lat/lon
    - sort lat/lon if needed
    - convert lon to [0, 360) if needed
    - add bounds if missing
    """
    if not is_latlon_grid(ds, lat_name=lat_name, lon_name=lon_name):
        raise ValueError("Dataset is not a structured 1D lat-lon grid.")

    out = _order_latlon(ds, lon_name=lon_name, lat_name=lat_name)

    if add_bounds_if_missing:
        if 'lat_bounds' not in out.variables or 'lon_bounds' not in out.variables:
            out = add_grid_bounds(out)

    return out


class _OrderedRegridder:
    """xESMF regridder that orders every input like the grid its weights were built on.

    xESMF applies weights by array position, so data in a different latitude or
    longitude order than the weight grid would be remapped to the wrong places.
    """

    def __init__(self, regridder, source_grid, lon_name='lon', lat_name='lat'):
        self._regridder = regridder
        self._lon_name = lon_name
        self._lat_name = lat_name
        self._source_lat = source_grid[lat_name].values
        self._source_lon = source_grid[lon_name].values

    def __call__(self, data, *args, **kwargs):
        ordered = _order_latlon(data, lon_name=self._lon_name, lat_name=self._lat_name)
        lat = ordered[self._lat_name].values
        lon = ordered[self._lon_name].values
        if (lat.shape != self._source_lat.shape or lon.shape != self._source_lon.shape
                or not np.allclose(lat, self._source_lat)
                or not np.allclose(lon, self._source_lon)):
            raise ValueError("Input lat/lon do not match the grid the regridder was built on.")
        return self._regridder(ordered, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._regridder, name)


def make_regridder(src, dst, method='conservative', periodic=True,
                   reuse_weights=False, filename=None):
    """
    Build an xESMF regridder after preparing structured lat-lon source/destination grids.

    The returned regridder accepts data in its original coordinate order.
    """
    src_ready = prepare_latlon_ds(src)
    dst_ready = prepare_latlon_ds(dst)

    regridder = xe.Regridder(
        src_ready, dst_ready, method,
        periodic=periodic,
        reuse_weights=reuse_weights,
        filename=filename
    )
    return _OrderedRegridder(regridder, src_ready)


