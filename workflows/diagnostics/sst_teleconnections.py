"""Reusable teleconnection diagnostic workflow for SST indices and downstream fields."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as scipy_stats

from esp_lab import cache
from esp_lab.cache import file_signature
from esp_lab.leadtime_prepared_cache import grid_token
from esp_lab import env_paths
from esp_lab.utils.netcdf_utils import atomic_to_netcdf
from esp_lab.utils.filename_utils import resolve_year_span_path, sst_index_filename

DEFAULT_DIAG_ROOT = env_paths.s2d_diag_root()
DEFAULT_OUTPUT_DIR = DEFAULT_DIAG_ROOT / "multimodel" / "leadtime_telec"
DEFAULT_FIGURE_DIR = env_paths.figure_root() / "teleconnections"
DEFAULT_DOWNSTREAM_TARGET_GRIDS = {
    "atmosphere": "latlon_1.0x1.0_periodic-True",
    "land": "1x1deg_cell_centered",
}

SYSTEM_DIR_MAP: dict[str, str] = {
    "E3SM-4DEnVarOcn": "4DEnVarOcn",
    "E3SM-4DEnVarLnd": "4DEnVarLnd",
    "E3SM-FOSIRL": "JRA55_FOSIRL",
    "E3SM-Reanalysis": "Reanalysis",
    "CESM-SMYLE": "CESM-SMYLE",
}

# Other names for a configured system. The BruteForce cases are the
# E3SM-Reanalysis system, so both names resolve to it before any work and
# can never write two results into one folder.
SYSTEM_ALIASES: dict[str, str] = {
    "BruteForce": "E3SM-Reanalysis",
    "E3SM-BruteForce": "E3SM-Reanalysis",
}


def canonical_system(system: str) -> str:
    """Return the configured name for ``system``, resolving aliases."""
    return SYSTEM_ALIASES.get(str(system), str(system))


def canonical_systems(systems: Sequence[str]) -> list[str]:
    """Resolve aliases and drop repeats, keeping the first order seen."""
    resolved: list[str] = []
    for system in systems:
        name = canonical_system(system)
        if name not in resolved:
            resolved.append(name)
    return resolved


def system_telec_path(diag_root: Path, system: str, filename: str) -> Path:
    """Return one system's teleconnection slice, prefixed with its folder name."""
    dir_name = SYSTEM_DIR_MAP.get(system, system)
    return Path(diag_root) / dir_name / "leadtime_telec" / f"{dir_name}_{filename}"


MEMBER_DIMS = ("M", "member", "ensemble")

# Optional "init_years_by_month" lists the initialization months a system
# covers and their start years (None = every configured year); a system
# without it covers every month and year. See system_init_years().
# Notebooks supply their own case table (including sparse Reanalysis Feb/Aug
# start years) via config["e3sm_cases"]; see register_e3sm_cases(). Only the
# regular May/Nov starts are defaults here.
_REANALYSIS_COVERAGE = {5: None, 11: None}

E3SM_CASES: dict[str, dict[str, Any]] = {
    "E3SM-FOSIRL": {
        "case_prefix": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL",
        "cache_tag": "JRA55_FOSIRL",
        "display_name": "E3SMv3-FOSIRL",
        "source_revision": "post_process_v1",
        "color": "black",
        "supports_land": True,
        "init_years_by_month": {5: None, 11: None},
    },
    "E3SM-Reanalysis": {
        "case_prefix": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_BruteForce",
        "cache_tag": "Reanalysis",
        "display_name": "E3SMv3-Reanalysis",
        "source_revision": "post_process_v1",
        "color": "tab:blue",
        "supports_land": True,
        "init_years_by_month": _REANALYSIS_COVERAGE,
    },
    "E3SM-4DEnVarOcn": {
        "case_prefix": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_4DEnVarOcn",
        "cache_tag": "4DEnVarOcn",
        "display_name": "E3SMv3-4DEnVarOcn",
        "source_revision": "post_process_v1",
        "color": "tab:purple",
        "supports_land": True,
        # May starts exist only for 1980-1995.
        "init_years_by_month": {5: range(1980, 1996)},
    },
    "E3SM-4DEnVarLnd": {
        "case_prefix": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_4DEnVarLnd",
        "cache_tag": "4DEnVarLnd",
        "display_name": "E3SMv3-4DEnVarLnd",
        "source_revision": "post_process_v1",
        "color": "tab:green",
        "supports_land": True,
        # May starts exist only for 1980-1989.
        "init_years_by_month": {5: range(1980, 1990)},
    },
}


def register_e3sm_cases(config: Mapping[str, Any]) -> None:
    """Merge the notebook case table ``config["e3sm_cases"]`` into ``E3SM_CASES``.

    Keys given for a system replace the module defaults for that system;
    unspecified keys (e.g. ``color``, ``supports_land``) keep their defaults.
    """
    for system, spec in (config.get("e3sm_cases") or {}).items():
        system = canonical_system(system)
        E3SM_CASES[system] = {**E3SM_CASES.get(system, {}), **spec}


def configured_init_years(config: Mapping[str, Any]) -> list[int]:
    """Every initialization year in ``inputs.initialization_years``."""
    start, end = config.get("inputs", {}).get("initialization_years", (1980, 2011))
    return list(range(int(start), int(end) + 1))


def system_init_years(
    config: Mapping[str, Any], system: str, init_month: int
) -> list[int] | None:
    """Initialization years ``system`` has for ``init_month`` within the configured years.

    Coverage comes from ``init_years_by_month`` in ``config["e3sm_cases"]``
    (falling back to ``E3SM_CASES``); ``config["selection"]["init_years_by_system"]``
    ({system: {month: years}}) overrides both. Returns None when the system has
    no starts for that month in the configured years.
    """
    register_e3sm_cases(config)
    years = configured_init_years(config)
    selection = config.get("selection") or config.get("teleconnection") or {}
    system = canonical_system(system)
    overrides = {
        canonical_system(name): value
        for name, value in (selection.get("init_years_by_system") or {}).items()
    }
    override = overrides.get(system)
    coverage = override if override is not None else E3SM_CASES[system].get("init_years_by_month")
    if coverage is None:
        return years
    if int(init_month) not in coverage:
        return None
    covered = coverage[int(init_month)]
    if covered is None:
        return years
    covered = set(map(int, covered))
    selected = [year for year in years if year in covered]
    return selected or None


def shared_init_years(config: Mapping[str, Any], init_month: int) -> list[int]:
    """Initialization years shared by every selected system covering ``init_month``."""
    selection = config.get("selection") or config.get("teleconnection") or {}
    per_system = [
        set(years) for system in selection.get("systems", [])
        if (years := system_init_years(config, system, init_month)) is not None
    ]
    return sorted(set.intersection(*per_system)) if per_system else []

SST_INDEX_REGIONS: dict[str, list[float]] = {
    "Nino12": [270.0, 280.0, -10.0, 0.0],
    "Nino3": [210.0, 270.0, -5.0, 5.0],
    "Nino3.4": [190.0, 240.0, -5.0, 5.0],
    "Nino4": [160.0, 210.0, -5.0, 5.0],
    "TNA": [305.0, 345.0, 5.0, 25.0],
    "TSA": [330.0, 10.0, -20.0, 0.0],
    "PACWRAMPOOL": [60.0, 170.0, -15.0, 15.0],
    "AtlNino": [340.0, 360.0, -3.0, 3.0],
    "AtlMDR": [280.0, 350.0, 10.0, 20.0],
    "IOD": [50.0, 110.0, -10.0, 10.0],
    "TNI": [160.0, 280.0, -10.0, 10.0],
    "ONI": [190.0, 240.0, -5.0, 5.0],
    "RONI": [190.0, 240.0, -20.0, 20.0],
}

# ELI is produced by the SST-index preprocessing workflow, but it is a
# longitude centroid rather than a rectangular regional-mean SST index.
SUPPORTED_UPSTREAM_INDICES = (*SST_INDEX_REGIONS, "ELI")

DOWNSTREAM_VARIABLES: dict[str, dict[str, Any]] = {
    "TREFHT": {
        "realm": "atm",
        "family": "atmosphere",
        "label": "2-m air temperature",
        "reference": "ERA5",
        "units": "degC",
    },
    "TS": {
        "realm": "atm",
        "family": "atmosphere",
        "label": "surface temperature",
        "reference": "ERA5",
        "units": "degC",
    },
    "PRECT": {
        "realm": "atm",
        "family": "atmosphere",
        "label": "precipitation",
        "reference": "GPCP_v2.3",
        "units": "mm/day",
    },
    "PSL": {
        "realm": "atm",
        "family": "atmosphere",
        "label": "sea-level pressure",
        "reference": "ERA5",
        "units": "hPa",
    },
    "SST": {
        "realm": "ocn",
        "family": "atmosphere",
        "label": "sea-surface temperature",
        "reference": "HadISST1.1",
        "units": "degC",
    },
    "H2OSNO": {
        "realm": "lnd",
        "family": "land",
        "label": "snow water equivalent",
        "reference": "C3S_SWE",
        "units": "mm",
    },
    "TWS": {
        "realm": "lnd",
        "family": "land",
        "label": "total water storage anomaly",
        "reference": "C3S_TWSA",
        "units": "mm",
        "reference_is_anomaly": True,
    },
    "H2OSOI": {
        "realm": "lnd",
        "family": "land",
        "label": "0-1.6 m soil moisture",
        "reference": "CPC_Soil_Moisture_V2",
        "units": "mm",
        "depth_token": "0-1.6m",
    },
}


def teleconnection_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the selection block, accepting transitional section names."""
    sections = [
        (name, config[name])
        for name in ("selection", "teleconnection", "config")
        if config.get(name) is not None
    ]
    if len(sections) > 1 and any(value != sections[0][1] for _, value in sections[1:]):
        names = ", ".join(name for name, _ in sections)
        raise ValueError(f"Conflicting teleconnection configuration sections: {names}")
    resolved = sections[0][1] if sections else None
    if not isinstance(resolved, Mapping):
        raise TypeError("A mapping-valued selection section is required")
    return resolved


def parse_init_years(raw_values: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Extract 4-digit calendar years from initialization values (e.g. '1980050100' or 1980)."""
    flat = np.asarray(raw_values).ravel()
    parsed = []
    for val in flat:
        if hasattr(val, "year"):
            parsed.append(int(val.year))
        else:
            s = str(val).strip()
            # If string is at least 4 digits, first 4 characters are the year
            parsed.append(int(s[:4]))
    return np.asarray(parsed, dtype=int).reshape(np.asarray(raw_values).shape)


def time_year_month(values: Sequence[Any] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return year and month arrays from an array of date/timestamp objects."""
    flat = np.asarray(values).ravel()
    years: list[int] = []
    months: list[int] = []
    for value in flat:
        if hasattr(value, "year") and hasattr(value, "month"):
            years.append(int(value.year))
            months.append(int(value.month))
        else:
            stamp = pd.Timestamp(value)
            years.append(int(stamp.year))
            months.append(int(stamp.month))
    shape = np.asarray(values).shape
    return np.asarray(years, dtype=int).reshape(shape), np.asarray(months, dtype=int).reshape(shape)


def requested_leads(selection: Mapping[str, Any]) -> set[int] | None:
    """Normalize ``leads``; ``all`` and legacy ``None`` mean no filtering."""
    value = selection.get("leads", "all")
    if value is None or (isinstance(value, str) and value.lower() == "all"):
        return None
    if isinstance(value, str):
        raise ValueError("selection.leads must be 'all' or a sequence of stored L values")
    try:
        return set(map(int, value))
    except TypeError as exc:
        raise TypeError("selection.leads must be 'all' or a sequence of stored L values") from exc


def lead_signature(
    valid_time: xr.DataArray, lead: int, init_dim: str = "Y"
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the unique lead-offset years and target calendar months for a given lead."""
    selected = valid_time.sel(L=lead)
    years, months = time_year_month(selected.values)
    init_years = parse_init_years(selected[init_dim].values)
    year_offsets = tuple(sorted(set(int(y) - int(iy) for y, iy in zip(years.ravel(), init_years.ravel()))))
    cal_months = tuple(sorted(set(int(m) for m in months.ravel())))
    return year_offsets, cal_months


def match_leads(
    index_time: xr.DataArray, field_time: xr.DataArray, init_dim: str = "Y"
) -> list[tuple[int, int]]:
    """Map SST index lead coordinates to field lead coordinates by matching target dates."""
    field_by_signature: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for field_lead in field_time.L.values:
        sig = lead_signature(field_time, int(field_lead), init_dim)
        field_by_signature[sig] = int(field_lead)

    pairs: list[tuple[int, int]] = []
    for index_lead in index_time.L.values:
        sig = lead_signature(index_time, int(index_lead), init_dim)
        if sig in field_by_signature:
            pairs.append((int(index_lead), field_by_signature[sig]))
    return pairs


def ensemble_mean(da: xr.DataArray) -> xr.DataArray:
    """Compute ensemble mean over any present member dimension."""
    dims = [d for d in MEMBER_DIMS if d in da.dims]
    return da.mean(dims, skipna=True) if dims else da


def linear_detrend(da: xr.DataArray, dim: str = "sample") -> xr.DataArray:
    """Remove linear trend along dimension."""
    if dim not in da.dims or da.sizes[dim] < 3:
        return da
    x = xr.DataArray(np.arange(da.sizes[dim], dtype=float), dims=dim, coords={dim: da[dim]})
    coef = da.polyfit(dim=dim, deg=1, skipna=True)
    trend = xr.polyval(x, coef.polyfit_coefficients)
    return da - trend


def monthly_anomaly(obs: xr.DataArray, clim_years: tuple[int, int]) -> xr.DataArray:
    """Compute monthly anomalies from observational monthly series using climatology years."""
    is_anomaly = obs.attrs.get("reference_is_anomaly", False)
    if isinstance(is_anomaly, str):
        is_anomaly = is_anomaly.strip().lower() == "true"
    if bool(is_anomaly) or "time" not in obs.dims:
        return obs
    y0, y1 = clim_years
    clim = obs.sel(time=slice(str(y0), str(y1))).groupby("time.month").mean("time", skipna=True)
    return obs.groupby("time.month") - clim


def lead_anomaly(
    fcst: xr.DataArray, valid_time: xr.DataArray, clim_years: tuple[int, int]
) -> xr.DataArray:
    """Remove lead-dependent mean across initialization years within climatology years."""
    if bool(fcst.attrs.get("is_anomaly", False)) or fcst.name == "anomaly":
        return fcst
    y0, y1 = clim_years
    init_dim = "Y" if "Y" in fcst.dims else "year"
    init_years = parse_init_years(fcst[init_dim].values)
    mask = xr.DataArray((init_years >= y0) & (init_years <= y1), dims=init_dim, coords={init_dim: fcst[init_dim]})
    clim = fcst.where(mask).mean(init_dim, skipna=True)
    return fcst - clim


def observed_at_valid_time(obs: xr.DataArray, valid_time_for_lead: xr.DataArray) -> xr.DataArray:
    """Extract 2D observation slices corresponding to the valid dates of a lead DataArray."""
    years, months = time_year_month(valid_time_for_lead.values)
    keys = pd.MultiIndex.from_arrays([obs.time.dt.year.values, obs.time.dt.month.values], names=["year", "month"])
    lookup = {(int(y), int(m)): i for i, (y, m) in enumerate(keys)}
    positions = [lookup.get((int(y), int(m)), -1) for y, m in zip(years.ravel(), months.ravel())]
    pieces = []
    for pos in positions:
        if pos < 0:
            pieces.append(xr.full_like(obs.isel(time=0, drop=True), np.nan))
        else:
            pieces.append(obs.isel(time=pos, drop=True))
    sample = xr.DataArray(np.arange(len(pieces)), dims="sample", name="sample")
    return xr.concat(pieces, dim=sample)


def corr_and_p(
    x: xr.DataArray, y: xr.DataArray, minimum_years: int = 20
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Pairwise Pearson correlation and two-sided p-value along sample dimension."""
    valid = np.isfinite(x) & np.isfinite(y)
    n = valid.sum("sample")
    xv = x.where(valid)
    yv = y.where(valid)
    xa = xv - xv.mean("sample", skipna=True)
    ya = yv - yv.mean("sample", skipna=True)
    denom = np.sqrt((xa ** 2).sum("sample", skipna=True) * (ya ** 2).sum("sample", skipna=True))
    r = xr.where(denom > 0, (xa * ya).sum("sample", skipna=True) / denom, np.nan)
    r = r.clip(-1.0, 1.0).where(n >= minimum_years)
    dof = n - 2
    denom_t = 1.0 - r ** 2
    t = xr.where(
        denom_t > 0,
        r * np.sqrt(dof / denom_t),
        xr.where(np.abs(r) >= 1.0, np.sign(r) * np.inf, np.nan),
    )
    p = xr.apply_ufunc(
        lambda z, df: 2.0 * scipy_stats.t.sf(np.abs(z), df),
        t,
        dof,
        dask="parallelized",
        output_dtypes=[float],
    )
    p = xr.where(np.isinf(t), 0.0, p)
    return r.rename("correlation"), p.rename("pvalue"), n.rename("sample_count")


# Correlation sample thresholds shared by every teleconnection notebook (3b,
# 4c, 5b). One value per variable, set by its observational record: every
# reference covers the 1980-2018 starts except C3S TWSA (GRACE, from 2002).
DEFAULT_MINIMUM_YEARS = 20
MINIMUM_YEARS_BY_VARIABLE = {"TWS": 7}


def minimum_years_for_variable(config: Mapping[str, Any], variable: str) -> int:
    """Return the validated correlation sample threshold for one variable."""
    analysis = config.get("analysis", {})
    overrides = analysis.get("minimum_years_by_variable", MINIMUM_YEARS_BY_VARIABLE)
    if not isinstance(overrides, Mapping):
        raise TypeError("analysis.minimum_years_by_variable must be a mapping")
    value = overrides.get(variable, analysis.get("minimum_years", DEFAULT_MINIMUM_YEARS))
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 3:
        raise ValueError("minimum_years thresholds must be integers of at least 3")
    return int(value)


def lat_name(da: xr.DataArray) -> str:
    """Find latitude coordinate name."""
    for name in ("lat", "latitude"):
        if name in da.coords:
            return name
    raise ValueError("No latitude coordinate found")


def weighted_spatial_metrics(
    model_map: xr.DataArray,
    obs_map: xr.DataArray,
    model_p: xr.DataArray,
    obs_p: xr.DataArray,
    *,
    latitude_bounds: tuple[float, float] = (-80.0, 80.0),
    area_weighted: bool = True,
    sign_agreement_threshold: float = 0.0,
    alpha: float = 0.10,
) -> xr.Dataset:
    """Calculate area-weighted pattern fidelity metrics between model and observed correlation maps."""
    lat = lat_name(model_map)
    lo, hi = latitude_bounds
    domain = (model_map[lat] >= lo) & (model_map[lat] <= hi)
    valid = np.isfinite(model_map) & np.isfinite(obs_map) & domain
    weights = xr.ones_like(model_map)
    if area_weighted:
        weights = np.cos(np.deg2rad(model_map[lat])).broadcast_like(model_map)
    weights = weights.where(valid)

    spatial_dims = [d for d in model_map.dims if d in ("lat", "latitude", "lon", "longitude")]
    wsum = weights.sum(spatial_dims, skipna=True)
    wsum_safe = xr.where(wsum > 0, wsum, np.nan)

    mm = (model_map * weights).sum(spatial_dims, skipna=True) / wsum_safe
    om = (obs_map * weights).sum(spatial_dims, skipna=True) / wsum_safe
    ma, oa = model_map - mm, obs_map - om

    cov = (ma * oa * weights).sum(spatial_dims, skipna=True)
    var_m = (ma ** 2 * weights).sum(spatial_dims, skipna=True)
    var_o = (oa ** 2 * weights).sum(spatial_dims, skipna=True)

    pattern_corr = xr.where(var_m * var_o > 0, cov / np.sqrt(var_m * var_o), np.nan)
    crmse = np.sqrt((((ma - oa) ** 2) * weights).sum(spatial_dims, skipna=True) / wsum_safe)
    slope = xr.where(var_o > 0, cov / var_o, np.nan)
    amplitude_ratio = xr.where(var_o > 0, np.sqrt(var_m / var_o), np.nan)

    active = valid & ((abs(model_map) > sign_agreement_threshold) | (abs(obs_map) > sign_agreement_threshold))
    active_weight = weights.where(active).sum(spatial_dims, skipna=True)
    sign_agree_weight = weights.where(active & (np.sign(model_map) == np.sign(obs_map))).sum(
        spatial_dims, skipna=True
    )
    sign_agreement = xr.where(active_weight > 0, sign_agree_weight / active_weight, np.nan)

    model_sig_fraction = (
        weights.where(valid & (model_p < alpha)).sum(spatial_dims, skipna=True) / wsum_safe
    )
    obs_sig_fraction = (
        weights.where(valid & (obs_p < alpha)).sum(spatial_dims, skipna=True) / wsum_safe
    )
    sig_overlap_fraction = (
        weights.where(valid & (model_p < alpha) & (obs_p < alpha)).sum(spatial_dims, skipna=True)
        / wsum_safe
    )

    return xr.Dataset({
        "pattern_correlation": pattern_corr,
        "centered_rmse": crmse,
        "regression_slope": slope,
        "amplitude_ratio": amplitude_ratio,
        "sign_agreement_fraction": sign_agreement,
        "model_significant_area_fraction": model_sig_fraction,
        "observed_significant_area_fraction": obs_sig_fraction,
        "significant_overlap_area_fraction": sig_overlap_fraction,
    })


def _attrs_match(ds: xr.Dataset, expected: Mapping[str, Any]) -> bool:
    """Every expected attribute must be recorded and equal; missing is a mismatch."""
    return cache.attrs_match(ds.attrs, expected)


def select_cache(
    candidates: Sequence[Path | str],
    *,
    required_vars: Sequence[str] = (),
    expected_attrs: Mapping[str, Any] | None = None,
    description: str = "cache",
    allow_ambiguous: bool = False,
) -> Path:
    """Select a unique matching NetCDF cache file from a list of candidates."""
    expected_attrs = expected_attrs or {}
    valid: list[Path] = []
    rejected: list[tuple[Path, str]] = []
    for raw in sorted(set(map(Path, candidates))):
        path = Path(raw)
        if not path.is_file():
            continue
        try:
            with open_dataset_readonly(path) as ds:
                missing = set(required_vars) - set(ds.variables)
                if missing:
                    rejected.append((path, f"missing variables: {sorted(missing)}"))
                    continue
                if not _attrs_match(ds, expected_attrs):
                    rejected.append((path, "metadata attribute mismatch"))
                    continue
            valid.append(path)
        except Exception as exc:
            rejected.append((path, f"unreadable: {exc}"))

    if not valid:
        detail = "\n".join(f"  - {p}: {why}" for p, why in rejected[-8:])
        raise FileNotFoundError(f"No compatible {description} found.\n{detail}")
    if len(valid) > 1 and not allow_ambiguous:
        raise RuntimeError(
            f"Ambiguous {description}; compatible candidates:\n  - " + "\n  - ".join(map(str, valid))
        )
    return max(valid, key=lambda p: p.stat().st_mtime) if len(valid) > 1 else valid[0]


def upstream_sst_paths(
    system: str,
    init_month: int,
    index_name: str,
    diag_root: Path = DEFAULT_DIAG_ROOT,
    *,
    eli_grid: str = "regridded",
    ensemble_member_count: int = 10,
    monthly_nlead: int = 24,
    years: Sequence[int] = (1980, 2011),
) -> tuple[Path, Path]:
    """Return forecast and observed seasonal upstream-index cache paths.

    The forecast file covering ``years`` is used, preferring an exact span and
    otherwise the narrowest longer one (years are selected downstream).
    """
    case = E3SM_CASES[system]
    base = diag_root / case["cache_tag"] / "sst_index" / "timeseries"
    name_args = (case["cache_tag"], init_month, years, ensemble_member_count, monthly_nlead)
    if index_name == "ELI":
        if eli_grid not in {"regridded", "native"}:
            raise ValueError("inputs.eli_grid must be 'regridded' or 'native'")
        forecast = resolve_year_span_path(base / sst_index_filename(
            *name_args, native=eli_grid == "native", seasonal=True
        ))
        observed = (
            diag_root / "observations" / "sst_index" / "timeseries"
            / "HadISST1.1_sst_ELI_seas.nc"
        )
    else:
        forecast = resolve_year_span_path(base / sst_index_filename(
            *name_args, index=index_name, field="TS", seasonal=True
        ))
        observed = (
            diag_root / "observations" / "sst_index" / "timeseries"
            / f"HadISST1.1_sst_{index_name}SST_seas.nc"
        )
    return forecast, observed


def atmospheric_candidates(
    system: str, init_month: int, variable: str, diag_root: Path = DEFAULT_DIAG_ROOT
) -> tuple[list[Path], list[Path]]:
    """Find candidate files for atmospheric prepared forecasts and observations."""
    tag = E3SM_CASES[system]["cache_tag"]
    realm = DOWNSTREAM_VARIABLES[variable]["realm"]
    roots = [
        diag_root / tag / "prepared_skill" / realm / variable,
        diag_root / tag / "leadtime_acc" / "prepared_skill" / realm / variable,
    ]
    # Prepared files are named <source>_init<MM>_<VARIABLE>_...; match the
    # month as its own token so year digits (e.g. "11" in 1980-2011) never match.
    pattern = f"*_init{init_month:02d}_{variable}_*.nc"
    model = [p for root in roots if root.exists() for p in root.rglob(pattern)]
    obs_roots = [
        diag_root / "observations" / "prepared_skill" / realm / variable,
        diag_root / "observations" / "leadtime_acc" / "prepared_skill" / realm / variable,
    ]
    obs = [p for root in obs_roots for p in root.rglob("*.nc") if root.exists()]
    return model, obs


def land_candidates(
    system: str, init_month: int, variable: str, diag_root: Path = DEFAULT_DIAG_ROOT
) -> tuple[list[Path], list[Path]]:
    """Find candidate files for land prepared forecasts and observations without invalid wildcards."""
    tag = E3SM_CASES[system]["cache_tag"]
    depth = DOWNSTREAM_VARIABLES[variable].get("depth_token", "")
    # Land files are named <source>_init<MM>_<FIELD>[_<depth>]_seasonal_<grid>.nc.
    month_token = f"*_init{init_month:02d}_{variable}_"
    pattern = f"{month_token}*{depth}*.nc" if depth else f"{month_token}*.nc"
    obs_pattern = f"*{depth}*.nc" if depth else "*.nc"

    m_root = diag_root / tag / "leadtime_acc" / "prepared_skill" / "lnd" / variable
    model = list(m_root.glob(pattern)) if m_root.is_dir() else []
    # References share one tree; keep only this variable's reference product.
    ref = DOWNSTREAM_VARIABLES[variable]["reference"]
    o_root = diag_root / "observations" / "leadtime_acc" / "prepared_skill" / "lnd" / variable
    obs = list(o_root.glob(f"{ref}_{obs_pattern}")) if o_root.is_dir() else []
    return model, obs


def downstream_grid_identity(grid: Any, family: str) -> str:
    """Convert a structured grid specification to an upstream cache identifier."""
    if isinstance(grid, str):
        return grid
    if not isinstance(grid, Mapping):
        raise TypeError("A target grid must be a string or a mapping")

    try:
        dlat = float(grid["dlat"])
        dlon = float(grid["dlon"])
        periodic = grid["periodic"]
    except KeyError as exc:
        raise ValueError("A target-grid mapping requires dlat, dlon, and periodic") from exc
    if dlat <= 0 or dlon <= 0:
        raise ValueError("Target-grid dlat and dlon must be positive")
    if not isinstance(periodic, bool):
        raise TypeError("Target-grid periodic must be boolean")

    if family == "atmosphere":
        return f"latlon_{dlat}x{dlon}_periodic-{periodic}"
    return f"{dlat:g}x{dlon:g}deg_cell_centered"


def regrid_config(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Validate and return the optional top-level upstream regridding contract."""
    settings = config.get("regrid")
    if settings is None:
        return None
    if not isinstance(settings, Mapping):
        raise TypeError("regrid must be a mapping")

    required = {"target_dlat", "target_dlon", "method", "periodic"}
    missing = required - set(settings)
    if missing:
        raise ValueError(f"regrid is missing required settings: {sorted(missing)}")
    if float(settings["target_dlat"]) <= 0 or float(settings["target_dlon"]) <= 0:
        raise ValueError("regrid.target_dlat and regrid.target_dlon must be positive")
    if not str(settings["method"]).strip():
        raise ValueError("regrid.method must be a non-empty string")
    if not isinstance(settings["periodic"], bool):
        raise TypeError("regrid.periodic must be boolean")
    return settings


def downstream_regrid_method(config: Mapping[str, Any]) -> str | None:
    """Return the expected method recorded by the upstream prepared cache."""
    settings = regrid_config(config)
    return None if settings is None else str(settings["method"])


def downstream_target_grid(config: Mapping[str, Any], variable: str) -> str:
    """Resolve a variable's input-cache grid, preferring the top-level regrid contract."""
    spec = DOWNSTREAM_VARIABLES[variable]
    regrid = regrid_config(config)
    if regrid is not None:
        return downstream_grid_identity(
            {
                "dlat": regrid["target_dlat"],
                "dlon": regrid["target_dlon"],
                "periodic": regrid["periodic"],
            },
            spec["family"],
        )

    selection = teleconnection_config(config)
    configured = selection.get("target_grids", {})
    if not isinstance(configured, Mapping):
        raise TypeError("selection.target_grids must be a mapping")

    for key in (variable, spec["realm"], spec["family"], "default"):
        if key in configured:
            return downstream_grid_identity(configured[key], spec["family"])

    legacy = selection.get("target_grid")
    if legacy is not None and spec["family"] == "atmosphere":
        return str(legacy)
    return DEFAULT_DOWNSTREAM_TARGET_GRIDS[spec["family"]]


def resolve_downstream_paths(
    system: str,
    init_month: int,
    variable: str,
    *,
    diag_root: Path = DEFAULT_DIAG_ROOT,
    target_grid: str | None = None,
    regrid_method: str | None = None,
    allow_ambiguous: bool = False,
) -> tuple[Path, Path]:
    """Resolve downstream prepared forecast and observation paths."""
    spec = DOWNSTREAM_VARIABLES[variable]
    if target_grid is None:
        target_grid = DEFAULT_DOWNSTREAM_TARGET_GRIDS[spec["family"]]
    method_attrs = {"regridding_method": regrid_method} if regrid_method is not None else {}
    if spec["family"] == "atmosphere":
        model_candidates, obs_candidates = atmospheric_candidates(
            system, init_month, variable, diag_root=diag_root
        )
        model = select_cache(
            model_candidates,
            required_vars=("anomaly", "time"),
            expected_attrs={
                "variable": variable,
                "initialization_month": init_month,
                "target_grid": target_grid,
                **method_attrs,
            },
            description=f"1a {system} {variable} init {init_month:02d} prepared anomaly",
            allow_ambiguous=allow_ambiguous,
        )
        obs = select_cache(
            obs_candidates,
            required_vars=("observation",),
            expected_attrs={"variable": variable, "target_grid": target_grid, **method_attrs},
            description=f"1a {variable} prepared observation",
            allow_ambiguous=allow_ambiguous,
        )
    else:
        if not E3SM_CASES[system].get("supports_land", True):
            raise FileNotFoundError(f"{system} has no prepared land products for {variable}")
        model_candidates, obs_candidates = land_candidates(
            system, init_month, variable, diag_root=diag_root
        )
        model = select_cache(
            model_candidates,
            required_vars=(variable, "time"),
            expected_attrs={
                "field": variable,
                "initialization_month": init_month,
                "horizontal_grid": target_grid,
                **method_attrs,
            },
            description=f"1b {system} {variable} init {init_month:02d} prepared forecast",
            allow_ambiguous=allow_ambiguous,
        )
        obs = select_cache(
            obs_candidates,
            required_vars=(variable,),
            expected_attrs={"field": variable, "horizontal_grid": target_grid, **method_attrs},
            description=f"1b {variable} prepared reference",
            allow_ambiguous=allow_ambiguous,
        )
    return model, obs


def open_dataset_readonly(
    path: Path | str, *, chunks: Mapping[str, int] | str | None = None
) -> xr.Dataset:
    """Open a cache, falling back from NetCDF4 for transient HDF handle failures."""
    open_kwargs = {} if chunks is None else {"chunks": chunks}
    try:
        return xr.open_dataset(path, **open_kwargs)
    except RuntimeError as exc:
        if "HDF error" not in str(exc):
            raise
        try:
            return xr.open_dataset(path, engine="h5netcdf", **open_kwargs)
        except Exception as fallback_exc:
            raise RuntimeError(
                f"Could not open NetCDF cache with netCDF4 or h5netcdf: {path}"
            ) from fallback_exc


def build_teleconnection_inventory(config: Mapping[str, Any]) -> pd.DataFrame:
    """Scan and verify availability of all required upstream products."""
    register_e3sm_cases(config)
    diag_root = Path(config["paths"].get("diag_root", DEFAULT_DIAG_ROOT))
    selection = teleconnection_config(config)
    index_name = selection["upstream_index"]
    allow_ambiguous = config["cache"].get("allow_ambiguous_matches", False)
    raw_vars = selection.get("downstream_variable") or selection.get("downstream_variables", [])
    downstream_vars = [raw_vars] if isinstance(raw_vars, str) else list(raw_vars)
    regrid_method = downstream_regrid_method(config)

    rows: list[dict[str, Any]] = []
    for system in canonical_systems(selection["systems"]):
        for init_month in selection["init_months"]:
            case_years = system_init_years(config, system, init_month)
            if case_years is None:
                for variable in downstream_vars:
                    rows.append({
                        "system": system, "init_month": init_month,
                        "index": index_name, "variable": variable,
                        "index_forecast": None, "index_observed": None,
                        "field_forecast": None, "field_observed": None,
                        "status": "skipped",
                        "detail": f"{system} has no init_month={init_month} starts",
                    })
                continue
            idx_fcst, idx_obs = upstream_sst_paths(
                system,
                init_month,
                index_name,
                diag_root=diag_root,
                eli_grid=str(config.get("inputs", {}).get("eli_grid", "regridded")),
                ensemble_member_count=int(config.get("inputs", {}).get("ensemble_member_count", 10)),
                monthly_nlead=int(config.get("inputs", {}).get("monthly_nlead", 24)),
                years=(case_years[0], case_years[-1]),
            )
            for variable in downstream_vars:
                spec = DOWNSTREAM_VARIABLES[variable]
                target_grid = downstream_target_grid(config, variable)
                # Check if system supports this variable realm
                if spec["family"] == "land" and not E3SM_CASES[system].get("supports_land", True):
                    rows.append({
                        "system": system,
                        "init_month": init_month,
                        "index": index_name,
                        "variable": variable,
                        "index_forecast": str(idx_fcst),
                        "index_observed": str(idx_obs),
                        "field_forecast": None,
                        "field_observed": None,
                        "status": "skipped",
                        "detail": f"{system} does not produce land diagnostics",
                    })
                    continue

                try:
                    fld_fcst, fld_obs = resolve_downstream_paths(
                        system,
                        init_month,
                        variable,
                        diag_root=diag_root,
                        target_grid=target_grid,
                        regrid_method=regrid_method,
                        allow_ambiguous=allow_ambiguous,
                    )
                    status = "ready" if idx_fcst.is_file() and idx_obs.is_file() else "missing"
                    detail = ""
                except Exception as exc:
                    fld_fcst = fld_obs = None
                    status = "missing"
                    detail = str(exc)

                rows.append({
                    "system": system,
                    "init_month": init_month,
                    "index": index_name,
                    "variable": variable,
                    "index_forecast": str(idx_fcst),
                    "index_observed": str(idx_obs),
                    "field_forecast": str(fld_fcst) if fld_fcst else None,
                    "field_observed": str(fld_obs) if fld_obs else None,
                    "status": status,
                    "detail": detail,
                })
    return pd.DataFrame(rows)


def ensure_upstream_products(config: Mapping[str, Any]) -> pd.DataFrame:
    """Validate or prepare the selected SST-index and downstream-field inputs."""
    register_e3sm_cases(config)
    input_settings = config.get("inputs", {})
    if not isinstance(input_settings, Mapping):
        raise TypeError("inputs must be a mapping")
    mode = str(input_settings.get("mode", "require"))
    if mode not in {"auto", "require", "rebuild"}:
        raise ValueError("inputs.mode must be 'auto', 'require', or 'rebuild'")

    inventory = build_teleconnection_inventory(config)
    if mode == "require":
        return inventory

    ready_rows = inventory.query("status != 'skipped'")
    work = ready_rows if mode == "rebuild" else ready_rows.query("status == 'missing'")
    if work.empty:
        return inventory

    from workflows.diagnostics import teleconnection_inputs as preparation

    missing_index_systems = sorted({
        str(row.system)
        for row in work.itertuples()
        if mode == "rebuild"
        or not Path(str(row.index_forecast)).is_file()
    })
    missing_index_observation = mode == "rebuild" or any(
        not Path(str(row.index_observed)).is_file() for row in work.itertuples()
    )
    if missing_index_systems or missing_index_observation:
        if missing_index_systems:
            print("Preparing selected SST-index inputs:", ", ".join(missing_index_systems))
        preparation.ensure_sst_indices(
            config, missing_index_systems,
            include_observation=missing_index_observation,
            force=(mode == "rebuild"),
        )

    downstream_work: dict[str, list[tuple[str, int]]] = {}
    for row in work.itertuples():
        if (
            mode == "rebuild"
            or pd.isna(row.field_forecast)
            or pd.isna(row.field_observed)
        ):
            downstream_work.setdefault(str(row.variable), []).append(
                (str(row.system), int(row.init_month))
            )

    for variable, pairs in downstream_work.items():
        family = DOWNSTREAM_VARIABLES[variable]["family"]
        if family == "atmosphere":
            print(f"Preparing observational {variable} input")
            preparation.prepare_atmospheric_observation(
                config, variable, force=(mode == "rebuild")
            )
            for system, init_month in pairs:
                print(f"Preparing {system} {variable}, init={init_month:02d}")
                preparation.prepare_atmospheric_model(
                    config, system, init_month, variable
                )
        else:
            print(f"Preparing land {variable} inputs")
            preparation.prepare_land_inputs(config, variable, pairs)

    return build_teleconnection_inventory(config)


def _system_year_span(config: Mapping[str, Any], system: str, init_month: int) -> tuple[int, int]:
    case_years = system_init_years(config, system, init_month)
    if case_years is None:
        raise ValueError(f"{system} has no init_month={init_month} starts in the configured years")
    return case_years[0], case_years[-1]


def open_inputs(
    system: str,
    init_month: int,
    variable: str,
    config: Mapping[str, Any],
    *,
    resource_tracker: Any | None = None,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray, list[Path]]:
    """Open and extract forecast & observed SST index and downstream field DataArrays."""
    diag_root = Path(config["paths"].get("diag_root", DEFAULT_DIAG_ROOT))
    selection = teleconnection_config(config)
    index_name = selection["upstream_index"]
    target_grid = downstream_target_grid(config, variable)
    regrid_method = downstream_regrid_method(config)
    allow_ambiguous = config["cache"].get("allow_ambiguous_matches", False)

    idx_fcst_path, idx_obs_path = upstream_sst_paths(
        system,
        init_month,
        index_name,
        diag_root=diag_root,
        eli_grid=str(config.get("inputs", {}).get("eli_grid", "regridded")),
        ensemble_member_count=int(config.get("inputs", {}).get("ensemble_member_count", 10)),
        monthly_nlead=int(config.get("inputs", {}).get("monthly_nlead", 24)),
        years=_system_year_span(config, system, init_month),
    )
    fld_fcst_path, fld_obs_path = resolve_downstream_paths(
        system,
        init_month,
        variable,
        diag_root=diag_root,
        target_grid=target_grid,
        regrid_method=regrid_method,
        allow_ambiguous=allow_ambiguous,
    )

    chunks = config.get("dask", {}).get("chunks")
    datasets = []
    try:
        for path in (idx_fcst_path, idx_obs_path, fld_fcst_path, fld_obs_path):
            dataset = (
                open_dataset_readonly(path)
                if chunks is None
                else open_dataset_readonly(path, chunks=chunks)
            )
            if resource_tracker is not None:
                dataset = resource_tracker.track(dataset)
            datasets.append(dataset)
    except Exception:
        if resource_tracker is None:
            for dataset in reversed(datasets):
                dataset.close()
        raise
    idx_fcst_ds, idx_obs_ds, fld_fcst_ds, fld_obs_ds = datasets

    index_variable = "eli" if index_name == "ELI" else "sst"
    idx_fcst = idx_fcst_ds[index_variable]
    idx_time = idx_fcst_ds["time"]
    idx_obs = idx_obs_ds[index_variable]

    fld_fcst = fld_fcst_ds["anomaly"] if "anomaly" in fld_fcst_ds else fld_fcst_ds[variable]
    fld_time = fld_fcst_ds["time"]
    fld_obs = fld_obs_ds["observation"] if "observation" in fld_obs_ds else fld_obs_ds[variable]

    sources = [idx_fcst_path, idx_obs_path, fld_fcst_path, fld_obs_path]
    return idx_fcst, idx_time, idx_obs, fld_fcst, fld_time, fld_obs, sources


def compute_system_teleconnection(
    system: str,
    init_month: int,
    variable: str,
    config: Mapping[str, Any],
    *,
    resource_tracker: Any | None = None,
) -> xr.Dataset:
    """Compute lead-dependent teleconnection metrics for one (system, init_month, variable) tuple."""
    register_e3sm_cases(config)
    idx_fcst, idx_time, idx_obs, fld_fcst, fld_time, fld_obs, sources = open_inputs(
        system, init_month, variable, config, resource_tracker=resource_tracker
    )
    init_dim = "Y" if "Y" in idx_fcst.dims else "year"

    selection = teleconnection_config(config)
    clim_years = selection["climatology_years"]
    minimum_years = minimum_years_for_variable(config, variable)
    idx_fcst = lead_anomaly(idx_fcst, idx_time, clim_years)
    fld_fcst = lead_anomaly(fld_fcst, fld_time, clim_years)
    idx_obs = monthly_anomaly(idx_obs, clim_years)
    fld_obs = monthly_anomaly(fld_obs, clim_years)

    lead_pairs = match_leads(idx_time, fld_time, init_dim)
    requested_set = requested_leads(selection)
    if requested_set is not None:
        lead_pairs = [(idx_lead, fld_lead) for idx_lead, fld_lead in lead_pairs if idx_lead in requested_set]
    if not lead_pairs:
        raise ValueError(f"No common requested leads for {system}, {variable}, init={init_month}")

    y0, y1 = selection["verification_years"]
    idx_init_years = parse_init_years(idx_fcst[init_dim].values)
    fld_init_years = parse_init_years(fld_fcst[init_dim].values)

    common_years = sorted(list(set(idx_init_years) & set(fld_init_years) & set(range(y0, y1 + 1))))
    # "own" (default): this system's own initialization years; "shared": only
    # the years shared by every selected system covering this month.
    skill_years_mode = str(selection.get("skill_years_mode", "own"))
    if skill_years_mode not in {"own", "shared"}:
        raise ValueError("selection.skill_years_mode must be 'own' or 'shared'")
    if skill_years_mode == "shared":
        common_years = sorted(set(common_years) & set(shared_init_years(config, init_month)))
    if len(common_years) < minimum_years:
        raise ValueError(
            f"Insufficient common verification years ({len(common_years)}) for {system}, {variable}, init={init_month}"
        )

    idx_pos = [i for i, y in enumerate(idx_init_years) if y in common_years]
    fld_pos = [i for i, y in enumerate(fld_init_years) if y in common_years]

    outputs: list[xr.Dataset] = []
    sample = xr.DataArray(np.arange(len(common_years)), dims="sample", name="sample")

    for index_lead, field_lead in lead_pairs:
        idx_t = idx_time.sel(L=index_lead).isel({init_dim: idx_pos})
        fld_t = fld_time.sel(L=field_lead).isel({init_dim: fld_pos})
        iy, im = time_year_month(idx_t.values)
        fy, fm = time_year_month(fld_t.values)
        if not (np.array_equal(iy, fy) and np.array_equal(im, fm)):
            raise ValueError(
                f"SST index L={index_lead} and {variable} L={field_lead} target dates differ for common starts"
            )

        xmod = (
            ensemble_mean(idx_fcst.sel(L=index_lead).isel({init_dim: idx_pos}))
            .rename({init_dim: "sample"})
            .assign_coords(sample=sample)
        )
        ymod = (
            ensemble_mean(fld_fcst.sel(L=field_lead).isel({init_dim: fld_pos}))
            .rename({init_dim: "sample"})
            .assign_coords(sample=sample)
        )
        xobs = observed_at_valid_time(idx_obs, idx_t)
        yobs = observed_at_valid_time(fld_obs, fld_t)

        xmod, ymod = xr.align(xmod, ymod, join="inner")
        xobs, yobs = xr.align(xobs, yobs, join="inner")

        if config["analysis"].get("detrend", True):
            xmod, ymod, xobs, yobs = map(linear_detrend, (xmod, ymod, xobs, yobs))

        model_r, model_p, model_n = corr_and_p(xmod, ymod, minimum_years=minimum_years)
        obs_r, obs_p, obs_n = corr_and_p(xobs, yobs, minimum_years=minimum_years)
        model_r, obs_r = xr.align(model_r, obs_r, join="exact")

        metrics = weighted_spatial_metrics(
            model_r,
            obs_r,
            model_p,
            obs_p,
            latitude_bounds=config["analysis"].get("latitude_bounds", (-80.0, 80.0)),
            area_weighted=config["analysis"].get("area_weighted", True),
            sign_agreement_threshold=config["analysis"].get("sign_agreement_threshold", 0.0),
            alpha=config["analysis"].get("alpha", 0.10),
        )

        ds = xr.Dataset({
            "model_correlation": model_r,
            "model_pvalue": model_p,
            "observed_correlation": obs_r,
            "observed_pvalue": obs_p,
            "model_sample_count": model_n,
            "observed_sample_count": obs_n,
            "minimum_sample_threshold": xr.DataArray(minimum_years),
            **{name: da for name, da in metrics.data_vars.items()},
            "downstream_lead": xr.DataArray(int(field_lead)),
        }).expand_dims(L=[int(index_lead)])
        outputs.append(ds)

    result = xr.concat(outputs, dim="L").expand_dims(
        init_month=[init_month], system=[system], variable=[variable]
    )
    result.attrs["source_files"] = json.dumps([str(p) for p in sources])
    return result


TELECONNECTION_SCHEMA = "teleconnection_metrics_v2"
SOURCE_COLUMNS = ("index_forecast", "index_observed", "field_forecast", "field_observed")


def system_source_paths(inventory: pd.DataFrame | None, system: str) -> list[str]:
    """Input files read for ``system``'s ready inventory rows."""
    if inventory is None or inventory.empty or "system" not in inventory.columns:
        return []
    rows = inventory[inventory["system"].map(canonical_system) == canonical_system(system)]
    if "status" in rows.columns:
        rows = rows[rows["status"] == "ready"]
    paths: list[str] = []
    for column in SOURCE_COLUMNS:
        if column in rows.columns:
            paths.extend(str(value) for value in rows[column].dropna() if str(value))
    return paths


def system_fingerprint(
    config: Mapping[str, Any],
    inventory: pd.DataFrame | None,
    system: str,
    *,
    schema: str = TELECONNECTION_SCHEMA,
) -> str:
    """Fingerprint of one system's saved teleconnection result.

    It covers the shared settings, this system's start years and case
    identity, and the size and modification time of the files the system
    reads. The other systems in the request do not enter it, so adding or
    changing one system leaves the others' saved results valid.
    """
    system = canonical_system(system)
    selection = dict(teleconnection_config(config))
    selection.pop("systems", None)
    selection.pop("init_years_by_system", None)  # resolved into init_years below
    case = E3SM_CASES.get(system, {})
    payload = {
        "schema": schema,
        "system": system,
        "selection": selection,
        "analysis": config.get("analysis", {}),
        "regrid": config.get("regrid"),
        "init_years": {
            int(month): system_init_years(config, system, month)
            for month in selection.get("init_months", [])
        } if system in E3SM_CASES else None,
        "case": {key: case.get(key) for key in ("case_prefix", "cache_tag", "source_revision")},
        "sources": file_signature(system_source_paths(inventory, system)),
    }
    return cache.fingerprint(payload)


def result_systems(config: Mapping[str, Any], inventory: pd.DataFrame | None) -> list[str]:
    """Systems with a saved result: those with at least one non-skipped inventory row."""
    if inventory is not None and not inventory.empty and "system" in inventory.columns:
        rows = inventory.query("status != 'skipped'") if "status" in inventory.columns else inventory
        return canonical_systems([str(s) for s in rows["system"].unique()])
    return canonical_systems([str(s) for s in teleconnection_config(config).get("systems", [])])


def stale_systems(
    config: Mapping[str, Any],
    inventory: pd.DataFrame | None,
    *,
    filename: str,
    schema: str,
) -> list[str]:
    """Systems whose saved result is missing, outdated or set to be rebuilt."""
    diag_root = Path(config["paths"].get("diag_root", DEFAULT_DIAG_ROOT))
    systems = result_systems(config, inventory)
    if cache.cache_mode(config.get("cache", {}).get("mode", "auto")) == "rebuild":
        return systems
    return [
        system for system in systems
        if not cache.is_current(
            system_telec_path(diag_root, system, filename),
            schema=schema,
            fingerprint=system_fingerprint(config, inventory, system, schema=schema),
        )
    ]


def ensure_system_results(
    config: Mapping[str, Any],
    inventory: pd.DataFrame,
    *,
    filename: str,
    schema: str,
    compute_row: Any,
    attrs: Mapping[str, Any],
    combined_path: Path | None = None,
    chunks: Mapping[str, int] | str | None = None,
    resource_tracker: Any | None = None,
) -> tuple[xr.Dataset, Path, str]:
    """Load each system's current saved result and compute only the others.

    Every system keeps its own file, ``<diag_root>/<folder>/leadtime_telec/
    <folder>_<filename>``, stamped with that system's fingerprint. A file is
    reused only when its schema and fingerprint match; ``cache.mode`` set to
    ``rebuild`` recomputes every system, and ``require`` raises instead of
    computing. ``compute_row`` is called with each ready inventory row of a
    system to recompute. Returns the combined dataset, the first system's
    file and ``loaded`` (nothing computed), ``updated`` (some systems
    computed) or ``computed`` (all systems computed).
    """
    diag_root = Path(config["paths"].get("diag_root", DEFAULT_DIAG_ROOT))
    mode = cache.cache_mode(config.get("cache", {}).get("mode", "auto"))
    systems = result_systems(config, inventory)
    if not systems:
        raise RuntimeError("No system in the inventory has teleconnection inputs.")

    fingerprints = {
        system: system_fingerprint(config, inventory, system, schema=schema)
        for system in systems
    }
    paths = {system: system_telec_path(diag_root, system, filename) for system in systems}
    results: dict[str, xr.Dataset] = {}
    stale: list[str] = []
    for system in systems:
        dataset = None
        if mode != "rebuild":
            dataset = cache.open_if_current(
                paths[system], schema=schema, fingerprint=fingerprints[system],
                chunks=chunks, opener=open_dataset_readonly,
            )
        if dataset is None:
            stale.append(system)
        else:
            results[system] = (
                resource_tracker.track(dataset) if resource_tracker is not None else dataset
            )

    if stale and mode == "require":
        for dataset in results.values():
            dataset.close()
        listing = "\n  - ".join(str(paths[system]) for system in stale)
        raise FileNotFoundError(
            "Required teleconnection results are missing or were built with "
            f"different settings or inputs:\n  - {listing}"
        )

    for system in stale:
        rows = inventory[
            (inventory["system"].map(canonical_system) == system)
            & (inventory["status"] == "ready")
        ]
        parts = [compute_row(row) for row in rows.itertuples()]
        if not parts:
            raise RuntimeError(f"No ready teleconnection inputs for {system}.")
        result = assemble_teleconnection_dataset(parts).compute()
        result.attrs = {
            **dict(attrs),
            "source_inventory_json": json.dumps(
                file_signature(system_source_paths(inventory, system)), sort_keys=True
            ),
        }
        cache.write_result(
            result, paths[system], schema=schema, fingerprint=fingerprints[system]
        )
        print(f"Saved {system} teleconnection result: {paths[system]}")
        results[system] = result

    ordered = [results[system] for system in systems]
    metrics_ds = assemble_teleconnection_dataset(ordered) if len(ordered) > 1 else ordered[0]
    metrics_ds.attrs = {
        **dict(attrs),
        cache.SCHEMA_ATTR: schema,
        cache.FINGERPRINT_ATTR: cache.fingerprint(fingerprints),
        "system_fingerprints_json": json.dumps(fingerprints, sort_keys=True),
    }

    # A combined copy is written only for an explicit non-production output
    # folder (tests, batch scripts); production reads the per-system files.
    if stale and combined_path is not None and "multimodel" not in str(combined_path.parent):
        atomic_to_netcdf(metrics_ds, combined_path)

    status = "loaded" if not stale else ("computed" if len(stale) == len(systems) else "updated")
    return metrics_ds, paths[systems[0]], status


def standardize_spatial_grid(
    ds: xr.Dataset,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> xr.Dataset:
    """Align 2D spatial fields in a teleconnection dataset to a common target grid."""
    if "lat" not in ds.dims or "lon" not in ds.dims:
        return ds
    if np.array_equal(ds.lat.values, target_lat) and np.array_equal(ds.lon.values, target_lon):
        return ds

    spatial_vars = [k for k, v in ds.data_vars.items() if "lat" in v.dims and "lon" in v.dims]
    non_spatial_vars = [k for k, v in ds.data_vars.items() if k not in spatial_vars]
    new_vars = {k: ds[k] for k in non_spatial_vars}

    cur_lon = ds.lon.values
    cur_lat = ds.lat.values
    padded_ds = ds[spatial_vars]

    if cur_lon.min() > target_lon.min() or cur_lon.max() < target_lon.max():
        left_pad = padded_ds.isel(lon=[-1]).assign_coords(lon=[cur_lon[-1] - 360.0])
        right_pad = padded_ds.isel(lon=[0]).assign_coords(lon=[cur_lon[0] + 360.0])
        padded_ds = xr.concat([left_pad, padded_ds, right_pad], dim="lon")
    if cur_lat.min() > target_lat.min() or cur_lat.max() < target_lat.max():
        s_pad = padded_ds.isel(lat=[0]).assign_coords(lat=[target_lat.min()])
        n_pad = padded_ds.isel(lat=[-1]).assign_coords(lat=[target_lat.max()])
        padded_ds = xr.concat([s_pad, padded_ds, n_pad], dim="lat")

    interp_spatial = padded_ds.interp(lat=target_lat, lon=target_lon, method="linear")
    for k in spatial_vars:
        new_vars[k] = interp_spatial[k]

    return xr.Dataset(new_vars, attrs=ds.attrs)


def assemble_teleconnection_dataset(
    parts: Sequence[xr.Dataset],
    target_lat: np.ndarray | None = None,
    target_lon: np.ndarray | None = None,
) -> xr.Dataset:
    """Assemble individual teleconnection metric parts across systems, months, and variables.
    
    Standardizes spatial grids across atmospheric and land variables, reindexes each part
    to the global union of leads, and combines across systems, init_months, and variables.
    """
    if not parts:
        raise RuntimeError("No teleconnection datasets were computed from inventory.")

    if target_lat is None or target_lon is None:
        for p in parts:
            if "lat" in p.dims and "lon" in p.dims:
                target_lat = p.lat.values
                target_lon = p.lon.values
                break
    if target_lat is None or target_lon is None:
        target_lat = np.linspace(-90.0, 90.0, 181)
        target_lon = np.linspace(0.0, 359.0, 360)

    all_leads = sorted(list(set(int(l) for p in parts for l in p.L.values)))

    aligned_parts = [
        standardize_spatial_grid(p, target_lat, target_lon).reindex(L=all_leads)
        for p in parts
    ]
    return xr.combine_by_coords(aligned_parts, combine_attrs="drop_conflicts")


def ensure_teleconnection_dataset(
    config: Mapping[str, Any],
    inventory: pd.DataFrame | None = None,
    *,
    resource_tracker: Any | None = None,
) -> tuple[xr.Dataset, Path, str]:
    """Load or compute teleconnection metrics, one saved result per system."""
    register_e3sm_cases(config)
    if inventory is None:
        inventory = build_teleconnection_inventory(config)

    missing = (
        inventory.query("status == 'missing'")
        if "status" in inventory.columns
        else pd.DataFrame()
    )
    if not missing.empty:
        raise FileNotFoundError(
            "Required upstream products are missing. Please verify preparation workflows:\n"
            + missing.to_string(index=False)
        )

    index_name = teleconnection_config(config)["upstream_index"]
    combined_path = teleconnection_cache_path(config, inventory)

    def compute_row(row: Any) -> xr.Dataset:
        print(f"Computing {row.system} init={row.init_month:02d} {index_name} -> {row.variable}")
        return compute_system_teleconnection(
            row.system, row.init_month, row.variable, config,
            resource_tracker=resource_tracker,
        )

    return ensure_system_results(
        config,
        inventory,
        filename=combined_path.name,
        schema=TELECONNECTION_SCHEMA,
        compute_row=compute_row,
        attrs={
            "upstream_index": index_name,
            "forecast_definition": "correlation across initialization years using ensemble-mean upstream index and ensemble-mean downstream field",
            "observed_definition": "correlation across matching target dates using observed upstream index and observed downstream anomaly",
            "season_definition": "centered three-month means inherited from upstream caches",
            "pvalue_note": "classical Pearson t test; no field-significance or autocorrelation correction",
        },
        combined_path=combined_path,
        chunks=config.get("dask", {}).get("chunks"),
        resource_tracker=resource_tracker,
    )


def stale_teleconnection_systems(
    config: Mapping[str, Any], inventory: pd.DataFrame
) -> list[str]:
    """Systems ``ensure_teleconnection_dataset`` would compute rather than load."""
    register_e3sm_cases(config)
    return stale_systems(
        config, inventory,
        filename=teleconnection_cache_path(config, inventory).name,
        schema=TELECONNECTION_SCHEMA,
    )


def output_grid_token(config: Mapping[str, Any], variables: Sequence[str]) -> str:
    """Readable resolution tag (e.g. ``1x1deg``) for teleconnection output names.

    Joins distinct grids with ``-`` when several downstream variables are
    combined on different grids; empty when no known variable is given.
    """
    tokens = sorted({
        grid_token(downstream_target_grid(config, variable))
        for variable in variables if variable in DOWNSTREAM_VARIABLES
    })
    return "-".join(tokens)


def teleconnection_cache_path(
    config: Mapping[str, Any], inventory: pd.DataFrame
) -> Path:
    """Return the combined result path; its name is shared by the per-system files.

    Each system's saved result is ``<diag_root>/<folder>/leadtime_telec/
    <folder>_<name>``; see ``stale_teleconnection_systems`` to check them.
    """
    register_e3sm_cases(config)
    selection = teleconnection_config(config)
    index_name = str(selection["upstream_index"]).replace(".", "").strip()
    raw_var = selection.get("downstream_variable")
    if not raw_var:
        raw_vars = selection.get("downstream_variables", [])
        if isinstance(raw_vars, str):
            raw_var = raw_vars
        elif isinstance(raw_vars, (list, tuple)) and len(raw_vars) == 1:
            raw_var = raw_vars[0]
    if not raw_var and inventory is not None and "variable" in inventory.columns and not inventory.empty:
        unique_vars = inventory["variable"].dropna().unique()
        if len(unique_vars) == 1:
            raw_var = unique_vars[0]
    variable = str(raw_var).upper().strip() if raw_var else "ALL"

    years = selection.get("verification_years")
    if years is not None:
        year_start, year_end = int(years[0]), int(years[1])
        year_suffix = f"_verify{year_start}_{year_end}"
    else:
        year_suffix = "_verify1981_2011"

    if variable != "ALL":
        grid_variables = [variable]
    elif inventory is not None and "variable" in inventory.columns:
        grid_variables = [str(v).upper() for v in inventory["variable"].dropna().unique()]
    else:
        grid_variables = []
    grid_tag = output_grid_token(config, grid_variables)
    grid_suffix = f"_{grid_tag}" if grid_tag else ""

    output_dir = Path(config["paths"].get("output_dir", DEFAULT_OUTPUT_DIR))
    path = output_dir / f"teleconnection_{index_name}_{variable}{year_suffix}{grid_suffix}.nc"
    return path
