"""Lead-time ACC skill utilities for E3SM land variables.

This module supports ``jupyter/1a_lnd_leadtime_acc_skill_map.ipynb``
using the execution and cache contracts established by the atmospheric workflow.
It deliberately leaves the observational product configurable: snow water
equivalent, total water storage, and soil moisture generally require different
reference products and masks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import xarray as xr

from . import data_access_e3sm, stats
from .leadtime_skill_cache import canonical_json, provenance_digest
from .leadtime_prepared_cache import cache_status
from .utils import calendar_utils


_LAND_SKILL_CACHE_SCHEMA_VERSION = "1"
LAND_SKILL_REQUIRED_VARIABLES = (
    "corr",
    "pval",
    "sample_count",
    "valid_sample_count",
    "target_year_start",
    "target_year_end",
)


@dataclass(frozen=True)
class LandVariableSpec:
    """Metadata and dimensional requirements for a supported land field."""

    field: str
    long_name: str
    plot_name: str
    units: str
    vertical_dim: str | None = None


LAND_VARIABLES: Mapping[str, LandVariableSpec] = {
    "H2OSNO": LandVariableSpec(
        "H2OSNO", "snow water equivalent", "Snow water equivalent", "mm"
    ),
    "TWS": LandVariableSpec(
        "TWS", "total water storage", "Total water storage", "mm"
    ),
    "H2OSOI": LandVariableSpec(
        "H2OSOI",
        "volumetric soil water",
        "Soil moisture",
        "mm3/mm3",
        vertical_dim="levgrnd",
    ),
}


def land_depth_token(
    field: str,
    depth_range_m: tuple[float, float] | None = None,
) -> str:
    """Return a readable filename token for a land-field depth treatment."""
    if field.upper() != "H2OSOI":
        return ""
    if depth_range_m is None or len(depth_range_m) != 2:
        raise ValueError("H2OSOI requires depth_range_m=(top, bottom)")
    top, bottom = map(float, depth_range_m)
    if top < 0 or bottom <= top:
        raise ValueError("depth_range_m must satisfy 0 <= top < bottom")
    return f"depth{top:g}-{bottom:g}m_integrated_mm"


def staged_land_input_path(
    root,
    source: str,
    field: str,
    grid_tag: str,
    *,
    init_month: int | None = None,
    depth_range_m: tuple[float, float] | None = None,
):
    """Construct one analysis-ready staged land-input path.

    Files sit under ``<root>/<source>/leadtime_acc/prepared_skill/lnd/<FIELD>/``,
    matching the atm/ocn prepared-skill layout.
    """
    from .paths import leadtime_acc_dir

    field = field.upper()
    source_token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(source)).strip("_")
    if not source_token:
        raise ValueError("source must contain a filename-safe character")
    depth = land_depth_token(field, depth_range_m)
    parts = [source_token]
    if init_month is not None:
        if not 1 <= int(init_month) <= 12:
            raise ValueError("init_month must be between 1 and 12")
        parts.append(f"init{int(init_month):02d}")
    parts.append(field)
    if depth:
        parts.append(depth)
    grid_token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(grid_tag)).strip("_")
    if not grid_token:
        raise ValueError("grid_tag must contain a filename-safe character")
    parts.extend(("seasonal", grid_token))
    directory = leadtime_acc_dir(
        source_token, "prepared_skill", "lnd", field, root=root
    )
    return directory / ("_".join(parts) + ".nc")


def reference_land_input_path(
    root,
    product: str,
    field: str,
    grid_tag: str,
    *,
    depth_range_m: tuple[float, float] | None = None,
):
    """Construct the analysis-ready path of one land reference (observation) input.

    References sit with the other realms' prepared observations under
    ``<root>/observations/leadtime_acc/prepared_skill/lnd/<FIELD>/``; the
    product-prefixed filename matches :func:`staged_land_input_path`.
    """
    from .paths import leadtime_acc_dir

    filename = staged_land_input_path(
        root, product, field, grid_tag, depth_range_m=depth_range_m
    ).name
    directory = leadtime_acc_dir(
        "observations", "prepared_skill", "lnd", field.upper(), root=root
    )
    return directory / filename


def normalized_target_years(target_years_by_lead: Mapping) -> dict[int, list[int]]:
    """Normalize lead-dependent verification cohorts for stable provenance."""
    normalized = {
        int(lead): [int(year) for year in years]
        for lead, years in target_years_by_lead.items()
    }
    if not normalized or any(not years for years in normalized.values()):
        raise ValueError("each lead must have at least one target year")
    return dict(sorted(normalized.items()))


def land_cohort_token(target_years_by_lead: Mapping) -> str:
    """Return a fixed, readable token for lead-dependent cohorts.

    The exact per-lead years are recorded in the skill file's attributes
    (``target_years_digest``) and checked on reuse, so they are not encoded
    in the filename.
    """
    cohorts = normalized_target_years(target_years_by_lead)
    all_years = [year for years in cohorts.values() for year in years]
    sample_counts = {len(years) for years in cohorts.values()}
    count_token = (
        f"n{next(iter(sample_counts))}perlead"
        if len(sample_counts) == 1
        else f"n{min(sample_counts)}-{max(sample_counts)}perlead"
    )
    year_token = f"y{min(all_years)}-{max(all_years)}_{count_token}"
    lead_token = f"l{min(cohorts)}-{max(cohorts)}_nl{len(cohorts)}"
    return f"{year_token}_{lead_token}"


def expected_land_skill_attrs(
    *,
    field: str,
    init_month: int,
    climatology_years: tuple[int, int],
    initialization_years: tuple[int, int],
    ensemble_members: Sequence[str],
    target_years_by_lead: Mapping,
    reference_product: str,
    reference_data_identity: str,
    model_data_identity: str,
    target_grid: str,
    detrend: bool,
    evaluation_protocol: str,
    depth_range_m: tuple[float, float] | None = None,
) -> dict[str, str | int]:
    """Build complete expected metadata for a land ACC skill cache."""
    cohorts = normalized_target_years(target_years_by_lead)
    clim_start, clim_end = map(int, climatology_years)
    depth = land_depth_token(field, depth_range_m)
    return {
        "land_skill_cache_schema": _LAND_SKILL_CACHE_SCHEMA_VERSION,
        "cache_kind": "land_leadtime_acc_skill",
        "field": field.upper(),
        "initialization_month": int(init_month),
        "initialization_years": f"{int(initialization_years[0])}-{int(initialization_years[1])}",
        "climatology": f"{clim_start}-{clim_end}",
        "detrend": str(bool(detrend)).lower(),
        "ensemble_members": ",".join(map(str, ensemble_members)),
        "ensemble_member_count": len(ensemble_members),
        "reference_product": reference_product,
        "reference_data_identity": reference_data_identity,
        "model_data_identity": model_data_identity,
        "target_grid": target_grid,
        "evaluation_protocol": evaluation_protocol,
        "depth_treatment": depth or "not_applicable",
        "target_years_by_lead": canonical_json(cohorts),
        "target_years_digest": provenance_digest(cohorts, length=32),
        "model_climatology_sample_count_by_lead": ",".join(
            f"{lead}:{sum(clim_start <= year <= clim_end for year in years)}"
            for lead, years in cohorts.items()
        ),
    }


def validate_land_skill_dataset(
    skill: xr.Dataset,
    expected_attrs: Mapping,
    target_years_by_lead: Mapping,
) -> None:
    """Validate land-skill metadata, variables, leads, and sample cohorts."""
    missing = [name for name in LAND_SKILL_REQUIRED_VARIABLES if name not in skill]
    if missing:
        raise ValueError(f"cached skill is missing variables: {missing}")
    cohorts = normalized_target_years(target_years_by_lead)
    expected_leads = list(cohorts)
    actual_leads = list(map(int, skill.L.values))
    if actual_leads != expected_leads:
        raise ValueError(f"cached leads {actual_leads} != expected {expected_leads}")
    mismatches = {
        key: (skill.attrs.get(key), value)
        for key, value in expected_attrs.items()
        if skill.attrs.get(key) != value
    }
    if mismatches:
        raise ValueError(f"cached metadata mismatch: {mismatches}")
    for lead, years in cohorts.items():
        expected = (len(years), min(years), max(years))
        actual = (
            int(skill.sample_count.sel(L=lead)),
            int(skill.target_year_start.sel(L=lead)),
            int(skill.target_year_end.sel(L=lead)),
        )
        if actual != expected:
            raise ValueError(
                f"cached cohort mismatch for init={expected_attrs['initialization_month']}, "
                f"lead={lead}: {actual} != {expected}"
            )


def land_skill_cache_status(path, expected_attrs: Mapping, target_years_by_lead: Mapping):
    """Return compatibility status for one saved land ACC skill product."""
    compatible, reason = cache_status(
        path,
        expected_attrs=expected_attrs,
        required_variables=LAND_SKILL_REQUIRED_VARIABLES,
    )
    if not compatible:
        return compatible, reason
    try:
        with xr.open_dataset(path) as dataset:
            validate_land_skill_dataset(dataset, expected_attrs, target_years_by_lead)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return False, str(exc)
    return True, "compatible"


def elm_soil_layer_bounds(depths: xr.DataArray) -> xr.DataArray:
    """Return ELM layer interfaces after verifying native ``levgrnd`` centers.

    ELM uses an exponentially stretched vertical soil grid. The archived
    H2OSOI files contain layer centers but not bounds, so bounds may only be
    reconstructed safely when the coordinates match that documented grid.
    Unknown grids are rejected instead of being treated as ELM implicitly.
    """
    if depths.ndim != 1:
        raise ValueError("soil depth coordinates must be one-dimensional")
    if depths.size == 0:
        raise ValueError("soil depth coordinates must not be empty")
    values = np.asarray(depths, dtype=float)
    layer_number = np.arange(1, values.size + 1, dtype=float)
    expected_centers = 0.025 * (np.exp(0.5 * (layer_number - 0.5)) - 1.0)
    if not np.allclose(values, expected_centers, rtol=2.0e-5, atol=1.0e-7):
        raise ValueError(
            "levgrnd does not match the native ELM soil grid; provide explicit "
            "soil_layer_bounds_m"
        )
    interfaces = 0.025 * (np.exp(0.5 * np.arange(values.size + 1)) - 1.0)
    return xr.DataArray(
        np.column_stack([interfaces[:-1], interfaces[1:]]),
        dims=(depths.dims[0], "bounds"),
        coords={depths.dims[0]: depths, "bounds": [0, 1]},
        attrs={"units": "m", "source": "reconstructed native ELM grid"},
    )


def _standardize_layer_bounds(
    bounds: xr.DataArray | np.ndarray | Sequence[float],
    depths: xr.DataArray,
    vertical_dim: str,
) -> xr.DataArray:
    values = np.asarray(bounds, dtype=float)
    nlevels = depths.size
    if values.shape == (nlevels + 1,):
        values = np.column_stack([values[:-1], values[1:]])
    if values.shape != (nlevels, 2):
        raise ValueError(
            f"layer bounds must have shape ({nlevels}, 2) or ({nlevels + 1},), "
            f"got {values.shape}"
        )
    if not np.all(np.isfinite(values)) or np.any(values[:, 1] <= values[:, 0]):
        raise ValueError("layer bounds must be finite and have bottom > top")
    if np.any(values[1:, 0] < values[:-1, 1] - 1.0e-10):
        raise ValueError("soil layers must not overlap")
    return xr.DataArray(
        values,
        dims=(vertical_dim, "bounds"),
        coords={vertical_dim: depths, "bounds": [0, 1]},
        attrs={"units": "m"},
    )


def depth_weighted_soil_moisture(
    da: xr.DataArray,
    depth_range_m: tuple[float, float],
    *,
    vertical_dim: str = "levgrnd",
    layer_bounds_m: xr.DataArray | np.ndarray | Sequence[float] | None = None,
    min_coverage_fraction: float = 0.999,
) -> xr.DataArray:
    """Average volumetric soil moisture over a physical depth interval.

    Each layer is weighted by its geometric overlap with ``depth_range_m``.
    Missing layers are excluded locally and output is masked wherever their
    combined thickness covers less than ``min_coverage_fraction`` of the target
    interval.
    """
    if vertical_dim not in da.dims:
        raise ValueError(f"soil moisture must contain {vertical_dim!r}")
    if len(depth_range_m) != 2:
        raise ValueError("depth_range_m must contain (top_m, bottom_m)")
    top, bottom = map(float, depth_range_m)
    if not np.isfinite([top, bottom]).all() or top < 0 or bottom <= top:
        raise ValueError("depth_range_m must satisfy 0 <= top < bottom")
    if not 0 < min_coverage_fraction <= 1:
        raise ValueError("min_coverage_fraction must be in (0, 1]")

    depths = da[vertical_dim]
    if layer_bounds_m is None:
        if vertical_dim != "levgrnd":
            raise ValueError("non-ELM vertical grids require explicit layer_bounds_m")
        bounds = elm_soil_layer_bounds(depths)
    else:
        bounds = _standardize_layer_bounds(layer_bounds_m, depths, vertical_dim)

    overlap = np.maximum(
        0.0,
        np.minimum(bounds.isel(bounds=1), bottom)
        - np.maximum(bounds.isel(bounds=0), top),
    )
    requested_thickness = bottom - top
    geometric_coverage = float(overlap.sum()) / requested_thickness
    if geometric_coverage < min_coverage_fraction:
        raise ValueError(
            f"soil layers cover only {geometric_coverage:.3f} of requested "
            f"{top:g}-{bottom:g} m interval"
        )

    valid_overlap = overlap.where(da.notnull())
    covered_thickness = valid_overlap.sum(vertical_dim)
    safe_covered_thickness = covered_thickness.where(covered_thickness > 0)
    out = (da * overlap).sum(vertical_dim, skipna=True) / safe_covered_thickness
    coverage_fraction = covered_thickness / requested_thickness
    out = out.where(coverage_fraction >= min_coverage_fraction)
    out.attrs = dict(da.attrs)
    out.attrs.update(
        {
            "depth_top_m": top,
            "depth_bottom_m": bottom,
            "vertical_aggregation": "layer-overlap thickness-weighted mean",
            "minimum_vertical_coverage_fraction": min_coverage_fraction,
        }
    )
    out.name = da.name
    return out


def depth_integrated_soil_water_mm(
    da: xr.DataArray,
    depth_range_m: tuple[float, float],
    *,
    vertical_dim: str = "levgrnd",
    layer_bounds_m: xr.DataArray | np.ndarray | Sequence[float] | None = None,
    min_coverage_fraction: float = 0.999,
) -> xr.DataArray:
    """Integrate volumetric soil moisture into water-height equivalent (mm)."""
    mean = depth_weighted_soil_moisture(
        da,
        depth_range_m,
        vertical_dim=vertical_dim,
        layer_bounds_m=layer_bounds_m,
        min_coverage_fraction=min_coverage_fraction,
    )
    thickness_m = float(depth_range_m[1]) - float(depth_range_m[0])
    out = mean * thickness_m * 1000.0
    out.attrs.update(mean.attrs)
    out.attrs["units"] = "mm"
    out.attrs["vertical_aggregation"] = "layer-overlap integrated water equivalent"
    out.name = da.name
    return out


def get_land_variable_spec(field: str) -> LandVariableSpec:
    """Return metadata for a supported field, with a useful error if unknown."""
    try:
        return LAND_VARIABLES[field.upper()]
    except (AttributeError, KeyError) as exc:
        valid = ", ".join(LAND_VARIABLES)
        raise ValueError(f"Unsupported land field {field!r}. Available fields: {valid}") from exc


# Shifted-window solutions that the data producer assigns to a nominal month
# other than the one holding their mid-point date, keyed by reference product.
# C3S TWSA v1.0 is built from COST-G RL02 GRACE/GRACE-FO solutions; its Product
# User Guide (PUGS, https://confluence.ecmwf.int/x/7ZKuHg) lists these as
# stand-ins for months without a regular solution (GRACE battery-management
# gaps): window 2011-10-16..2011-11-15 "considered as 11/2011 solution" and
# window 2015-04-12..2015-05-11 "considered as 05/2015 solution".
NOMINAL_MONTH_OVERRIDES: dict[str, dict[str, str]] = {
    "C3S_TWSA": {
        "2011-10-31": "2011-11",
        "2015-04-27": "2015-05",
    },
}


def nominal_month_overrides(product: str | None) -> dict[str, str]:
    """Return the producer's nominal-month assignments for ``product``."""
    return dict(NOMINAL_MONTH_OVERRIDES.get(str(product), {}))


def validate_unique_months(da: xr.DataArray) -> xr.DataArray:
    """Require at most one record per calendar month; never average or pick one."""
    keys = da.time.dt.strftime("%Y-%m").values
    _, counts = np.unique(keys, return_counts=True)
    if np.any(counts > 1):
        repeated = sorted({key for key in keys if (keys == key).sum() > 1})
        dates = (
            da["solution_date"] if "solution_date" in da.coords else da.time
        ).dt.strftime("%Y-%m-%d").values
        details = "; ".join(
            f"{month}: {', '.join(dates[keys == month])}" for month in repeated
        )
        raise ValueError(
            "Reference has more than one record in the same calendar month "
            f"({details}). If the producer assigns one of them to another "
            "month, add it to land_skill.NOMINAL_MONTH_OVERRIDES."
        )
    return da


def assign_nominal_months(da: xr.DataArray, product: str | None) -> xr.DataArray:
    """Place each record in its producer-defined nominal month.

    Records listed in :data:`NOMINAL_MONTH_OVERRIDES` for ``product`` (keyed by
    their original ``YYYY-MM-DD`` date) move to the 16th of their nominal
    month; all others keep their timestamp. The original dates are kept in a
    ``solution_date`` coordinate. Every product is then checked for one record
    per calendar month. Missing months stay missing.
    """
    original = da.time.values
    overrides = nominal_month_overrides(product)
    if overrides:
        dates = da.time.dt.strftime("%Y-%m-%d").values
        times = original.copy()
        for i, date in enumerate(dates):
            if date in overrides:
                year, month = map(int, overrides[date].split("-"))
                stamp = original[i]
                times[i] = (
                    np.datetime64(f"{year:04d}-{month:02d}-16", "ns")
                    if isinstance(stamp, np.datetime64)
                    else type(stamp)(year, month, 16)
                )
        da = da.assign_coords(time=times, solution_date=("time", original))
        da.attrs["nominal_month_overrides"] = canonical_json(overrides)
    return validate_unique_months(da.sortby("time"))


def mask_c3s_swe_flags(da: xr.DataArray) -> xr.DataArray:
    """Mask C3S SWE categorical flags while retaining physical zero snow.

    The C3S files encode glacier, mountain, water, and no-data categories as
    negative values.  Zero means no snow and is a valid SWE observation.
    """
    out = da.where(da >= 0)
    out.attrs = dict(da.attrs)
    out.attrs.update(
        {
            "flag_treatment": "negative C3S categorical flags masked; zero retained",
            "valid_min": 0.0,
        }
    )
    return out


def complete_calendar_seasonal_mean(
    monthly: xr.DataArray,
    *,
    center_months: Sequence[int] = (1, 4, 7, 10),
    retain_missing: bool = False,
) -> xr.DataArray:
    """Form centered 3-month means only from consecutive calendar months.

    Missing timestamps are inserted before rolling, preventing sparse records
    such as May/October/November from being mistaken for consecutive months.
    A seasonal value is finite only where all three monthly values exist. By
    default all-empty seasons are dropped. Set ``retain_missing=True`` to keep
    their timestamps as explicit missing slices, which is useful when figures
    must preserve a common seasonal-panel layout across reference products.
    """
    if "time" not in monthly.dims:
        raise ValueError("monthly reference must contain a time dimension")
    if monthly.indexes["time"].has_duplicates:
        raise ValueError("monthly reference contains duplicate timestamps")
    centers = tuple(int(month) for month in center_months)
    if not centers or any(month < 1 or month > 12 for month in centers):
        raise ValueError("center_months must contain calendar months in 1..12")

    attrs = dict(monthly.attrs)
    complete = monthly.sortby("time").resample(time="MS").asfreq()
    if complete.chunks is not None:
        complete = complete.chunk({"time": min(24, complete.sizes["time"])})
    seasonal = complete.rolling(time=3, center=True, min_periods=3).mean()
    seasonal = seasonal.where(seasonal.time.dt.month.isin(centers), drop=True)
    if not retain_missing:
        seasonal = seasonal.dropna("time", how="all")
    seasonal.attrs.update(attrs)
    seasonal.attrs.update(
        {
            "temporal_average": "centered 3-month seasonal mean",
            "calendar_completeness": "all three consecutive calendar months required",
            "available_season_center_months": ",".join(map(str, centers)),
            "missing_season_representation": (
                "explicit all-NaN time slices" if retain_missing else "dropped"
            ),
        }
    )
    return seasonal


def retain_reference_supported_leads(
    data: xr.DataArray,
    valid_time: xr.DataArray,
    reference: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray, list[int]]:
    """Retain forecast leads whose verification month exists in a reference."""
    if "L" not in data.dims or "L" not in valid_time.dims:
        raise ValueError("data and valid_time must both contain an L dimension")
    if "time" not in reference.dims:
        raise ValueError("reference must contain a time dimension")
    if not np.array_equal(np.asarray(data.L), np.asarray(valid_time.L)):
        raise ValueError("data and valid_time must have identical L coordinates")

    finite = reference.notnull()
    spatial_dims = tuple(dim for dim in finite.dims if dim != "time")
    if spatial_dims:
        finite = finite.any(spatial_dims)
    if finite.chunks is not None:
        finite = finite.compute()
    supported_months = {
        int(month)
        for month, valid in zip(reference.time.dt.month.values, finite.values)
        if bool(valid)
    }

    keep = []
    dropped = []
    for lead in map(int, data.L.values):
        months = np.unique(valid_time.sel(L=lead).dt.month.values).astype(int)
        if len(months) != 1:
            raise ValueError(f"lead {lead} has multiple verification months")
        (keep if int(months[0]) in supported_months else dropped).append(lead)
    if not keep:
        raise ValueError("reference supports none of the forecast verification months")
    return data.sel(L=keep), valid_time.sel(L=keep), dropped


def prepare_land_field(
    data: xr.Dataset | xr.DataArray,
    field: str,
    *,
    soil_layer: int | None = None,
    soil_depth_m: float | None = None,
    soil_depth_range_m: tuple[float, float] | None = None,
    soil_layer_bounds_m: xr.DataArray | np.ndarray | Sequence[float] | None = None,
    min_soil_coverage_fraction: float = 0.999,
    soil_output: str = "volumetric_mean",
) -> xr.DataArray:
    """Select and standardize one land field for map-based verification.

    ``H2OSNO`` and ``TWS`` are already two-dimensional map fields. ``H2OSOI``
    has a ``levgrnd`` dimension, so its vertical treatment must be explicit.
    Production comparisons should pass ``soil_depth_range_m`` to form an
    overlap/thickness-weighted mean matching the observation's depth support.
    Layer-index and nearest-depth selection remain available for exploration.

    Unweighted averaging across soil layers is never performed.
    """
    spec = get_land_variable_spec(field)
    if isinstance(data, xr.Dataset):
        if spec.field not in data:
            raise KeyError(f"Dataset does not contain {spec.field!r}")
        da = data[spec.field]
    elif isinstance(data, xr.DataArray):
        da = data
    else:
        raise TypeError("data must be an xarray Dataset or DataArray")

    if spec.vertical_dim is None:
        if any(value is not None for value in (soil_layer, soil_depth_m, soil_depth_range_m)):
            raise ValueError(f"soil vertical options only apply to H2OSOI, not {spec.field}")
    else:
        vdim = spec.vertical_dim
        if vdim not in da.dims:
            raise ValueError(f"{spec.field} must contain vertical dimension {vdim!r}")
        selections = [
            soil_layer is not None,
            soil_depth_m is not None,
            soil_depth_range_m is not None,
        ]
        if sum(selections) != 1:
            raise ValueError(
                "H2OSOI requires exactly one of soil_layer, soil_depth_m, or "
                "soil_depth_range_m"
            )

        if soil_depth_range_m is not None:
            soil_processors = {
                "volumetric_mean": depth_weighted_soil_moisture,
                "water_equivalent_mm": depth_integrated_soil_water_mm,
            }
            if soil_output not in soil_processors:
                raise ValueError(
                    f"soil_output must be one of {sorted(soil_processors)}, got {soil_output!r}"
                )
            da = soil_processors[soil_output](
                da,
                soil_depth_range_m,
                vertical_dim=vdim,
                layer_bounds_m=soil_layer_bounds_m,
                min_coverage_fraction=min_soil_coverage_fraction,
            )
        elif soil_depth_m is not None:
            if not np.isfinite(soil_depth_m) or soil_depth_m < 0:
                raise ValueError("soil_depth_m must be a finite, non-negative depth")
            da = da.sel({vdim: float(soil_depth_m)}, method="nearest")
        else:
            layer = 0 if soil_layer is None else soil_layer
            if not isinstance(layer, (int, np.integer)):
                raise TypeError("soil_layer must be an integer index")
            if not -da.sizes[vdim] <= int(layer) < da.sizes[vdim]:
                raise IndexError(
                    f"soil_layer={layer} is outside {vdim} with size {da.sizes[vdim]}"
                )
            da = da.isel({vdim: int(layer)})

    out = da.rename(spec.field)
    out.attrs = dict(da.attrs)
    out.attrs.setdefault("long_name", spec.long_name)
    out.attrs.setdefault("units", spec.units)
    if spec.vertical_dim and spec.vertical_dim in out.coords:
        depth = float(out[spec.vertical_dim])
        out.attrs["selected_soil_depth_m"] = depth
        out.attrs["soil_layer_selection"] = "nearest_depth" if soil_depth_m is not None else "index"
    return out


def load_e3sm_land_monthly(
    *,
    data_dir: str,
    case_prefix: str,
    members: Sequence[str],
    init_tags: Sequence[str],
    field: str,
    nlead: int = 24,
    chunks: dict[str, int] | None = None,
    grid: str = "180x360_aave",
    freq: str = "monthly",
    ts_split: str = "2yr",
    engine: str = "netcdf4",
    require_all_members: bool = True,
    verify_coverage: bool = True,
    resolved_files: Sequence[Sequence[str]] | None = None,
) -> xr.Dataset:
    """Load a native E3SM land hindcast as ``(Y, L, M, ...)``.

    This is a thin, land-safe wrapper around :func:`get_monthly_data`; in
    particular it fixes ``realm='lnd'`` so an atmospheric directory cannot be
    selected accidentally.
    """
    spec = get_land_variable_spec(field)
    return data_access_e3sm.get_monthly_data(
        data_dir=data_dir,
        case_prefix=case_prefix,
        members=list(members),
        init_tags=list(init_tags),
        field=spec.field,
        nlead=nlead,
        chunks=chunks,
        realm="lnd",
        grid=grid,
        freq=freq,
        ts_split=ts_split,
        engine=engine,
        require_all_members=require_all_members,
        verify_field_name=True,
        verify_coverage=verify_coverage,
        resolved_files=(
            [list(map(str, group)) for group in resolved_files]
            if resolved_files is not None else None
        ),
    )


def seasonal_land_hindcast_dataset(
    monthly: xr.Dataset | xr.DataArray,
    field: str,
    *,
    soil_layer: int | None = None,
    soil_depth_m: float | None = None,
    soil_depth_range_m: tuple[float, float] | None = None,
    soil_layer_bounds_m: xr.DataArray | np.ndarray | Sequence[float] | None = None,
    min_soil_coverage_fraction: float = 0.999,
    soil_output: str = "volumetric_mean",
    validate_finite_leads: bool = True,
) -> xr.Dataset:
    """Return a seasonal land field together with its ``(Y, L)`` valid time."""
    da = prepare_land_field(
        monthly,
        field,
        soil_layer=soil_layer,
        soil_depth_m=soil_depth_m,
        soil_depth_range_m=soil_depth_range_m,
        soil_layer_bounds_m=soil_layer_bounds_m,
        min_soil_coverage_fraction=min_soil_coverage_fraction,
        soil_output=soil_output,
    )
    work = da.to_dataset(name=da.name)
    # The E3SM hindcast loader stores verification time as a (Y, L) data
    # variable rather than a coordinate, so DataArray selection does not carry
    # it along. Preserve it explicitly for the calendar utility.
    if "time" not in work and isinstance(monthly, xr.Dataset) and "time" in monthly:
        work["time"] = monthly["time"]
    if "time" not in work:
        raise ValueError("monthly input must provide verification time")
    seasonal = calendar_utils.mon_to_seas_dask(work)
    seasonal[da.name].attrs.update(da.attrs)
    seasonal[da.name].attrs["temporal_average"] = "centered 3-month seasonal mean"
    if validate_finite_leads:
        seasonal_field, seasonal_time, dropped = retain_valid_seasonal_leads(
            seasonal[da.name], seasonal["time"]
        )
        seasonal = seasonal_field.to_dataset(name=da.name)
        seasonal["time"] = seasonal_time
        seasonal[da.name].attrs["dropped_all_missing_leads"] = ",".join(
            map(str, dropped)
        )
    return seasonal


def retain_valid_seasonal_leads(
    data: xr.DataArray,
    valid_time: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray, list[int]]:
    """Drop only leads with no finite model values anywhere."""
    if "L" not in data.dims or "L" not in valid_time.dims:
        raise ValueError("data and valid_time must both contain an L dimension")
    if not np.array_equal(np.asarray(data.L), np.asarray(valid_time.L)):
        raise ValueError("data and valid_time must have identical L coordinates")

    finite = data.notnull()
    for dim in tuple(dim for dim in finite.dims if dim != "L"):
        finite = finite.any(dim)
    if finite.chunks is not None:
        finite = finite.compute()
    keep = data.L.where(finite, drop=True)
    dropped = data.L.where(~finite, drop=True)
    if keep.size == 0:
        raise ValueError("no finite seasonal leads are available")
    return (
        data.sel(L=keep),
        valid_time.sel(L=keep),
        [int(value) for value in dropped.values],
    )


def validate_hindcast_evaluation_setup(
    forecast: xr.DataArray,
    valid_time: xr.DataArray,
    *,
    init_month: int,
    initialization_years: tuple[int, int],
    expected_members: Sequence[str],
    climatology_years: tuple[int, int],
    require_complete_member_grid: bool = True,
) -> dict[int, list[int]]:
    """Validate the evaluation contract used by the refactored ACC workflow.

    The checks are intentionally stricter than dimensional validation: the
    requested initialization years and member labels must be exact, every lead
    must have one verification month and a complete climatology window, and
    represented grid cells may not silently average fewer members.

    Returns
    -------
    dict
        Target years keyed by seasonal lead.
    """
    required = {"Y", "L", "M"}
    missing = required - set(forecast.dims)
    if missing:
        raise ValueError(f"forecast is missing required dimensions: {sorted(missing)}")
    if set(valid_time.dims) != {"Y", "L"}:
        raise ValueError("valid_time must have exactly Y and L dimensions")
    if not np.array_equal(forecast.Y, valid_time.Y):
        raise ValueError("forecast and valid_time Y coordinates differ")
    if not np.array_equal(forecast.L, valid_time.L):
        raise ValueError("forecast and valid_time L coordinates differ")

    y0, y1 = map(int, initialization_years)
    expected_years = list(range(y0, y1 + 1))
    labels = [str(value) for value in forecast.Y.values]
    try:
        actual_years = [int(value[:4]) for value in labels]
        actual_months = [int(value[4:6]) for value in labels]
    except (TypeError, ValueError) as exc:
        raise ValueError("Y labels must begin with YYYYMM initialization tags") from exc
    if actual_years != expected_years:
        raise ValueError(
            f"initialization years differ: expected {y0}-{y1}, got "
            f"{actual_years[0] if actual_years else 'empty'}-"
            f"{actual_years[-1] if actual_years else 'empty'}"
        )
    if set(actual_months) != {int(init_month)}:
        raise ValueError(
            f"initialization month differs: expected {init_month}, got "
            f"{sorted(set(actual_months))}"
        )

    actual_members = [str(value) for value in forecast.M.values]
    expected_members = [str(value) for value in expected_members]
    if actual_members != expected_members:
        raise ValueError(
            f"ensemble members differ: expected {expected_members}, got {actual_members}"
        )

    target_years = {}
    climy0, climy1 = map(int, climatology_years)
    for lead in map(int, forecast.L.values):
        times = valid_time.sel(L=lead)
        years = np.asarray(times.dt.year.values, dtype=int)
        months = np.asarray(times.dt.month.values, dtype=int)
        if len(np.unique(months)) != 1:
            raise ValueError(
                f"lead {lead} has multiple verification months: "
                f"{sorted(np.unique(months).tolist())}"
            )
        if len(np.unique(years)) != len(expected_years):
            raise ValueError(f"lead {lead} does not have one unique target year per initialization")
        clim_count = int(((years >= climy0) & (years <= climy1)).sum())
        available_clim_years = [
            year for year in years.tolist() if climy0 <= year <= climy1
        ]
        if clim_count != len(available_clim_years) or clim_count < 3:
            raise ValueError(
                f"lead {lead} has an invalid model climatology cohort in the "
                f"{climy0}-{climy1} verification-time window"
            )
        target_years[lead] = years.tolist()

    if require_complete_member_grid:
        member_count = forecast.notnull().sum("M")
        partial = ((member_count > 0) & (member_count < len(expected_members))).any()
        if partial.chunks is not None:
            partial = partial.compute()
        if bool(partial.item()):
            raise ValueError(
                "at least one represented year/lead/grid cell contains fewer "
                "than the requested ensemble members"
            )

    return target_years


def validate_reference_time_coverage(
    reference: xr.DataArray,
    target_years_by_lead: Mapping[int, Sequence[int]],
    valid_time: xr.DataArray,
    climatology_years: tuple[int, int],
    *,
    reference_is_anomaly: bool = False,
) -> None:
    """Require unique reference seasons for evaluation and any needed climo years.

    References supplied as anomalies do not need to cover the model climatology
    window because no observational climatology is removed from those data.
    """
    if "time" not in reference.dims:
        raise ValueError("reference must contain time")
    ref_years = np.asarray(reference.time.dt.year.values, dtype=int)
    ref_months = np.asarray(reference.time.dt.month.values, dtype=int)
    pairs = list(zip(ref_years.tolist(), ref_months.tolist()))
    if len(set(pairs)) != len(pairs):
        raise ValueError("reference contains duplicate year/month timestamps")

    finite = reference.notnull()
    spatial_dims = tuple(dim for dim in finite.dims if dim != "time")
    if spatial_dims:
        finite = finite.any(spatial_dims)
    if finite.chunks is not None:
        finite = finite.compute()
    available = {
        (year, month)
        for year, month, valid in zip(ref_years, ref_months, finite.values)
        if bool(valid)
    }

    climy0, climy1 = map(int, climatology_years)
    for lead, years in target_years_by_lead.items():
        months = np.unique(valid_time.sel(L=int(lead)).dt.month.values)
        if len(months) != 1:
            raise ValueError(f"lead {lead} does not have one verification month")
        month = int(months[0])
        required = {(int(year), month) for year in years}
        if not reference_is_anomaly:
            required.update((year, month) for year in range(climy0, climy1 + 1))
        missing = sorted(required - available)
        if missing:
            raise ValueError(
                f"reference lacks {len(missing)} required seasons for lead {lead}: "
                f"{missing[:5]}"
            )


def validate_land_reference_compatibility(
    forecast: xr.DataArray,
    reference: xr.DataArray,
) -> None:
    """Reject incompatible grids or soil-depth definitions before scoring."""
    for coord in ("lat", "lon"):
        if coord in forecast.coords or coord in reference.coords:
            if coord not in forecast.coords or coord not in reference.coords:
                raise ValueError(f"forecast and reference must both contain {coord}")
            forecast_coord = np.asarray(forecast[coord])
            reference_coord = np.asarray(reference[coord])
            if (
                forecast_coord.shape != reference_coord.shape
                or not np.array_equal(forecast_coord, reference_coord)
            ):
                raise ValueError(f"forecast and reference {coord} coordinates are not identical")

    if forecast.name == "H2OSOI" or reference.name == "H2OSOI":
        depth_attrs = ("depth_top_m", "depth_bottom_m")
        for name, data in (("forecast", forecast), ("reference", reference)):
            missing = [attr for attr in depth_attrs if attr not in data.attrs]
            if missing:
                raise ValueError(
                    f"{name} H2OSOI is missing depth metadata {missing}; "
                    "vertically harmonize it before computing skill"
                )
        for attr in depth_attrs:
            if not np.isclose(
                float(forecast.attrs[attr]),
                float(reference.attrs[attr]),
                rtol=0.0,
                atol=1.0e-6,
            ):
                raise ValueError(
                    "forecast and reference H2OSOI depth intervals differ: "
                    f"forecast={forecast.attrs['depth_top_m']}-"
                    f"{forecast.attrs['depth_bottom_m']} m, reference="
                    f"{reference.attrs['depth_top_m']}-"
                    f"{reference.attrs['depth_bottom_m']} m"
                )
        forecast_units = forecast.attrs.get("units")
        reference_units = reference.attrs.get("units")
        if forecast_units is None or reference_units is None:
            raise ValueError("forecast and reference H2OSOI must declare volumetric units")
        if str(forecast_units).lower() != str(reference_units).lower():
            raise ValueError(
                "forecast and reference H2OSOI units differ: "
                f"{forecast_units!r} versus {reference_units!r}"
            )


def compute_land_acc_skill(
    forecast: xr.DataArray,
    valid_time: xr.DataArray,
    reference: xr.DataArray,
    climy0: int,
    climy1: int,
    *,
    nleads: int | None = None,
    detrend: bool = True,
    reference_is_anomaly: bool = False,
    target_years_by_lead=None,
) -> xr.Dataset:
    """Remove lead-dependent model drift and compute seasonal map skill.

    Inputs must already be on the same horizontal grid and use seasonal means,
    matching the analysis stage of the reference notebook. The returned
    Dataset includes ACC as ``corr`` plus p-values and the other deterministic
    metrics produced by :func:`esp_lab.stats.compute_skill_seasonal`.
    """
    required_forecast = {"Y", "L", "M"}
    missing = required_forecast - set(forecast.dims)
    if missing:
        raise ValueError(f"forecast is missing required dimensions: {sorted(missing)}")
    if not {"Y", "L"}.issubset(valid_time.dims):
        raise ValueError("valid_time must contain Y and L dimensions")
    if "time" not in reference.dims:
        raise ValueError("reference must contain a time dimension")
    if "levgrnd" in forecast.dims:
        raise ValueError("forecast still has levgrnd; select an H2OSOI layer first")
    validate_land_reference_compatibility(forecast, reference)
    if nleads is None:
        nleads = int(forecast.sizes["L"])
    if not 1 <= nleads <= forecast.sizes["L"]:
        raise ValueError(f"nleads must be between 1 and {forecast.sizes['L']}")

    model_anom, _ = stats.remove_drift(forecast, valid_time, climy0, climy1)
    skill = stats.compute_skill_seasonal(
        model_anom,
        valid_time,
        reference,
        climy0,
        climy1,
        nleadavg=1,
        nleads=nleads,
        resamp=0,
        detrend=detrend,
        is_anomaly=reference_is_anomaly,
        target_years_by_lead=target_years_by_lead,
    )
    skill.attrs.update(
        {
            "climatology": f"{climy0}-{climy1}",
            "detrend": str(bool(detrend)).lower(),
            "metric": "seasonal lead-time ACC",
        }
    )
    if forecast.name:
        skill.attrs["field"] = forecast.name
    return skill


__all__ = [
    "LAND_SKILL_REQUIRED_VARIABLES",
    "LAND_VARIABLES",
    "LandVariableSpec",
    "compute_land_acc_skill",
    "depth_integrated_soil_water_mm",
    "depth_weighted_soil_moisture",
    "elm_soil_layer_bounds",
    "get_land_variable_spec",
    "expected_land_skill_attrs",
    "land_cohort_token",
    "land_depth_token",
    "land_skill_cache_status",
    "load_e3sm_land_monthly",
    "mask_c3s_swe_flags",
    "prepare_land_field",
    "complete_calendar_seasonal_mean",
    "retain_reference_supported_leads",
    "seasonal_land_hindcast_dataset",
    "staged_land_input_path",
    "reference_land_input_path",
    "validate_land_skill_dataset",
    "retain_valid_seasonal_leads",
    "validate_land_reference_compatibility",
]


def land_evaluation_cohort(
    case_names: Sequence[str],
    init_month: int,
    leads: Sequence[int],
    *,
    forecast_by_case_month: Mapping[str, Mapping[int, xr.DataArray]],
    valid_time_by_case_month: Mapping[str, Mapping[int, xr.DataArray]],
    expected_years_by_case_month: Mapping[str, Mapping[int, Mapping[int, Sequence[int]]]],
    reference: xr.DataArray,
    climatology_years: tuple[int, int],
    reference_is_anomaly: bool,
    require_complete_cohort: bool = True,
    minimum_years: int = 3,
) -> dict[int, list[int]]:
    """Target years by lead valid for every case in ``case_names`` and the reference.

    With one case this is that case's own evaluation cohort; with several it is
    the cohort they share. The expected cohort is the per-lead intersection of
    each case's configured target years.
    """
    case_names = list(case_names)
    if not case_names:
        raise ValueError(f"No E3SM case covers init_month={init_month}")
    model_fields = {case: forecast_by_case_month[case][init_month] for case in case_names}
    model_times = {case: valid_time_by_case_month[case][init_month] for case in case_names}
    first = expected_years_by_case_month[case_names[0]][init_month]
    expected = {
        int(lead): [
            year for year in first[int(lead)]
            if all(year in expected_years_by_case_month[case][init_month][int(lead)]
                   for case in case_names)
        ]
        for lead in leads
    }
    cohort = stats.common_valid_target_years_seasonal(
        model_fields, model_times, reference, leads, require_all_members=True
    )
    if require_complete_cohort and cohort != expected:
        raise ValueError(
            f"Evaluation cohort is incomplete for {case_names}, init={init_month}: "
            f"expected={expected}, common={cohort}"
        )
    undersampled = {
        lead: years for lead, years in cohort.items() if len(years) < minimum_years
    }
    if undersampled:
        raise ValueError(
            f"Reference leaves fewer than {minimum_years} evaluation years "
            f"for {case_names}, init={init_month}: {undersampled}"
        )
    validate_reference_time_coverage(
        reference, cohort, model_times[case_names[0]], climatology_years,
        reference_is_anomaly=reference_is_anomaly,
    )
    return cohort
