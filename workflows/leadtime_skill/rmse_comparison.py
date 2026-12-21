"""Reusable helpers for direct-RMSE hindcast comparisons.

These utilities are intentionally notebook-friendly: they keep common
alignment, lead handling, comparison, and bootstrap logic in one importable
place while leaving experiment-specific metadata, loops, and plotting choices
in notebooks.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import xarray as xr

from esp_lab.leadtime_skill_cache import (
    expected_skill_cache_attrs,
    generate_member_indices,
    member_indices_checksum,
)
from esp_lab.paths import leadtime_acc_dir
from esp_lab.utils.unit_conversion import (
    convert_kelvin_to_celsius,
    convert_ts_to_sst_celsius,
    convert_pa_to_hpa,
    convert_precip_mps_to_mmday,
    no_unit_conversion,
)


DIRECT_RMSE_LEADS = (3, 6, 9, 12, 15, 18, 21, 24)
LEGACY_DIRECT_RMSE_LEADS = (1, 4, 7, 10, 13, 16, 19, 22)
SEASON_NAMES = ("DJF", "MAM", "JJA", "SON")
OBS_ALIGNMENT_VERSION = "exact_year_month_nan_boundary_v2"
DIRECT_RMSE_CALCULATION_VERSION = "ensemble_mean_then_year_rmse_v2"
RMSE_SIGNIFICANCE_VERSION = "shared_finite_years_matched_ensemble_ties_half_nanmembers_v5"


def safe_model_name(model):
    """Return a model name suitable for cache and figure filenames."""
    return str(model).replace(" ", "_").replace("/", "_")


def compact_year_tag(year_values):
    """Return a short, deterministic tag such as ``1980-2018_ny39``."""
    years = np.unique(np.asarray(year_values, dtype=int).reshape(-1))
    if years.size == 0:
        raise ValueError("year_values must contain at least one year")
    return f"{int(years.min())}-{int(years.max())}_ny{years.size}"


def normalize_direct_rmse_leads(
    obj,
    native_leads=DIRECT_RMSE_LEADS,
    legacy_leads=LEGACY_DIRECT_RMSE_LEADS,
):
    """Migrate cached 1,4,... lead labels to native 3,6,... labels."""
    if "L" not in obj.coords:
        return obj

    leads = tuple(np.asarray(obj["L"].values, dtype=int))
    legacy_subset = tuple(legacy_leads[:len(leads)])
    if leads == legacy_subset:
        return obj.assign_coords(
            L=np.asarray(native_leads[:len(leads)], dtype=int)
        )
    return obj


def seasonal_label(init_month, lead, season_names=SEASON_NAMES):
    """Return the verification season for a native seasonal lead."""
    center_month = ((int(init_month) + int(lead) - 2) % 12) + 1
    return season_names[(center_month % 12) // 3]


def lead_label(init_month, lead, init_month_names, season_names=SEASON_NAMES):
    """Format a native seasonal lead using the original Lead-1 convention."""
    init_label = init_month_names.get(init_month, f"{init_month:02d}").title()
    season = seasonal_label(init_month, lead, season_names=season_names)
    return f"Lead-{int(lead) - 2} {season} ({init_label} init)"


def require_available_lead(obj, target_lead):
    """Validate and return an exact native lead coordinate."""
    available = np.asarray(obj["L"].values, dtype=int)
    if target_lead not in available:
        raise ValueError(
            f"Requested lead {target_lead} is unavailable; "
            f"native leads are {available.tolist()}."
        )
    return int(target_lead)


def direct_rmse_difference(left, right):
    """Return aligned left-minus-right RMSE and RMSE ratio fields."""
    left_rmse = left["rmse"] if isinstance(left, xr.Dataset) else left
    right_rmse = right["rmse"] if isinstance(right, xr.Dataset) else right
    left_rmse, right_rmse = xr.align(left_rmse, right_rmse, join="inner")

    rmse_diff = (left_rmse - right_rmse).astype("float32")
    rmse_diff.name = "rmse_diff"
    rmse_ratio = (left_rmse / right_rmse).astype("float32")
    rmse_ratio.name = "rmse_ratio"
    return xr.Dataset({"rmse_diff": rmse_diff, "rmse_ratio": rmse_ratio})


def absolute_rmse_from_skill(skill, *, units=None):
    """Recover absolute RMSE from the normalized seasonal-skill product."""
    if "rmse" not in skill or "sig_obs" not in skill:
        raise KeyError("absolute RMSE requires both 'rmse' and 'sig_obs'")
    result = (skill["rmse"] * skill["sig_obs"]).rename("rmse")
    result.attrs.update(long_name="root-mean-square error")
    if units is not None:
        result.attrs["units"] = str(units)
    return result


def direct_rmse_cache_attrs(
    *,
    source,
    source_data_identity,
    case_prefix,
    variable,
    init_month,
    verification_years,
    observation_product,
    observation_variable,
    observation_data_identity,
    target_grid,
    regridding_method,
    ensemble_member_count,
    lead_values=DIRECT_RMSE_LEADS,
    unit_conversion_version,
):
    """Return the complete compatibility contract for a direct-RMSE cache."""
    leads = [int(value) for value in lead_values]
    if not leads:
        raise ValueError("lead_values must not be empty")
    attrs = expected_skill_cache_attrs(
        source=source,
        source_data_identity=source_data_identity,
        case_prefix=case_prefix,
        variable=variable,
        init_month=init_month,
        verification_years=verification_years,
        # Direct RMSE has no drift climatology. A neutral pair keeps the shared
        # cache contract explicit without pretending a climatology was used.
        climatology_years=(0, 0),
        observation_product=observation_product,
        observation_variable=observation_variable,
        observation_data_identity=observation_data_identity,
        target_grid=target_grid,
        regridding_method=regridding_method,
        ensemble_member_count=ensemble_member_count,
        lead_start=min(leads),
        lead_end=max(leads),
        detrend=False,
        unit_conversion_version=unit_conversion_version,
        cache_kind="direct_rmse",
    )
    attrs.update(
        direct_rmse_calculation_version=DIRECT_RMSE_CALCULATION_VERSION,
        obs_alignment_version=OBS_ALIGNMENT_VERSION,
        lead_values=",".join(str(value) for value in leads),
        ensemble_reduction="mean_M_before_error",
        verification_reduction="sqrt_mean_squared_error_over_valid_Y",
    )
    return attrs


def direct_rmse_cache_path(
    *,
    root,
    source,
    component,
    variable,
    init_month,
    verification_years,
    expected_attrs: Mapping | None = None,
):
    """Return the fixed path for one direct-RMSE result.

    Provenance (``expected_attrs``) is validated from the file's attributes by
    the caller, not encoded in the name; the argument is accepted for callers
    that still pass it.
    """
    del expected_attrs
    directory = leadtime_acc_dir(
        source, "comparison", component, "direct_rmse", variable, root=root
    )
    directory.mkdir(parents=True, exist_ok=True)
    return directory / (
        f"{safe_model_name(source)}_{variable}_direct_rmse_init{int(init_month):02d}_"
        f"years_{compact_year_tag(verification_years)}.nc"
    )


def rmse_comparison_fraction(left_rmse, right_rmse, *, iteration_dim="iteration"):
    """Return P(left RMSE < right RMSE), excluding non-finite pairs.

    A tied iteration counts as half a win for each side, so identical errors
    give 0.5 (no preference) and P(left lower) + P(right lower) = 1.
    """
    left_rmse, right_rmse = xr.broadcast(left_rmse, right_rmse)
    valid = np.isfinite(left_rmse) & np.isfinite(right_rmse)
    wins = (
        (left_rmse < right_rmse).astype("float64")
        + 0.5 * (left_rmse == right_rmse).astype("float64")
    ).where(valid)
    if iteration_dim not in wins.dims:
        raise ValueError(f"comparison requires {iteration_dim!r} dimension")
    return wins.mean(iteration_dim, skipna=True).where(valid.any(iteration_dim))


def build_rmse_significance_dataset(
    prob_left_lower,
    *,
    alpha,
    left_model,
    right_model,
    n_iterations,
    matched_ensemble_size,
    member_selection_checksum=None,
):
    """Build deterministic two-sided RMSE comparison and robustness fields."""
    probability = prob_left_lower.astype("float32")
    valid = probability.notnull()
    p_two = (2.0 * xr.apply_ufunc(np.minimum, probability, 1.0 - probability))
    dataset = xr.Dataset(
        {
            "prob_left_lower_rmse": probability,
            "p_two_sided_resampling": p_two.clip(0.0, 1.0).where(valid).astype("float32"),
            "left_better": (probability >= 1.0 - alpha).where(valid).astype("float32"),
            "right_better": (probability <= alpha).where(valid).astype("float32"),
        }
    )
    dataset.attrs.update(
        rmse_significance_version=RMSE_SIGNIFICANCE_VERSION,
        alpha=float(alpha),
        left_model=str(left_model),
        right_model=str(right_model),
        n_iterations=int(n_iterations),
        matched_ensemble_size=int(matched_ensemble_size),
        interpretation="Finite-ensemble sensitivity with verification years held fixed",
    )
    if member_selection_checksum is not None:
        dataset.attrs["member_selection_checksum"] = str(member_selection_checksum)
    return dataset


def valid_area_weighted_fraction(
    mask,
    *,
    valid,
    area=None,
    latitude_limit=None,
):
    """Return true-area/valid-area, never total-domain area.

    Missing model/observation pairs must be false in neither the numerator nor
    denominator. ``valid`` therefore stays an explicit required argument.
    """
    mask, valid = xr.align(mask, valid, join="exact")
    valid = valid.fillna(False).astype(bool)
    if latitude_limit is not None:
        valid = valid & (abs(mask["lat"]) < float(latitude_limit))
    if area is None:
        area = xr.DataArray(
            np.cos(np.deg2rad(mask["lat"])),
            dims="lat",
            coords={"lat": mask["lat"]},
        )
    area, _ = xr.broadcast(area, mask)
    denominator = area.where(valid, 0).sum()
    numerator = area.where(valid & mask.fillna(False).astype(bool), 0).sum()
    denominator_value = float(denominator)
    return float(numerator / denominator) if denominator_value > 0 else np.nan


def normalize_y_to_year(obj, require_y=False):
    """Normalize a Y coordinate containing YYYY or YYYYMMDDHH labels to years."""
    if "Y" not in obj.coords:
        if require_y:
            raise KeyError(
                f"No Y coordinate found. dims={obj.dims}, coords={list(obj.coords)}"
            )
        return obj

    yvals = [int(y) for y in obj["Y"].values]
    years = [int(str(y)[:4]) for y in yvals]
    return obj.assign_coords(Y=("Y", years))


def drop_non_dim_coords(da, keep=("Y", "L", "M", "lat", "lon")):
    """Drop auxiliary coordinates that are not needed for direct RMSE arithmetic."""
    drop_names = [
        name for name in da.coords
        if name not in da.dims and name not in keep
    ]
    if drop_names:
        da = da.reset_coords(drop_names, drop=True)
    return da


def get_ensemble_mean(da):
    """Return ensemble mean if M exists; otherwise return unchanged."""
    if "M" in da.dims:
        return da.mean("M", skipna=True)
    return da


def _empty_obs_slice(obs_da):
    """Return one spatial observation slice filled with NaN."""
    if obs_da.sizes.get("time", 0) == 0:
        raise ValueError("Cannot construct a missing observation from an empty time series")
    return xr.full_like(obs_da.isel(time=0, drop=True), np.nan, dtype=float)


def _select_obs_year_month(obs_da, target_year, target_month, allow_missing=False):
    """Select exactly one observed season by year/month."""
    target = obs_da.sel(
        time=(
            (obs_da["time"].dt.year == int(target_year))
            & (obs_da["time"].dt.month == int(target_month))
        )
    )
    count = target.sizes["time"]
    if count == 0 and allow_missing:
        return _empty_obs_slice(obs_da)
    if count != 1:
        raise ValueError(
            f"Expected exactly one obs time for target="
            f"{int(target_year):04d}-{int(target_month):02d}; got {count}"
        )
    return target.isel(time=0, drop=True)


def _select_obs_at_time(obs_da, target_time, allow_missing=False):
    """Select an exact observed seasonal mean for a model verification time."""
    if hasattr(target_time, "year") and hasattr(target_time, "month"):
        target_year = int(target_time.year)
        target_month = int(target_time.month)
    else:
        target_month_value = np.datetime64(target_time, "M")
        if np.isnat(target_month_value):
            if allow_missing:
                return _empty_obs_slice(obs_da)
            raise ValueError("Model verification time is NaT")
        target_text = np.datetime_as_string(target_month_value, unit="M")
        target_year, target_month = (int(part) for part in target_text.split("-"))
    return _select_obs_year_month(
        obs_da,
        target_year,
        target_month,
        allow_missing=allow_missing,
    )


def make_obs_like_model_time(obs_da, model_time, common_years, obs_chunks=None):
    """Convert continuous observed seasons into Y,L observations using model time."""
    model_time = normalize_y_to_year(model_time)
    model_time = model_time.sel(Y=common_years).transpose("Y", "L").load()

    y_labels = [int(y) for y in model_time["Y"].values]
    l_labels = list(model_time["L"].values)
    time_matrix = model_time.values

    obs_by_y = []
    for iy, y in enumerate(y_labels):
        obs_by_l = []
        for il, lead in enumerate(l_labels):
            target_time = time_matrix[iy, il]
            obs_sel = _select_obs_at_time(obs_da, target_time, allow_missing=True)
            obs_by_l.append(obs_sel)

        obs_by_y.append(xr.concat(obs_by_l, dim=xr.IndexVariable("L", l_labels)))

    obs_like = xr.concat(obs_by_y, dim=xr.IndexVariable("Y", y_labels))
    if obs_chunks is not None:
        obs_like = obs_like.chunk(obs_chunks)
    return obs_like


def make_obs_like_model_leads(obs_da, template_da, init_month, years, leads):
    """Build Y,L observations, retaining unavailable boundary seasons as NaN."""
    if "time" not in obs_da.coords:
        raise KeyError(
            f"obs_da must have a time coordinate. dims={obs_da.dims}, coords={list(obs_da.coords)}"
        )

    years = [int(y) for y in years]
    leads = [int(l) for l in leads]

    pieces_by_lead = []
    for lead in leads:
        pieces_by_year = []
        for year in years:
            # Native seasonal leads are the final month number in each
            # three-month window: L=3 verifies at init_month + 2 months.
            total_month = int(init_month) + int(lead) - 1
            target_year = year + (total_month - 1) // 12
            target_month = ((total_month - 1) % 12) + 1

            target = _select_obs_year_month(
                obs_da,
                target_year,
                target_month,
                allow_missing=True,
            )
            pieces_by_year.append(target.expand_dims(Y=[year]))

        pieces_by_lead.append(xr.concat(pieces_by_year, dim="Y").expand_dims(L=[lead]))

    obs_init = xr.concat(pieces_by_lead, dim="L").transpose("Y", "L", "lat", "lon")
    template_align = template_da.isel(M=0, drop=True) if "M" in template_da.dims else template_da
    _, obs_init = xr.align(template_align, obs_init, join="inner")
    return obs_init.chunk({"Y": min(4, len(years)), "L": -1, "lat": 90, "lon": 180})


def prepare_model_for_direct_rmse(model_da, common_years):
    """Normalize Y, subset years, compute ensemble mean, and drop aux coords."""
    model_da = normalize_y_to_year(model_da)
    model_da = model_da.sel(Y=common_years)
    return drop_non_dim_coords(get_ensemble_mean(model_da))


def compute_direct_rmse(
    model_da,
    obs_da,
    model_time,
    common_years,
    field=None,
    units=None,
    lead_coord=None,
):
    """Compute direct RMSE, bias, MAE, and valid-year count over available years."""
    model_em = prepare_model_for_direct_rmse(model_da, common_years)
    obs_like = make_obs_like_model_time(
        obs_da=obs_da,
        model_time=model_time,
        common_years=common_years,
        obs_chunks={"Y": -1, "L": -1, "lat": 90, "lon": 180},
    )
    obs_like = drop_non_dim_coords(obs_like)

    model_em, obs_like = xr.align(model_em, obs_like, join="inner")

    if lead_coord is not None:
        lead_coord = list(lead_coord)
        if len(lead_coord) != model_em.sizes["L"]:
            raise ValueError(
                "lead_coord length must match the aligned L dimension: "
                f"got {len(lead_coord)} labels for {model_em.sizes['L']} leads"
            )
        model_em = model_em.assign_coords(L=("L", lead_coord))
        obs_like = obs_like.assign_coords(L=("L", lead_coord))

    diff = model_em - obs_like
    rmse = np.sqrt((diff ** 2).mean("Y", skipna=True))
    bias = diff.mean("Y", skipna=True)
    mae = np.abs(diff).mean("Y", skipna=True)
    n_years = diff.notnull().sum("Y")

    ds_out = xr.Dataset(
        {
            "rmse": rmse.astype("float32"),
            "bias": bias.astype("float32"),
            "mae": mae.astype("float32"),
            "n_years": n_years.astype("int16"),
        }
    )
    ds_out["rmse"].name = "rmse"
    ds_out["bias"].name = "bias"
    ds_out["mae"].name = "mae"
    ds_out["n_years"].name = "n_years"
    ds_out.attrs["description"] = (
        "Direct model-vs-observation RMSE for limited initialization years. "
        "Model is ensemble mean before differencing. No correlation/p-value/MSSS/RPC is computed."
    )
    if field is not None:
        ds_out.attrs["field"] = field
    if units is not None:
        ds_out.attrs["units"] = units
    return ds_out


def finite_fraction(da, name):
    """Print and return finite fraction for a DataArray."""
    frac = float(da.notnull().mean().compute().values)
    print(f"{name}: finite fraction = {frac:.4f}")
    print(f"{name}: dims={da.dims}, shape={da.shape}")
    if "Y" in da.coords:
        print(f"{name}: Y={list(da['Y'].values)}")
    if "L" in da.coords:
        print(f"{name}: L={list(da['L'].values)}")
    return frac


def print_direct_rmse_input_check(label, model_da, obs_da, model_time, common_years):
    """Print a diagnostic check before direct-RMSE calculation."""
    model_em = prepare_model_for_direct_rmse(model_da, common_years)
    obs_like = make_obs_like_model_time(
        obs_da=obs_da,
        model_time=model_time,
        common_years=common_years,
        obs_chunks={"Y": -1, "L": -1, "lat": 90, "lon": 180},
    )
    obs_like = drop_non_dim_coords(obs_like)

    model_em, obs_like = xr.align(model_em, obs_like, join="inner")
    diff = model_em - obs_like

    print("\n" + "=" * 80)
    print(label)
    print("common_years:", common_years)
    finite_fraction(model_em, "model ensemble mean")
    finite_fraction(obs_like, "matched obs")
    finite_fraction(diff, "model - obs")


def prepare_member_error(model_da, obs_da, common_years):
    """Return member-level error = model - obs with dimensions Y,L,M,lat,lon."""
    model_da = normalize_y_to_year(model_da, require_y=True)
    obs_da = normalize_y_to_year(obs_da, require_y=True)
    common_years = [int(y) for y in common_years]

    model_da = model_da.sel(Y=common_years)
    obs_da = obs_da.sel(Y=common_years)
    model_da, obs_da = xr.align(model_da, obs_da, join="inner")

    if "M" not in model_da.dims:
        raise ValueError(
            f"Expected model_da to have ensemble dimension M. Got dims={model_da.dims}"
        )
    return model_da - obs_da


def _nanmean_preserve_missing(arr, axis=None, dtype=None):
    """Compute nanmean while allowing intentionally all-missing slices."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        return np.nanmean(arr, axis=axis, dtype=dtype)


def _finite_comparison_probability(left, right, axis=0):
    """Return P(left < right) using only finite paired comparisons.

    Ties count as half a win, matching :func:`rmse_comparison_fraction`.
    """
    left, right = np.broadcast_arrays(left, right)
    valid = np.isfinite(left) & np.isfinite(right)
    valid_count = valid.sum(axis=axis)
    win_count = ((left < right) & valid).sum(axis=axis) + 0.5 * (
        (left == right) & valid
    ).sum(axis=axis)
    probability = np.full(np.shape(valid_count), np.nan, dtype="float32")
    np.divide(
        win_count,
        valid_count,
        out=probability,
        where=valid_count > 0,
    )
    return probability


def finite_ensemble_rmse_comparison_memorysafe(
    left_err,
    right_err,
    n_iterations=100,
    seed=42,
    alpha=0.1,
    member_indices=None,
):
    """Compare fixed smaller-ensemble RMSE with resampled larger-ensemble RMSE.

    This follows the finite-ensemble method used by the ACC workflow: hold the
    smaller ensemble fixed and repeatedly sample the larger ensemble down to
    the smaller member count without replacement. Years are not resampled.
    """
    left_err, right_err = xr.align(
        left_err, right_err, join="inner", exclude={"M"}
    )

    left_nmem = left_err.sizes["M"]
    right_nmem = right_err.sizes["M"]
    if left_nmem == right_nmem:
        raise ValueError(
            "Finite-ensemble resampling requires unequal ensemble sizes; "
            f"both inputs have {left_nmem} members."
        )

    larger_side = "left" if left_nmem > right_nmem else "right"
    matched_nmem = min(left_nmem, right_nmem)
    larger_nmem = max(left_nmem, right_nmem)
    if member_indices is None:
        member_indices = generate_member_indices(
            population_size=larger_nmem,
            sample_size=matched_nmem,
            iterations=n_iterations,
            seed=seed,
        )
    member_indices = np.asarray(member_indices, dtype=np.int32)
    if member_indices.shape != (int(n_iterations), int(matched_nmem)):
        raise ValueError(
            "member_indices shape must equal "
            f"({int(n_iterations)}, {int(matched_nmem)}); got {member_indices.shape}"
        )
    if member_indices.size and (
        member_indices.min() < 0 or member_indices.max() >= larger_nmem
    ):
        raise ValueError("member_indices contains an out-of-range member")
    if any(np.unique(row).size != row.size for row in member_indices):
        raise ValueError("member_indices must sample without replacement")
    common_leads = np.intersect1d(left_err["L"].values, right_err["L"].values)
    left_err = left_err.sel(L=common_leads)
    right_err = right_err.sel(L=common_leads)

    out_diff = []
    out_prob = []
    out_p = []
    out_left_better = []
    out_right_better = []

    for lead in [int(value) for value in common_leads]:
        print(f"    finite-ensemble comparison lead L={lead}")
        left = (
            left_err.sel(L=lead)
            .transpose("Y", "M", "lat", "lon")
            .astype("float32")
            .load()
            .values
        )
        right = (
            right_err.sel(L=lead)
            .transpose("Y", "M", "lat", "lon")
            .astype("float32")
            .load()
            .values
        )

        fixed = left if larger_side == "right" else right
        larger = right if larger_side == "right" else left
        # NaN-aware ensemble means over members: (Y, lat, lon).
        fixed_mean = _nanmean_preserve_missing(fixed, axis=1)

        fixed_rmse = []
        sampled_rmse = []
        for members in member_indices:
            sampled_mean = _nanmean_preserve_missing(larger[:, members], axis=1)
            # Score both systems on the same verification years: those where
            # both ensemble-mean errors are finite for this draw.
            shared = np.isfinite(fixed_mean) & np.isfinite(sampled_mean)
            fixed_rmse.append(np.sqrt(_nanmean_preserve_missing(
                np.where(shared, fixed_mean ** 2, np.nan), axis=0)))
            sampled_rmse.append(np.sqrt(_nanmean_preserve_missing(
                np.where(shared, sampled_mean ** 2, np.nan), axis=0)))
        fixed_rmse = np.asarray(fixed_rmse)
        sampled_rmse = np.asarray(sampled_rmse)

        if larger_side == "right":
            left_rmse, right_rmse = fixed_rmse, sampled_rmse
        else:
            left_rmse, right_rmse = sampled_rmse, fixed_rmse
        prob_left_lower = _finite_comparison_probability(left_rmse, right_rmse)
        # Mean paired difference over draws (each draw on its shared years).
        diff = _nanmean_preserve_missing(left_rmse - right_rmse, axis=0)

        p_two = (2.0 * np.minimum(prob_left_lower, 1.0 - prob_left_lower)).clip(0, 1)
        coords = {"lat": left_err["lat"].values, "lon": left_err["lon"].values}

        def as_lead(data):
            return xr.DataArray(
                np.asarray(data), dims=("lat", "lon"), coords=coords
            ).expand_dims(L=[lead])

        out_diff.append(as_lead(diff))
        out_prob.append(as_lead(prob_left_lower))
        out_p.append(as_lead(p_two))
        valid_prob = np.isfinite(prob_left_lower)
        out_left_better.append(as_lead(np.where(valid_prob, prob_left_lower >= 1.0 - alpha, np.nan)))
        out_right_better.append(as_lead(np.where(valid_prob, prob_left_lower <= alpha, np.nan)))

    ds_out = xr.Dataset(
        {
            "rmse_diff": xr.concat(out_diff, dim="L").astype("float32"),
            "prob_left_lower_rmse": xr.concat(out_prob, dim="L").astype("float32"),
            "p_two_sided_resampling": xr.concat(out_p, dim="L").astype("float32"),
            "left_better": xr.concat(out_left_better, dim="L").astype("float32"),
            "right_better": xr.concat(out_right_better, dim="L").astype("float32"),
        }
    )
    ds_out.attrs.update(
        resampling_method=(
            "Fixed smaller ensemble; larger ensemble sampled without replacement "
            "to matched size; years held fixed and restricted, per draw, to "
            "those where both ensemble-mean errors are finite"
        ),
        larger_ensemble_side=larger_side,
        left_ensemble_size=int(left_nmem),
        right_ensemble_size=int(right_nmem),
        matched_ensemble_size=int(matched_nmem),
        n_iterations=int(n_iterations),
        alpha=float(alpha),
        random_seed=int(seed),
        member_selection_checksum=member_indices_checksum(member_indices),
        interpretation=(
            "Finite-ensemble sensitivity following the ACC comparison method; "
            "limited verification years remain a major uncertainty"
        ),
    )
    return ds_out
