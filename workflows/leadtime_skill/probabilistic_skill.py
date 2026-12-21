"""Seasonal probabilistic skill: per-year score caches (1d) and regional summaries (2b).

The forecasts are the member-resolved seasonal anomalies the 1a notebooks
already cache (``<source>/leadtime_acc/prepared_skill/<realm>/<FIELD>``; land
keeps raw member values there and the fixed drift is removed here), verified
against the matching prepared observations
(``observations/leadtime_acc/prepared_skill/<realm>/<FIELD>``). Nothing is read
from the raw archive; run the 1a notebook for a field first.

Per source and start month the per-year scores of
:func:`esp_lab.probabilistic_skill.compute_probabilistic_scores` are cached as

    <source>/leadtime_prob/skill/<realm>/<FIELD>/
        <source>_init<MM>_<FIELD>_probskill_y<a>-<b>_ny<N>_clim_<c0>_<c1>_l1-8_<grid>[_detrend].nc

with the input files, their data identities and the method settings in the
attributes; a cache whose attributes no longer match is rebuilt in place.
The 1d notebooks produce the scores and skill maps; 2b reads the scores for
regional curves and paired differences without reopening the 1a inputs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import xarray as xr

from esp_lab import land_input_cache
from esp_lab import probabilistic_skill as ps
from esp_lab import stats
from esp_lab.case_coverage import case_init_years as coverage_init_years
from esp_lab.paths import diagnostic_dir, leadtime_acc_dir
from esp_lab.utils.filename_utils import source_init_prefix
from esp_lab.utils.netcdf_utils import atomic_to_netcdf
from workflows.leadtime_skill.regional_acc import _region_mask, natural_earth_land_mask

PROB_SKILL_VERSION = "probabilistic_skill_v1"
MODES = ("auto", "rebuild", "require")
LAND_REALM = "lnd"
_SPAN = re.compile(r"_y(\d{4})-(\d{4})_")
_COUNT = re.compile(r"_ny(\d+)_")
_FLOAT_VARIABLES = (
    "s2", "se", "total_var", "p_below", "p_above", "o_below", "o_above",
    "rps", "rps_clim", "crps", "crps_clim", "obs_rank", "acc", "obs_std",
)


# ---------------------------------------------------------------- locating 1a caches
def _covers(path: Path, years: tuple[int, int]) -> tuple[int, int] | None:
    match = _SPAN.search(path.name)
    if not match:
        return None
    span = int(match.group(1)), int(match.group(2))
    return span if span[0] <= years[0] and span[1] >= years[1] else None


def _has_start_years(path: Path, wanted: Sequence[int]) -> bool:
    with xr.open_dataset(path) as ds:
        return set(map(int, wanted)) <= set(map(int, ps.init_years(ds["Y"].values)))


def find_model_input(
    input_roots: Sequence[str | Path], tag: str, realm: str, field: str, init_month: int, *,
    years: tuple[int, int], climatology_years: tuple[int, int], grid: str,
    init_years: Sequence[int] | None = None,
) -> Path:
    """The 1a prepared forecast cache covering ``years`` (first root wins, then the narrowest span).

    ``init_years`` (non-contiguous start years, e.g. Reanalysis Feb/Aug) selects a
    cache holding every listed start year, preferring the fewest extra years.
    Atmosphere/ocean/ice use the ACC ("skill") prepared anomalies; land uses its
    analysis-ready member cache.
    """
    if init_years is not None:
        init_years = sorted({int(y) for y in init_years})
        years = (init_years[0], init_years[-1])
    prefix = source_init_prefix(tag, init_month)
    c0, c1 = climatology_years
    for root in input_roots:
        folder = leadtime_acc_dir(tag, "prepared_skill", realm, field, root=root)
        if realm == LAND_REALM:
            for path in sorted(folder.glob(f"{prefix}_{field}*_seasonal_{grid}_cell_centered.nc")):
                with xr.open_dataset(path) as ds:
                    y0 = int(ds.attrs.get("initialization_year_start", 0))
                    y1 = int(ds.attrs.get("initialization_year_end", 0))
                if y0 <= years[0] and y1 >= years[1] and (
                        init_years is None or _has_start_years(path, init_years)):
                    return path
            continue
        candidates = []
        pattern = f"{prefix}_{field}_seasonal_anomaly_y*-*_ny*_clim_{c0}_{c1}_m*_l*_{grid}_skill_*.nc"
        for path in folder.glob(pattern):
            span = _covers(path, years)
            if span:
                count = _COUNT.search(path.name)
                count = int(count.group(1)) if count else span[1] - span[0] + 1
                candidates.append((span[1] - span[0], count, [-ord(c) for c in path.name], path))
        for *_, path in sorted(candidates):
            if init_years is None or _has_start_years(path, init_years):
                return path
    wanted = (f"start years {', '.join(map(str, init_years))}" if init_years is not None
              else f"covering {years[0]}-{years[1]}")
    raise FileNotFoundError(
        f"No 1a prepared forecast for {tag} init{int(init_month):02d} {realm}/{field} "
        f"{wanted} ({grid}) under {list(map(str, input_roots))}; "
        f"run the 1a_{realm} notebook for {field} first."
    )


def find_observation_input(
    input_roots: Sequence[str | Path], realm: str, field: str, *, grid: str, product: str | None = None,
) -> Path:
    """The prepared observations 1a used for ``field`` (``product`` picks one of several)."""
    head = f"{product}_" if product else ""
    for root in input_roots:
        folder = leadtime_acc_dir("observations", "prepared_skill", realm, field, root=root)
        pattern = (f"{head}*{field}*_seasonal_{grid}_cell_centered.nc" if realm == LAND_REALM
                   else f"{head}*{field}_seasonal_{grid}_skill_*.nc")
        found = sorted(folder.glob(pattern))
        if len(found) > 1 and not product:
            raise ValueError(f"Several observation caches for {realm}/{field}: "
                             f"{[p.name for p in found]}; set the observation product")
        if found:
            return found[-1]
    raise FileNotFoundError(
        f"No prepared observations for {realm}/{field} ({grid}) under {list(map(str, input_roots))}; "
        f"run the 1a_{realm} notebook for {field} first."
    )


def load_forecast_and_observations(
    model_path: Path, obs_path: Path, *, realm: str, field: str,
    years: tuple[int, int], climatology_years: tuple[int, int], init_years: Sequence[int] | None = None,
):
    """Member anomalies ``F (Y, L, M, lat, lon)`` and observed anomalies ``O (Y, L, lat, lon)``.

    ``Y`` becomes the integer start year and ``verification_month`` (per lead)
    is attached for season labels. ``init_years`` keeps only those start years.
    """
    with xr.open_dataset(model_path) as model_ds:
        if realm == LAND_REALM:
            raw = model_ds[field].load()
            time = model_ds["time"].load()
            forecast, _ = stats.remove_drift(raw, time, *map(int, climatology_years))
        else:
            forecast = model_ds["anomaly"].load()
            time = model_ds["time"].load()
        model_attrs = dict(model_ds.attrs)
    with xr.open_dataset(obs_path) as obs_ds:
        if realm == LAND_REALM:
            observed = obs_ds[field].load()
            is_anomaly = str(obs_ds.attrs.get("reference_is_anomaly", "false")).lower() == "true"
        else:
            observed = obs_ds["observation"].load()
            is_anomaly = False
        obs_attrs = dict(obs_ds.attrs)

    start_years = ps.init_years(forecast["Y"].values)
    keep = (start_years >= years[0]) & (start_years <= years[1])
    if init_years is not None:
        keep &= np.isin(start_years, np.asarray(list(init_years), dtype=int))
    forecast = forecast.isel(Y=np.flatnonzero(keep)).transpose(*ps.FORECAST_DIMS)
    time = time.isel(Y=np.flatnonzero(keep)).transpose("Y", "L")
    O = ps.align_observations_to_hindcast(
        observed, time, climatology_years=climatology_years, is_anomaly=is_anomaly)
    O = O.transpose(*ps.OBSERVATION_DIMS)
    forecast, O = xr.align(forecast, O, join="exact", exclude={"M"})
    start = start_years[keep]
    month = xr.DataArray(
        [int(np.unique(time.isel(L=i).dt.month.values)[0]) for i in range(time.sizes["L"])],
        dims="L", coords={"L": forecast["L"]})
    forecast = forecast.assign_coords(Y=start, verification_month=month)
    O = O.assign_coords(Y=start, verification_month=month)
    return forecast, O, model_attrs, obs_attrs


# ---------------------------------------------------------------- per-year score caches
def probabilistic_skill_path(
    output_root: str | Path, tag: str, realm: str, field: str, init_month: int, *,
    years: tuple[int, int], climatology_years: tuple[int, int], grid: str, detrend: bool, nleads: int = 8,
    member_subsets: tuple[int, int] | None = None, n_years: int | None = None,
) -> Path:
    """Fixed cache name; ``member_subsets=(size, n)`` adds ``_m<size>x<n>`` (scores of member subsets).

    ``n_years`` is the start-year count for non-contiguous years (default: the full span).
    """
    c0, c1 = climatology_years
    subset_tag = f"_m{member_subsets[0]}x{member_subsets[1]}" if member_subsets else ""
    n_years = years[1] - years[0] + 1 if n_years is None else int(n_years)
    name = (
        f"{source_init_prefix(tag, init_month)}_{field}_probskill_y{years[0]}-{years[1]}_"
        f"ny{n_years}_clim_{c0}_{c1}_l1-{nleads}_{grid}{subset_tag}"
        f"{'_detrend' if detrend else ''}.nc"
    )
    return diagnostic_dir(tag, "leadtime_prob", "skill", realm, field, name, root=output_root)


def _input_identity(realm: str, attrs: Mapping, *, observation: bool = False) -> str:
    """Identity of a prepared input, as recorded in a probabilistic-skill cache.

    Land inputs use their whole preparation contract, so a changed conversion
    or month assignment rebuilds the scores; other realms keep the identity
    their preparation step records.
    """
    if realm == LAND_REALM:
        return land_input_cache.prepared_file_identity(attrs)
    if observation:
        return str(attrs.get("observation_data_identity", attrs.get("source_data_identity", "")))
    return str(attrs.get("source_data_identity", ""))


def _expected_attrs(*, tag, realm, field, init_month, years, climatology_years, grid, detrend, min_years,
                    lat_min_abs, model_path, obs_path, model_attrs, obs_attrs,
                    member_subsets=None, subset_seed=0, init_years=None) -> dict[str, str]:
    attrs = {
        "member_subsets": (f"{member_subsets[0]}x{member_subsets[1]}_seed{subset_seed}"
                           if member_subsets else "none"),
        "probabilistic_skill_version": PROB_SKILL_VERSION,
        "source": tag, "component": realm, "variable": field,
        "initialization_month": str(int(init_month)),
        "initialization_year_start": str(years[0]), "initialization_year_end": str(years[1]),
        "climatology_start_year": str(climatology_years[0]), "climatology_end_year": str(climatology_years[1]),
        "grid": grid, "detrend": str(int(bool(detrend))), "min_years": str(int(min_years)),
        "lat_min_abs": str(lat_min_abs if lat_min_abs is not None else "none"),
        "tercile_method": "loyo_rank_midtie_v1", "fair_scores": "ferro2008_ferro2014",
        "drift": "fixed_leadtime_climatology_from_1a",
        "trend": "ensemble_mean_linear_in_start_year" if detrend else "none",
        "model_input": model_path.name,
        "model_data_identity": _input_identity(realm, model_attrs),
        "observation_input": obs_path.name,
        "observation_data_identity": _input_identity(realm, obs_attrs, observation=True),
    }
    # Only non-contiguous start years add this key, so contiguous caches stay valid.
    if init_years is not None:
        attrs["initialization_years"] = ",".join(map(str, init_years))
    return attrs


def _is_current(path: Path, expected: Mapping[str, str]) -> bool:
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path) as ds:
            return all(str(ds.attrs.get(k)) == v for k, v in expected.items()) and "rps" in ds
    except (OSError, ValueError):
        return False


def _cache_years(
    years: tuple[int, int], init_years: Sequence[int] | None,
) -> tuple[tuple[int, int], list[int] | None]:
    if init_years is None:
        return years, None
    selected = sorted({int(year) for year in init_years})
    if not selected:
        raise ValueError("A probabilistic skill cache needs at least one start year.")
    span = (selected[0], selected[-1])
    return span, None if len(selected) == span[1] - span[0] + 1 else selected


def load_probabilistic_skill(
    output_root: str | Path, tag: str, realm: str, field: str, init_month: int, *,
    years: tuple[int, int], climatology_years: tuple[int, int], grid: str, detrend: bool,
    min_years: int, init_years: Sequence[int] | None = None, lat_min_abs: float | None = None,
    member_subsets: tuple[int, int] | None = None, obs_product: str | None = None,
) -> xr.Dataset:
    """Read the exact 1d score cache for these settings without locating or rebuilding its inputs."""
    years, sparse_years = _cache_years(years, init_years)
    path = probabilistic_skill_path(
        output_root, tag, realm, field, init_month, years=years, climatology_years=climatology_years,
        grid=grid, detrend=detrend, member_subsets=member_subsets,
        n_years=None if sparse_years is None else len(sparse_years),
    )
    run_first = f"Run 1d_{realm} for {field} with matching score settings first."
    if not path.is_file():
        raise FileNotFoundError(f"Probabilistic skill cache not found: {path}. {run_first}")
    expected = {
        "probabilistic_skill_version": PROB_SKILL_VERSION,
        "min_years": str(min_years),
        "lat_min_abs": str(lat_min_abs) if lat_min_abs is not None else "none",
        "initialization_years": None if sparse_years is None else ",".join(map(str, sparse_years)),
        "member_subsets": f"{member_subsets[0]}x{member_subsets[1]}_seed0" if member_subsets else "none",
    }
    with xr.open_dataset(path) as ds:
        mismatched = [
            f"{key} (expected {value!r}, found {ds.attrs.get(key)!r})"
            for key, value in expected.items() if ds.attrs.get(key) != value
        ]
        if obs_product and not ds.attrs.get("observation_input", "").startswith(f"{obs_product}_"):
            mismatched.append(f"observation_input (expected product {obs_product!r})")
        if mismatched:
            raise ValueError(f"Incompatible probabilistic skill cache: {path}. {', '.join(mismatched)}. {run_first}")
        return ds.load()


def produce_probabilistic_skill(
    *, tag: str, realm: str, field: str, init_month: int, years: tuple[int, int],
    climatology_years: tuple[int, int], grid: str, input_roots: Sequence[str | Path],
    output_root: str | Path, obs_product: str | None = None, detrend: bool = True,
    min_years: int = 10, lat_min_abs: float | None = None, mode: str = "auto",
    member_subset_size: int | None = None, n_member_subsets: int = 10, subset_seed: int = 0,
    init_years: Sequence[int] | None = None,
) -> xr.Dataset:
    """Load (or compute and cache) the per-year probabilistic scores of one source and start month.

    ``mode``: ``auto`` reuses a cache whose inputs and settings match and rebuilds
    otherwise; ``rebuild`` always recomputes; ``require`` fails instead of computing.
    ``lat_min_abs`` keeps only ``|lat| >= lat_min_abs`` (sea ice: the polar caps).
    ``member_subset_size`` rescores the system on ``n_member_subsets`` random
    subsets of that many members (e.g. 20-member CESM-SMYLE at the 10 members of
    E3SM); the scores gain a ``subset`` dimension. Drift and trend still come from
    the full ensemble. ``init_years`` scores only those (non-contiguous) start
    years, e.g. the Reanalysis Feb/Aug starts; ``years`` then becomes their span.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    subsets = (int(member_subset_size), int(n_member_subsets)) if member_subset_size else None
    if init_years is not None and not len(init_years):
        raise ValueError(f"No start years for {tag} init{int(init_month):02d}")
    years, init_years = _cache_years((int(years[0]), int(years[1])), init_years)
    climatology_years = (int(climatology_years[0]), int(climatology_years[1]))
    model_path = find_model_input(input_roots, tag, realm, field, init_month, years=years,
                                  climatology_years=climatology_years, grid=grid, init_years=init_years)
    obs_path = find_observation_input(input_roots, realm, field, grid=grid, product=obs_product)
    with xr.open_dataset(model_path) as m, xr.open_dataset(obs_path) as o:
        model_attrs, obs_attrs = dict(m.attrs), dict(o.attrs)
    expected = _expected_attrs(
        tag=tag, realm=realm, field=field, init_month=init_month, years=years,
        climatology_years=climatology_years, grid=grid, detrend=detrend, min_years=min_years,
        lat_min_abs=lat_min_abs, model_path=model_path, obs_path=obs_path,
        model_attrs=model_attrs, obs_attrs=obs_attrs, member_subsets=subsets, subset_seed=subset_seed,
        init_years=init_years)
    path = probabilistic_skill_path(output_root, tag, realm, field, init_month, years=years,
                                    climatology_years=climatology_years, grid=grid, detrend=detrend,
                                    member_subsets=subsets,
                                    n_years=None if init_years is None else len(init_years))
    if mode != "rebuild" and _is_current(path, expected):
        print(f"Reusing probabilistic skill: {path}")
        with xr.open_dataset(path) as ds:
            return ds.load()
    if mode == "require":
        raise FileNotFoundError(f"Probabilistic skill cache missing or stale: {path}")

    print(f"Computing probabilistic skill: {tag} init{int(init_month):02d} {realm}/{field}"
          + (f" ({subsets[1]} subsets of {subsets[0]} members)" if subsets else ""))
    F, O, _, _ = load_forecast_and_observations(
        model_path, obs_path, realm=realm, field=field, years=years, climatology_years=climatology_years,
        init_years=init_years)
    if lat_min_abs is not None:
        keep = np.flatnonzero(np.abs(F["lat"].values) >= float(lat_min_abs))
        F, O = F.isel(lat=keep), O.isel(lat=keep)
    if detrend:
        Fa, Oa = ps.detrend_ensemble(F, O, x=F["Y"].values)
    else:
        common = F.mean("M", skipna=True).notnull() & O.notnull()
        Fa, Oa = F.where(common), O.where(common)
    if subsets:
        draws = ps.member_subsets(F.sizes["M"], subsets[0], subsets[1], seed=subset_seed)
        per_draw = [ps.compute_probabilistic_scores(Fa.isel(M=idx), Oa, min_years=min_years) for idx in draws]
        scores = xr.concat(per_draw, dim=ps.SUBSET_DIM, data_vars="all", coords="minimal", compat="override")
        scores = scores.assign_coords({ps.SUBSET_DIM: np.arange(len(draws))})
        scores["subset_members"] = ((ps.SUBSET_DIM, "subset_member"), np.stack(draws))
        # Year-independent fields are identical across draws except the subset ensemble-mean ACC.
        scores["acc"] = scores["acc"].mean(ps.SUBSET_DIM)
        for name in ("obs_std", "n_years"):
            scores[name] = scores[name].isel({ps.SUBSET_DIM: 0}, drop=True)
        member_count = subsets[0]
    else:
        scores = ps.compute_probabilistic_scores(Fa, Oa, min_years=min_years)
        member_count = F.sizes["M"]
    scores = scores.assign_coords(verification_month=F["verification_month"])
    scores["n_members"] = scores["n_members"].astype("int8")
    scores.attrs.update(expected)
    scores.attrs["ensemble_member_count"] = str(member_count)
    scores.attrs["source_ensemble_member_count"] = str(F.sizes["M"])
    encoding = {name: {"dtype": "float32", "zlib": True, "complevel": 1}
                for name in _FLOAT_VARIABLES if name in scores}
    atomic_to_netcdf(scores, path, encoding=encoding)
    print(f"Wrote {path}")
    return scores


# ---------------------------------------------------------------- domains and area scores
def area_weights(template: xr.DataArray) -> xr.DataArray:
    """cos(latitude) weights on the (lat, lon) grid of ``template``."""
    return (np.cos(np.deg2rad(template["lat"])) * xr.ones_like(template["lon"])).transpose("lat", "lon")


def region_keep(template: xr.DataArray, spec: Mapping[str, object], land_mask: xr.DataArray | None = None):
    """Boolean (lat, lon) mask for the caller's region bounds and surface mask."""
    keep = _region_mask(template, spec["bounds"])
    if spec.get("mask") in {"land", "ocean"}:
        if land_mask is None:
            land_mask = natural_earth_land_mask(template)
        land_mask = land_mask.astype(bool).transpose("lat", "lon")
        keep = keep & (land_mask if spec["mask"] == "land" else ~land_mask)
    return keep


def weak_variability_keep(scores: xr.Dataset, min_obs_std: float | None) -> xr.DataArray | None:
    """(L, lat, lon) cells whose detrended observed standard deviation reaches ``min_obs_std``."""
    if not min_obs_std:
        return None
    return scores["obs_std"] >= float(min_obs_std)


def common_valid(scores_by_key: Mapping[object, xr.Dataset]) -> xr.DataArray:
    """(L, lat, lon) cells scored by every source and start month (fair area comparisons).

    Different start months verify different seasons, so the domain is taken per
    lead position across all entries.
    """
    masks = [ds["rps"].notnull().any([d for d in ds["rps"].dims if d not in ("L", "lat", "lon")])
             for ds in scores_by_key.values()]
    return xr.concat(xr.align(*masks, join="exact"), dim="entry").all("entry")


def regional_scores(
    scores: xr.Dataset, regions: Mapping[str, Mapping[str, object]], *,
    keep: xr.DataArray | None = None, land_mask: xr.DataArray | None = None,
) -> xr.Dataset:
    """Area-pooled scores (RPSS, CRPSS, ROCSS upper/lower, spread ratio) per region and lead."""
    weights = area_weights(scores)
    out = []
    for name, spec in regions.items():
        cell = region_keep(scores, spec, land_mask)
        w = weights.where(cell, 0.0)
        masked = ps.mask_by(scores, keep) if keep is not None else scores
        out.append(ps.pooled_scores(masked, w).expand_dims(region=[name]))
    return xr.concat(out, dim="region")


def regional_yearly_sums(
    scores: xr.Dataset, spec: Mapping[str, object], *,
    keep: xr.DataArray | None = None, land_mask: xr.DataArray | None = None,
) -> xr.Dataset:
    """Per-(Y, L) area sums of one region, for start-year bootstraps of area scores."""
    weights = area_weights(scores).where(region_keep(scores, spec, land_mask), 0.0)
    masked = ps.mask_by(scores, keep) if keep is not None else scores
    return ps.yearly_area_sums(masked, weights)


# ---------------------------------------------------------------- notebook orchestration
def map_products(
    scores_by_key: Mapping[tuple[str, int], xr.Dataset], *, n_boot: int = 200, alpha: float = 0.1,
    seed: int = 0, land_mask: xr.DataArray | None = None, region: Mapping[str, object] | None = None,
):
    """Per-key score maps, significance masks and area-pooled values.

    RPSS/CRPSS are significant where the ``alpha`` quantile of a start-year
    bootstrap exceeds 0 (one-sided); ROCSS where the Mann-Whitney p-value is
    below ``alpha``. Area values pool all mapped cells of ``region`` (default:
    every cell) with cos-latitude weights.
    """
    maps, significance, area = {}, {}, {}
    for key, scores in scores_by_key.items():
        maps[key] = ps.score_maps(scores)
        sig = {}
        for metric, (num, den) in (("rpss", ("rps", "rps_clim")), ("crpss", ("crps", "crps_clim"))):
            # Member subsets: resample start years of the subset-mean per-year scores.
            score, ref = (scores[v].mean(ps.SUBSET_DIM) if ps.SUBSET_DIM in scores[v].dims else scores[v]
                          for v in (num, den))
            low = ps.bootstrap_skill_map(score, ref, n=n_boot, seed=seed, q=(100 * alpha,))
            sig[metric] = (low.isel(q=0) > 0).transpose("L", "lat", "lon")
        for event in ps.TERCILE_EVENTS:
            sig[f"rocss_{event}"] = maps[key][f"rocss_{event}_pval"] < alpha
        significance[key] = sig
        weights = area_weights(scores)
        if region is not None:
            weights = weights.where(region_keep(scores, region, land_mask), 0.0)
        area[key] = ps.pooled_scores(scores, weights)
    return maps, significance, area


def jointly_valid(A: xr.Dataset, B: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
    """Two systems' scores on their common start years, each area-sum term kept only
    where both systems have its numerator and denominator in that year and cell.

    A cell valid in some years for both systems (``common_valid``) can still be
    scored by only one of them in a given year; pooling such sums would compare
    different samples under the same start-year label.
    """
    A, B = ps.common_years(A, B)
    A, B = xr.align(A, B, join="exact")
    A, B = A.copy(), B.copy()
    for num, den in ps.AREA_SUM_TERMS.values():
        keep = A[num].notnull() & A[den].notnull() & B[num].notnull() & B[den].notnull()
        for term in (num, den):
            A[term] = A[term].where(keep)
            B[term] = B[term].where(keep)
    return A, B


def paired_differences(
    scores_by_key: Mapping[tuple[str, int], xr.Dataset], pairs: Sequence[tuple[str, str]],
    region: Mapping[str, object], *, metrics: Sequence[str] = ("rpss", "crpss", "spread_ratio"),
    n_boot: int = 1000, block: int = 1, seed: int = 0, land_mask: xr.DataArray | None = None,
) -> dict[tuple[str, str, int], dict[str, np.ndarray]]:
    """2.5/50/97.5 percentiles of area-score differences A - B, paired year by year and cell by cell
    (:func:`jointly_valid`)."""
    out = {}
    months = sorted({m for _, m in scores_by_key})
    for a, b in pairs:
        for month in months:
            if (a, month) not in scores_by_key or (b, month) not in scores_by_key:
                continue
            A, B = jointly_valid(scores_by_key[(a, month)], scores_by_key[(b, month)])
            sums_a = regional_yearly_sums(A, region, land_mask=land_mask)
            sums_b = regional_yearly_sums(B, region, land_mask=land_mask)
            out[(a, b, month)] = {
                metric: ps.paired_bootstrap(lambda s, m=metric: ps.area_skill(s, m), sums_a, sums_b,
                                            n=n_boot, block=block, seed=seed)
                for metric in metrics
            }
    return out


def acc_consistency(
    scores_by_key: Mapping[tuple[str, int], xr.Dataset], systems: Mapping[str, str], *,
    realm: str, field: str, input_roots: Sequence[str | Path],
) -> list[dict[str, object]]:
    """Ensemble-mean ACC of the probabilistic inputs against the 1a skill file of the same years.

    Both detrend linearly in start year, so the values should agree to rounding;
    a large difference means the two notebooks scored different data.
    """
    rows = []
    for (label, month), scores in scores_by_key.items():
        if ps.SUBSET_DIM in scores.dims:
            continue  # member subsets have a different ensemble mean than the 1a ensemble
        y0, y1 = scores.attrs["initialization_year_start"], scores.attrs["initialization_year_end"]
        n_years = scores.sizes["Y"]
        grid = scores.attrs.get("grid", "")
        match = None
        for root in input_roots:
            folder = leadtime_acc_dir(systems[label], "skill", realm, field, root=root)
            for path in sorted(folder.glob(f"*init{int(month):02d}*detrend.nc")):
                if "overlap" in path.name:
                    continue
                count = _COUNT.search(path.name)
                if f"y{y0}-{y1}" in path.name and (count is None or int(count.group(1)) == n_years):
                    match = path
                    break
                # Land skill files are named by verification years; their start years are an attribute.
                with xr.open_dataset(path) as ds:
                    if (ds.attrs.get("initialization_years") == f"{y0}-{y1}"
                            and str(ds.attrs.get("target_grid", "")).startswith(grid)):
                        match = path
                        break
            if match:
                break
        row = {"system": label, "init": month, "1a_file": match.name if match else "not found"}
        if match:
            with xr.open_dataset(match) as ref:
                corr = ref["corr"].load()
            acc = scores["acc"]
            leads = np.intersect1d(corr["L"].values, acc["L"].values)
            if "lat" in corr.dims and corr.sizes["lat"] != acc.sizes["lat"]:
                corr = corr.sel(lat=acc["lat"], method="nearest")
            corr, acc = corr.sel(L=leads), acc.sel(L=leads)
            if corr.shape == acc.shape:
                diff = np.abs(acc.values - corr.values)
                row.update(max_abs_diff=float(np.nanmax(diff)), cells=int(np.isfinite(diff).sum()))
        rows.append(row)
    return rows


__all__ = [
    "PROB_SKILL_VERSION", "acc_consistency", "area_weights", "common_valid", "coverage_init_years",
    "find_model_input", "find_observation_input", "load_forecast_and_observations", "map_products",
    "paired_differences", "probabilistic_skill_path", "produce_probabilistic_skill", "region_keep",
    "regional_scores", "regional_yearly_sums", "weak_variability_keep",
]
