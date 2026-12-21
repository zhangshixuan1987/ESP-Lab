"""Reusable monthly gridded ACC/nRMSE cache production."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import xarray as xr

from esp_lab import data_access_e3sm, data_access_obs, land_input_cache, land_skill, stats
from esp_lab.leadtime_prepared_cache import cache_status
from esp_lab.leadtime_skill_cache import canonical_json
from esp_lab.leadtime_workflow import compute_monthly_skill_lead_range, select_lead_range
from esp_lab.paths import leadtime_acc_dir
from esp_lab.utils import regrid_utils as regrid
from esp_lab.utils.netcdf_utils import atomic_to_netcdf, load_netcdf
from esp_lab.utils.unit_conversion import conversion_versions
from esp_lab.utils.filename_utils import source_init_prefix


MONTHLY_SKILL_VARIABLES = (
    "corr", "pval", "rmse", "msss", "rpc", "sig_obs", "sig_sig", "sig_tot", "s2t",
)


DEFAULT_MONTHLY_LEADS = (1, 24)
OPTIONAL_MONTHLY_SETTINGS = ("lead_start", "lead_end", "observations_are_anomalies")


def monthly_skill_settings(
    *, climatology_years, lead_start, lead_end, detrend, observations_are_anomalies,
) -> dict[str, object]:
    """Score-affecting settings recorded in, and checked against, the cache.

    ``detrend`` and the climatology years use the attribute names the callers
    already store. The lead range and the anomaly flag are recorded only when
    they differ from the defaults (L=1..24, anomalies computed here), so caches
    written before these keys existed remain valid for the default settings.
    """
    settings: dict[str, object] = {
        "detrend": int(bool(detrend)),
        "climatology_year_start": int(climatology_years[0]),
        "climatology_year_end": int(climatology_years[1]),
    }
    if (int(lead_start), int(lead_end)) != DEFAULT_MONTHLY_LEADS:
        settings["lead_start"] = int(lead_start)
        settings["lead_end"] = int(lead_end)
    if observations_are_anomalies:
        settings["observations_are_anomalies"] = 1
    return settings


def produce_monthly_skill_cache(
    model_anomaly: xr.DataArray,
    valid_time: xr.DataArray,
    observations: xr.DataArray,
    *,
    climatology_years: tuple[int, int],
    cache_path: str | Path,
    expected_attrs: Mapping[str, object],
    force_compute: bool = False,
    lead_start: int = 1,
    lead_end: int | None = None,
    detrend: bool = True,
    observations_are_anomalies: bool = False,
    write_options: Mapping | None = None,
) -> xr.Dataset:
    """Reuse or create a monthly gridded skill product with ``L=1..24``.

    Callers own input preparation: model data must already be monthly and
    lead-dependent-drift-corrected, while observations remain monthly fields.
    This keeps the atmospheric and land archive conventions in their separate
    drivers while guaranteeing one ACC/nRMSE cache contract.
    """
    path = Path(cache_path)
    attrs = {
        **expected_attrs,
        **monthly_skill_settings(
            climatology_years=climatology_years,
            lead_start=lead_start,
            lead_end=int(model_anomaly.sizes["L"]) if lead_end is None else lead_end,
            detrend=detrend,
            observations_are_anomalies=observations_are_anomalies,
        ),
        "frequency": "monthly",
        "cache_kind": "monthly_skill_v1",
    }
    compatible, _ = cache_status(
        path, expected_attrs=attrs, required_variables=MONTHLY_SKILL_VARIABLES
    )
    if compatible:
        # A default request must not take a cache that records a non-default
        # optional setting (absent keys mean the default).
        with xr.open_dataset(path) as dataset:
            compatible = not any(
                key in dataset.attrs and key not in attrs
                for key in OPTIONAL_MONTHLY_SETTINGS
            )
    if compatible and not force_compute:
        return load_netcdf(path)

    start, end = map(int, climatology_years)
    model, time = select_lead_range(
        model_anomaly, valid_time, lead_start,
        int(model_anomaly.sizes["L"]) if lead_end is None else lead_end,
    )
    # Leads whose target calendar month never occurs in the reference (e.g.
    # C3S SWE has no June-September fields) cannot be verified; keep them in
    # the L=1..24 contract as missing values instead of failing the product.
    reference_months = set(np.unique(observations["time"].dt.month.values).tolist())
    lead_months = time.dt.month.max("Y").values
    keep = [i for i, month in enumerate(lead_months)
            if np.isfinite(month) and int(month) in reference_months]
    if not keep:
        raise ValueError("No monthly lead has a target month present in the reference data.")
    skill = compute_monthly_skill_lead_range(
        model.isel(L=keep), time.isel(L=keep), observations, str(start), str(end),
        lead_start=1, lead_end=len(keep), resamp=0,
        detrend=detrend, is_anomaly=observations_are_anomalies,
    )
    if len(keep) < model.sizes["L"]:
        skipped = [int(v) for i, v in enumerate(model["L"].values) if i not in keep]
        skill = skill.reindex(L=model["L"].values)
        attrs = {**attrs, "unverifiable_leads": ",".join(map(str, skipped))}
    skill = skill.assign_attrs(attrs).compute()
    if not {"L", "lat", "lon"}.issubset(skill["corr"].dims):
        raise ValueError("Monthly skill must contain corr(L, lat, lon).")
    atomic_to_netcdf(skill, path, **dict(write_options or {}))
    return skill


def _skill_attrs(
    *, field: str, source_tag: str, init_month: int,
    initialization_years: tuple[int, int], climatology_years: tuple[int, int],
    reference_product: str, reference_variable: str, target_grid: str = "5x5deg",
) -> dict[str, object]:
    return {
        "field": field,
        "source_tag": source_tag,
        "initialization_month": int(init_month),
        "initialization_year_start": int(initialization_years[0]),
        "initialization_year_end": int(initialization_years[1]),
        "climatology_year_start": int(climatology_years[0]),
        "climatology_year_end": int(climatology_years[1]),
        "reference_product": reference_product,
        "reference_variable": reference_variable,
        "lead_units": "months",
        "regridding_method": "conservative",
        "target_grid": target_grid,
        "detrend": 1,
    }


def _monthly_path(
    root: str | Path, source_tag: str, cache_realm: str, field: str,
    init_month: int, years: tuple[int, int], grid_token: str = "", *,
    climatology_years: tuple[int, int] = (1981, 2010), nlead: int = 24,
) -> Path:
    """Fixed, readable file name built from the start years, climatology and leads.

    Different start-year spans, climatologies or lead counts get different
    files instead of overwriting one another.
    """
    directory = leadtime_acc_dir(
        source_tag, "skill_monthly", cache_realm, field, root=Path(root)
    )
    year_start, year_end = (int(year) for year in years)
    clim_start, clim_end = (int(year) for year in climatology_years)
    return directory / (
        f"{source_init_prefix(source_tag, init_month)}_{field}_monthly_skill_"
        f"y{year_start}-{year_end}_clim{clim_start}-{clim_end}_l1-{int(nlead)}"
        f"{grid_token}_detrend.nc"
    )


def _grid_names(grid_degrees: float) -> tuple[str, str]:
    """Cache attribute and file-name token for the target grid (5 deg has no token)."""
    degrees = float(grid_degrees)
    label = f"{degrees:g}x{degrees:g}deg"
    return label, "" if degrees == 5.0 else f"_{label}"


def _cache_is_current(
    path: Path, attrs: Mapping[str, object], provenance: Mapping[str, str] | None = None,
) -> bool:
    """True when the cache records these settings and this ``provenance``
    (input data and sampling). A cache that does not record a value is
    rebuilt, never assumed to match."""
    expected = {
        **attrs, **dict(provenance or {}),
        "frequency": "monthly", "cache_kind": "monthly_skill_v1",
    }
    compatible, _ = cache_status(
        path, expected_attrs=expected, required_variables=MONTHLY_SKILL_VARIABLES
    )
    return compatible


def _conversion_attrs(*converters) -> dict[str, str]:
    """Versions of the unit conversions a cache used; added only when a versioned
    conversion is in use, so caches of other fields stay valid."""
    versions = conversion_versions(*converters)
    return {"model_conversion": versions} if versions else {}


def _provenance(**values: object) -> dict[str, str]:
    return {f"input_{key}": str(value) for key, value in values.items()}


def _on_grid(data: xr.DataArray, target: xr.Dataset, *, field: str) -> xr.DataArray:
    if land_input_cache.is_target_grid(data, target):
        return data.copy()
    mapper = regrid.make_regridder(
        data.to_dataset(name=field), target, method="conservative", periodic=True
    )
    return mapper(data).rename(field)


def _observation_source(cfg: Mapping[str, object], observation_root: str | Path) -> str:
    """Identity of the reference data :func:`_open_reference` reads."""
    location = cfg.get("obs_path_pattern") or Path(observation_root).resolve()
    return f"{location}:{cfg['obs_product']}:{cfg['obs_year_start']}-{cfg['obs_year_end']}"


def _open_reference(cfg: Mapping[str, object], field: str, observation_root: str | Path) -> xr.Dataset:
    """Monthly reference dataset for ``field`` (explicit pattern or obs-root product)."""
    window = dict(
        start_year=str(cfg["obs_year_start"]), end_year=str(cfg["obs_year_end"]),
        chunks={"time": 24, "lat": 90, "lon": 180},
    )
    if cfg.get("obs_path_pattern"):
        obs = data_access_obs.get_monthly_data_from_pattern(
            str(cfg["obs_path_pattern"]), str(cfg["obs_variable"]), **window
        )
    else:
        obs = data_access_obs.get_monthly_data(
            obs_dir=str(observation_root), product=str(cfg["obs_product"]), field=field,
            field_map={field: str(cfg["obs_variable"])}, **window,
        )
    if str(cfg["obs_variable"]) not in obs:
        obs.close()
        raise KeyError(f"Observation dataset does not contain {cfg['obs_variable']!r}")
    return obs


def build_smyle_monthly_skill_caches(
    *, field: str, variable_config: Mapping[str, object], benchmark_dir: str | Path,
    diagnostic_root: str | Path, observation_root: str | Path, year_end: int,
    force_compute: bool = False, initialization_year_start: int = 1980,
    initialization_months: Sequence[int] = (5, 11),
    climatology_years: tuple[int, int] = (1981, 2010),
    nens: int = 20, nlead: int = 24, cache_realm: str = "atm", grid_degrees: float = 5.0,
) -> list[Path]:
    """Monthly CESM-SMYLE skill caches from the gridded monthly benchmarks.

    Same reference, grid, drift removal, detrending and cache contract as the
    E3SM monthly caches. ``variable_config`` adds ``smyle_field`` (benchmark
    field, e.g. ``TS`` for SST) and ``smyle_convert`` to the observation keys.
    """
    from esp_lab import data_access_cesm_smyle as smyle_access

    cfg = dict(variable_config)
    smyle_field = str(cfg.get("smyle_field", field))
    smyle_convert = cfg.get("smyle_convert") or (lambda data: data)
    years = np.arange(int(initialization_year_start), int(year_end) + 1)
    target = regrid.make_latlon_grid(float(grid_degrees), float(grid_degrees))
    grid_name, grid_token = _grid_names(grid_degrees)
    obs = _open_reference(cfg, field, observation_root)
    try:
        obs_name = str(cfg["obs_variable"])
        obs_ready = cfg["obs_convert"](_on_grid(obs[obs_name], target, field=obs_name))
        outputs: list[Path] = []
        for init_month in map(int, initialization_months):
            attrs = _skill_attrs(
                field=field, source_tag="CESM-SMYLE", init_month=init_month,
                initialization_years=(int(years[0]), int(years[-1])),
                climatology_years=climatology_years,
                reference_product=str(cfg["obs_product"]), reference_variable=obs_name,
                target_grid=grid_name,
            ) | _conversion_attrs(smyle_convert)
            path = _monthly_path(diagnostic_root, "CESM-SMYLE", cache_realm, field,
                                 init_month, (int(years[0]), int(years[-1])), grid_token,
                                 climatology_years=climatology_years, nlead=int(nlead))
            provenance = _provenance(
                observation=_observation_source(cfg, observation_root),
                model=Path(benchmark_dir).resolve(), members=int(nens), nlead=int(nlead),
                model_variable=smyle_field,
            )
            if not force_compute and _cache_is_current(path, attrs, provenance):
                print(f"Reusing monthly skill cache: {path}")
                outputs.append(path)
                continue
            print(f"Building monthly skill cache: CESM-SMYLE, init={init_month:02d}, field={field}")
            monthly = smyle_access.load_benchmark(
                field=smyle_field, init_month=init_month, benchmark_dir=benchmark_dir,
                nens=int(nens), nlead=int(nlead), freq="mon",
            )
            try:
                start_years = np.asarray([int(str(value)[:4]) for value in monthly["Y"].values])
                monthly = monthly.isel(Y=np.flatnonzero((start_years >= years[0]) & (start_years <= years[-1])))
                model = smyle_convert(_on_grid(monthly[smyle_field].rename(field), target, field=field))
                anomaly, _ = stats.remove_drift(model, monthly["time"], *map(int, climatology_years))
                produce_monthly_skill_cache(
                    anomaly, monthly["time"], obs_ready,
                    climatology_years=climatology_years, cache_path=path,
                    expected_attrs={**attrs, **provenance}, force_compute=True,
                    lead_start=1, lead_end=int(nlead), detrend=True,
                ).close()
                outputs.append(path)
            finally:
                monthly.close()
        return outputs
    finally:
        obs.close()


def build_atmospheric_monthly_skill_caches(
    *, field: str, source_tags: Mapping[str, str], cases: Mapping[str, Mapping],
    variable_config: Mapping[str, object], diagnostic_root: str | Path,
    raw_model_root: str | Path, observation_root: str | Path,
    year_end: int, force_compute: bool = False,
    initialization_year_start: int = 1980,
    initialization_months: Sequence[int] = (5, 11),
    climatology_years: tuple[int, int] = (1981, 2010),
    members: Sequence[str] = tuple(f"EN{i:02d}" for i in range(10)),
    nlead: int = 24, cache_realm: str = "atm", grid_degrees: float = 5.0,
) -> list[Path]:
    """Build independent monthly atmosphere/ocean/sea-ice skill caches.

    Every archive and variable choice is supplied by the calling driver.  The
    function therefore contains reusable processing only and has no notebook
    dependency.  Optional ``variable_config`` keys:

    * ``obs_path_pattern``: read the reference from an explicit file or glob
      (e.g. EN4 yearly files) instead of ``obs_product`` under the obs root.
    * ``pre_regrid_convert``: callable applied to the model field on its
      archive grid before regridding (e.g. OHC700 J -> J m-2).
    """
    cfg = dict(variable_config)
    required = {
        "obs_product", "obs_variable", "obs_year_start", "obs_year_end",
        "model_convert", "obs_convert",
    }
    missing_cfg = required - set(cfg)
    if missing_cfg:
        raise ValueError(f"Monthly configuration for {field} lacks {sorted(missing_cfg)}")
    case_by_tag = {str(value["cache_tag"]): value for value in cases.values()}
    unknown = set(source_tags.values()) - set(case_by_tag)
    if unknown:
        raise ValueError(f"No E3SM case configuration for source tags {sorted(unknown)}")

    years = np.arange(int(initialization_year_start), int(year_end) + 1)
    target = regrid.make_latlon_grid(float(grid_degrees), float(grid_degrees))
    grid_name, grid_token = _grid_names(grid_degrees)
    obs = _open_reference(cfg, field, observation_root)
    pre_regrid_convert = cfg.get("pre_regrid_convert") or (lambda data: data)
    # Both choose the raw data read below, so both are part of the cache identity.
    model_name = str(cfg.get("model_variable", field))
    model_realm = str(cfg.get("model_realm", "atm"))
    try:
        obs_name = str(cfg["obs_variable"])
        obs_ready = cfg["obs_convert"](_on_grid(obs[obs_name], target, field=obs_name))
        outputs: list[Path] = []
        for source_tag in source_tags.values():
            case = case_by_tag[source_tag]
            for init_month in map(int, initialization_months):
                attrs = _skill_attrs(
                    field=field, source_tag=source_tag, init_month=init_month,
                    initialization_years=(int(years[0]), int(years[-1])),
                    climatology_years=climatology_years,
                    reference_product=str(cfg["obs_product"]),
                    reference_variable=obs_name, target_grid=grid_name,
                ) | _conversion_attrs(pre_regrid_convert, cfg["model_convert"])
                path = _monthly_path(
                    diagnostic_root, source_tag, cache_realm, field,
                    init_month, (int(years[0]), int(years[-1])), grid_token,
                    climatology_years=climatology_years, nlead=int(nlead),
                )
                provenance = _provenance(
                    observation=_observation_source(cfg, observation_root),
                    model=Path(raw_model_root).resolve() / str(case["case_prefix"]),
                    members=",".join(members), nlead=int(nlead),
                    model_variable=model_name, model_realm=model_realm,
                )
                if not force_compute and _cache_is_current(path, attrs, provenance):
                    print(f"Reusing monthly skill cache: {path}")
                    outputs.append(path)
                    continue
                print(
                    f"Building monthly skill cache: {source_tag}, "
                    f"init={init_month:02d}, field={field}"
                )
                monthly = data_access_e3sm.get_monthly_data(
                    data_dir=str(raw_model_root),
                    case_prefix=str(case["case_prefix"]), members=list(members),
                    init_tags=data_access_e3sm.build_init_tags(years, init_month),
                    field=model_name, nlead=int(nlead),
                    chunks={}, realm=model_realm,
                    grid="180x360_aave", freq="monthly", ts_split="2yr",
                    engine="netcdf4", require_all_members=True,
                    verify_field_name=True, verify_coverage=True,
                )
                try:
                    model = pre_regrid_convert(monthly[model_name]).rename(field)
                    model = cfg["model_convert"](_on_grid(model, target, field=field))
                    anomaly, _ = stats.remove_drift(
                        model, monthly["time"], *map(int, climatology_years)
                    )
                    produce_monthly_skill_cache(
                        anomaly, monthly["time"], obs_ready,
                        climatology_years=climatology_years, cache_path=path,
                        expected_attrs={**attrs, **provenance}, force_compute=True,
                        lead_start=1, lead_end=int(nlead), detrend=True,
                    ).close()
                    outputs.append(path)
                finally:
                    monthly.close()
        return outputs
    finally:
        obs.close()


def _load_land_reference(
    cfg: Mapping[str, object], field: str,
    depth_range_m: tuple[float, float] | None,
) -> tuple[xr.Dataset, xr.DataArray]:
    paths = land_input_cache.resolve_reference_files(str(cfg["path"]))
    source = (
        xr.open_mfdataset([str(path) for path in paths], combine="by_coords")
        if len(paths) > 1 else xr.open_dataset(paths[0])
    )
    variable = str(cfg["variable"])
    if variable not in source:
        source.close()
        raise KeyError(f"Land reference does not contain {variable!r}")
    data = land_skill.assign_nominal_months(
        land_input_cache.standardize_reference_coordinates(source[variable]),
        cfg.get("product"),
    )
    data = (data * float(cfg.get("scale", 1.0)) + float(cfg.get("offset", 0.0))).rename(field)
    if cfg.get("mask_negative_categorical_flags", False):
        data = land_skill.mask_c3s_swe_flags(data)
    data.attrs["units"] = str(cfg["output_units"])
    if field == "H2OSOI":
        represented = cfg.get("represented_depth_range_m")
        if represented is None or depth_range_m is None or not np.allclose(
            represented, depth_range_m, rtol=0.0, atol=1e-6
        ):
            source.close()
            raise ValueError("Reference and requested H2OSOI depth intervals differ")
        data.attrs.update(depth_top_m=depth_range_m[0], depth_bottom_m=depth_range_m[1])
    return source, data


def build_land_monthly_skill_caches(
    *, field: str, source_tags: Mapping[str, str], cases: Mapping[str, Mapping],
    reference_config: Mapping[str, object], diagnostic_root: str | Path,
    raw_model_root: str | Path, year_end: int, force_compute: bool = False,
    initialization_year_start: int = 1980,
    initialization_months: Sequence[int] = (5, 11),
    climatology_years: tuple[int, int] = (1981, 2010),
    members: Sequence[str] = tuple(f"EN{i:02d}" for i in range(10)),
    nlead: int = 24, depth_range_m: tuple[float, float] | None = None,
    cache_realm: str = "lnd",
) -> list[Path]:
    """Build independent monthly land skill caches from raw model/reference data."""
    case_by_tag = {str(value["cache_tag"]): value for value in cases.values()}
    unknown = set(source_tags.values()) - set(case_by_tag)
    if unknown:
        raise ValueError(f"No E3SM case configuration for source tags {sorted(unknown)}")
    years = np.arange(int(initialization_year_start), int(year_end) + 1)
    target = land_input_cache.target_grid(5.0, 5.0)
    source, reference = _load_land_reference(reference_config, field, depth_range_m)
    try:
        reference = _on_grid(reference, target, field=field)
        outputs: list[Path] = []
        for source_tag in source_tags.values():
            case = case_by_tag[source_tag]
            for init_month in map(int, initialization_months):
                attrs = _skill_attrs(
                    field=field, source_tag=source_tag, init_month=init_month,
                    initialization_years=(int(years[0]), int(years[-1])),
                    climatology_years=climatology_years,
                    reference_product=str(reference_config["product"]),
                    reference_variable=str(reference_config["variable"]),
                )
                path = _monthly_path(
                    diagnostic_root, source_tag, cache_realm, field,
                    init_month, (int(years[0]), int(years[-1])),
                    climatology_years=climatology_years, nlead=int(nlead),
                )
                provenance = _provenance(
                    observation=reference_config["path"],
                    model=Path(raw_model_root).resolve() / str(case["case_prefix"]),
                    members=",".join(members), nlead=int(nlead), depth_range_m=depth_range_m,
                    reference_conversion=canonical_json(
                        land_input_cache.reference_conversion(reference_config)
                    ),
                    reference_is_anomaly=bool(reference_config.get("is_anomaly", False)),
                )
                if not force_compute and _cache_is_current(path, attrs, provenance):
                    print(f"Reusing monthly skill cache: {path}")
                    outputs.append(path)
                    continue
                print(
                    f"Building monthly skill cache: {source_tag}, "
                    f"init={init_month:02d}, field={field}"
                )
                monthly = land_skill.load_e3sm_land_monthly(
                    data_dir=str(raw_model_root), case_prefix=str(case["case_prefix"]),
                    members=list(members),
                    init_tags=data_access_e3sm.build_init_tags(years, init_month),
                    field=field, nlead=int(nlead), chunks={},
                )
                try:
                    selection = ({
                        "soil_depth_range_m": depth_range_m,
                        "soil_output": "water_equivalent_mm",
                    } if field == "H2OSOI" else {})
                    model = land_skill.prepare_land_field(monthly, field, **selection)
                    model = _on_grid(model, target, field=field)
                    anomaly, _ = stats.remove_drift(
                        model, monthly["time"], *map(int, climatology_years)
                    )
                    produce_monthly_skill_cache(
                        anomaly, monthly["time"], reference,
                        climatology_years=climatology_years, cache_path=path,
                        expected_attrs={**attrs, **provenance}, force_compute=True,
                        lead_start=1, lead_end=int(nlead), detrend=True,
                        observations_are_anomalies=bool(reference_config.get("is_anomaly", False)),
                    ).close()
                    outputs.append(path)
                finally:
                    monthly.close()
        return outputs
    finally:
        source.close()


__all__ = [
    "MONTHLY_SKILL_VARIABLES", "produce_monthly_skill_cache",
    "build_atmospheric_monthly_skill_caches", "build_land_monthly_skill_caches",
]
