#!/usr/bin/env python3
"""Run restartable PCMDI modes-of-variability preprocessing.

The heavy field preparation is shared by source field and frequency, while
mode-specific conventional EOF and common-basis products are written below
``OUTDIR/modes/MODE/indices``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import dask
import numpy as np
import xarray as xr

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflows.modes_of_variability import analysis as modes_analysis
from esp_lab.utils.filename_utils import source_init_prefix
from esp_lab.utils.file_lock import exclusive_lock


LOG = logging.getLogger(__name__)
PRODUCT_CONFIGURATION_SCHEMA = 6
# Observed product (indexed by "field is PSL") and SST ocean mask that products
# built before these settings were recorded in signatures used.
DEFAULT_OBS_IDENTITY = {True: ["ERA5", "psl"], False: ["HadISST1.1", "sst"]}
DEFAULT_SST_OCEAN_MASK = [0.5, "110m"]


def smyle_benchmark_fingerprints(
    settings: dict[str, object],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    """Describe the benchmark files that feed a SMYLE field product.

    Including these lightweight file fingerprints in the cache signature
    prevents a corrected upstream benchmark from leaving an older regridded
    field/index cache falsely reusable.
    """
    archive_field = str(
        settings.get(
            "archive_field",
            "TS" if str(settings["field"]) == "SST" else settings["field"],
        )
    )
    frequency = "seas" if settings["frequency"] == "seasonal" else "mon"
    root = Path(args.smyle_benchmark_dir)
    fingerprints: list[dict[str, object]] = []
    for init_month in args.init_months:
        name = modes_analysis.smyle_access.benchmark_filename(
            archive_field,
            init_month,
            nens=args.smyle_nens,
            nlead=args.monthly_nlead,
            freq=frequency,
        )
        candidates = [
            root / "leadtime_acc" / "inputs" / "atm" / archive_field / name,
            root / "leadtime_acc" / "inputs" / archive_field / name,
            root / name,
        ]
        path = next(
            (candidate for candidate in candidates if candidate.exists()),
            candidates[0],
        )
        record: dict[str, object] = {
            "init_month": int(init_month),
            "path": str(path.resolve()),
        }
        try:
            stat = path.stat()
        except FileNotFoundError:
            record["missing"] = True
        else:
            record.update(size=int(stat.st_size), mtime_ns=int(stat.st_mtime_ns))
        fingerprints.append(record)
    return fingerprints


def configuration_signature(
    source: str,
    settings: dict[str, object],
    args: argparse.Namespace,
    *,
    include_mode: bool,
    reference_digest: str | None = None,
) -> str:
    """Return a stable signature for deciding whether a cached product is reusable.

    For SST modes the observed field records its input files and sea-ice mask,
    and model indices record ``reference_digest`` (see :func:`reference_digest`),
    so a change in the observed data or EOF basis rebuilds them.
    """
    signature: dict[str, object] = {
        "schema": PRODUCT_CONFIGURATION_SCHEMA,
        "source": source,
        "field": str(settings["field"]),
        "frequency": str(settings["frequency"]),
        "climatology": [args.clim_start, args.clim_end],
        "target_grid": {
            "dlat": args.target_dlat,
            "dlon": args.target_dlon,
            "method": args.regrid_method,
            "periodic": not args.no_periodic,
        },
    }
    if source == "obs":
        signature["years"] = [args.obs_start_year, args.obs_end_year]
        signature["product"] = str(settings["obs_product"])
        signature["variable"] = str(settings["obs_var"])
        signature["obs_dir"] = str(Path(args.obs_dir).resolve())
        if str(settings["field"]) == "SST":
            signature["obs_inputs"] = obs_inputs_signature(args, settings)
    else:
        signature["years"] = [args.start_year, args.end_year]
        signature["monthly_nlead"] = args.monthly_nlead
        if source == "e3sm":
            signature.update(
                data_dir=str(Path(args.e3sm_data_dir).resolve()),
                case_prefix=args.e3sm_case_prefix,
                ensemble_size=args.e3sm_nens,
                engine=args.e3sm_engine,
                archive_grid=args.e3sm_grid,
            )
        elif source == "smyle":
            signature.update(
                benchmark_dir=str(Path(args.smyle_benchmark_dir).resolve()),
                ensemble_size=args.smyle_nens,
                benchmark_inputs=smyle_benchmark_fingerprints(settings, args),
            )
        elif source == "nmme":
            resolved_archive_field = (
                "prmsl" if str(settings["field"]) == "PSL" else "sst"
            )
            signature.update(
                nmme_root=str(Path(args.nmme_root).resolve()),
                nmme_models=list(args.nmme_models),
                nmme_field=str(args.nmme_field),
                nmme_archive_field=resolved_archive_field,
                nmme_anomaly_method=modes_analysis.NMME_ANOMALY_METHOD,
            )
            if str(settings["field"]) == "SST":
                signature["nmme_sst_mask_version"] = (
                    modes_analysis.nmme_access.NMME_SST_MASK_VERSION
                )
                signature["nmme_sst_land_mask"] = bool(
                    args.nmme_sst_land_mask
                )
                signature["nmme_fixed_dir"] = str(
                    Path(args.nmme_fixed_dir).resolve()
                )
        if source in {"e3sm", "smyle"} and str(settings["field"]) == "SST":
            signature["model_sst_preprocessing_version"] = (
                modes_analysis.sst_utils.SST_PREPROCESSING_VERSION
            )
            signature["model_sst_land_mask"] = bool(args.model_sst_land_mask)
            # Products built before the sea-ice cap are rebuilt.
            signature["model_sst_from_ts"] = modes_analysis.SST_FROM_TS_VERSION
    if include_mode:
        signature["mode"] = str(settings["mode"])
        signature["eof_number"] = int(settings["eof_number"])
        signature["domain_mode"] = str(settings["domain_mode"])
        signature["eof_scaling"] = bool(args.eof_scaling)
        signature["remove_domain_mean"] = bool(args.remove_domain_mean)
        signature["eof_strategy"] = getattr(args, "eof_strategy", "fixed_obs_projection")
        signature["regression_version"] = modes_analysis.MODE_REGRESSION_VERSION
        if str(settings["mode"]) in modes_analysis.TEMPERATURE_MODES:
            signature["fixed_basis_projection_mask_version"] = (
                modes_analysis.FIXED_BASIS_PROJECTION_MASK_VERSION
            )
        signature["eof_reference"] = {
            "source": getattr(args, "eof_reference_source", "obs"),
            "years": [
                getattr(args, "eof_reference_start_year", args.obs_start_year),
                getattr(args, "eof_reference_end_year", args.obs_end_year),
            ],
        }
        # Model indices are projected onto the observed EOF basis, so a change of
        # observed product must invalidate them too. Defaults are left out of the
        # signature so caches built before these keys existed stay valid.
        obs_identity = [str(settings.get("obs_product")), str(settings.get("obs_var"))]
        if (source != "obs" and "obs_product" in settings
                and obs_identity != DEFAULT_OBS_IDENTITY[str(settings["field"]) == "PSL"]):
            signature["eof_reference"]["product"] = obs_identity
        if str(settings["field"]) != "PSL":
            ocean_mask = [
                float(getattr(args, "sst_ocean_mask_min_valid_fraction", 0.5)),
                str(getattr(args, "sst_ocean_mask_resolution", "110m")),
            ]
            if ocean_mask != DEFAULT_SST_OCEAN_MASK:
                signature["sst_ocean_mask"] = ocean_mask
        if (source != "obs" and str(settings["mode"]) in modes_analysis.TEMPERATURE_MODES
                and reference_digest is not None):
            signature["eof_reference"]["digest"] = reference_digest
        signature["regression_confidence"] = getattr(args, "regression_confidence", 0.95)
        if wants_amv_box(source, settings):
            signature["amv_box_definition"] = asdict(modes_analysis.AmvBoxDefinition())
        if source == "nmme" and str(settings["mode"]) == "NAO":
            signature["station_nao_scaling"] = modes_analysis.STATION_NAO_MULTIMODEL_SCALING
        signature["eof_bootstrap"] = {
            "iterations": args.eof_bootstrap_iterations,
            "seed": args.eof_bootstrap_seed,
            "confidence": args.eof_bootstrap_confidence,
        }
    return json.dumps(signature, sort_keys=True, separators=(",", ":"))


def obs_inputs_signature(
    args: argparse.Namespace, settings: dict[str, object]
) -> dict[str, object] | str:
    """Fingerprint of the observed SST files (and sea-ice mask) behind the SST modes."""
    try:
        return modes_analysis.obs_access.obs_input_fingerprints(
            args.obs_dir, str(settings["obs_product"]), str(settings["obs_var"])
        )
    except FileNotFoundError as error:
        return f"unavailable: {error}"


def reference_digest(references: dict[int, dict[str, object]] | None) -> str | None:
    """Digest of the observed EOF basis that model indices are projected onto.

    Covers each target month's pattern, masks and sign convention. Values are
    rounded so recomputing the same basis gives the same digest.
    """
    if not references:
        return None
    digest = hashlib.sha256()
    for month in sorted(references):
        reference = references[month]
        digest.update(f"{month}:{bool(reference.get('reverse_sign'))}".encode())
        for key in ("pattern", "valid_mask", "ocean_mask"):
            value = reference.get(key)
            if value is None:
                digest.update(f"{key}:none".encode())
                continue
            array = np.asarray(getattr(value, "values", value), dtype="float64")
            digest.update(f"{key}:{array.shape}".encode())
            digest.update(np.nan_to_num(np.round(array, 5), nan=-9999.0).tobytes())
    return digest.hexdigest()[:16]


def stored_reference_digest(path: Path) -> str | None:
    """The EOF basis digest recorded in an observed reference product, if any."""
    try:
        with xr.open_dataset(path, decode_times=False) as dataset:
            return dataset.attrs.get("eof_reference_digest")
    except (OSError, ValueError):
        return None


def cached_product_matches(
    path: Path,
    attribute: str,
    expected: str,
    *,
    allow_year_superset: bool = False,
) -> bool:
    """Return True only when a readable cached product has the expected signature."""
    try:
        with xr.open_dataset(path, decode_times=False) as dataset:
            actual = dataset.attrs.get(attribute)
    except Exception as error:
        LOG.warning("Cannot read cached product %s: %s", path, error)
        return False
    def normalized(value: object) -> object:
        if not isinstance(value, str):
            return value
        try:
            payload = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return value
        if isinstance(payload, dict):
            # Dask chunking changes execution cost, not scientific content.
            # Ignore this legacy signature field so products written before
            # chunking was made operational remain reusable.
            payload.pop("nmme_chunks", None)
            # The benchmark root is recorded separately. Treat the former
            # inputs/FIELD and canonical inputs/atm/FIELD layouts as the same
            # source when filename, size, and modification time agree.
            for record in payload.get("benchmark_inputs", []):
                if isinstance(record, dict) and record.get("path"):
                    record["path"] = Path(record["path"]).name
            return json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return value

    actual_normalized = normalized(actual)
    expected_normalized = normalized(expected)
    if allow_year_superset and actual_normalized != expected_normalized:
        try:
            actual_payload = json.loads(actual_normalized)
            expected_payload = json.loads(expected_normalized)
            actual_years = actual_payload.get("years")
            expected_years = expected_payload.get("years")
            if (
                isinstance(actual_years, list)
                and isinstance(expected_years, list)
                and len(actual_years) == len(expected_years) == 2
                and actual_years[0] <= expected_years[0]
                and actual_years[1] >= expected_years[1]
            ):
                actual_payload["years"] = expected_years
                actual_normalized = json.dumps(
                    actual_payload, sort_keys=True, separators=(",", ":")
                )
        except (AttributeError, TypeError, json.JSONDecodeError):
            pass

    if actual_normalized != expected_normalized:
        LOG.info("%s has an incompatible or missing %s", path, attribute)
        return False
    return True


def add_mode_aliases(dataset: xr.Dataset, mode: str) -> xr.Dataset:
    result = dataset.copy()
    prefix = mode.lower()
    aliases = {
        "mode_index": f"{prefix}_eof",
        "mode_index_conventional": f"{prefix}_eof_conventional",
        "mode_pattern": f"{prefix}_pattern",
        "mode_variance_fraction": f"{prefix}_variance_fraction",
    }
    for generic_name, alias in aliases.items():
        if generic_name in result and alias not in result:
            result[alias] = result[generic_name]
    return result


def add_skill_lead_subset(dataset: xr.Dataset, mode: str) -> xr.Dataset:
    """Add a seasonal lead subset for ACC/RMSE skill calculations.

    Temperature-mode products keep monthly leads for pattern diagnostics, but
    the lead-dependent skill plots verify only seasonal target months.  Store
    that subset on a separate dimension so consumers do not accidentally use
    the first N monthly leads as seasonal leads.
    """
    required = {"mode_index", "valid_time", "target_month"}
    if not required <= set(dataset):
        return dataset

    seasonal = dataset["target_month"].isin([1, 4, 7, 10])
    skill_leads = dataset["target_month"].L.where(seasonal, drop=True)
    if skill_leads.size == 0:
        return dataset

    result = dataset.copy()
    skill_index = result["mode_index"].sel(L=skill_leads).rename(L="skill_L")
    skill_time = result["valid_time"].sel(L=skill_leads).rename(L="skill_L")
    skill_month = result["target_month"].sel(L=skill_leads).rename(L="skill_L")
    skill_index = skill_index.assign_coords(skill_L=skill_leads.values)
    skill_time = skill_time.assign_coords(skill_L=skill_leads.values)
    skill_month = skill_month.assign_coords(skill_L=skill_leads.values)

    result["mode_index_skill"] = skill_index
    result["valid_time_skill"] = skill_time
    result["target_month_skill"] = skill_month

    prefix = mode.lower()
    alias = f"{prefix}_eof_skill"
    if alias not in result:
        result[alias] = result["mode_index_skill"]

    result["mode_index_skill"].attrs.update(
        long_name="Seasonal target-month subset of mode_index for skill metrics",
        description=(
            "Mode index at target months DJF/MAM/JJA/SON, stored separately "
            "from the full lead axis so ACC/RMSE calculations use seasonal "
            "leads instead of the first monthly leads."
        ),
    )
    return result


# AMV box index sources (every system, so NMME is compared on both indices).
AMV_BOX_SOURCES = ("obs", "e3sm", "smyle", "nmme")
_AMV_OCEAN_MASKS: dict[tuple[str, float], xr.DataArray] = {}


def wants_amv_box(source: str, settings: dict[str, object]) -> bool:
    return str(settings["mode"]) == "AMO" and source in AMV_BOX_SOURCES


def amv_ocean_mask(settings: dict[str, object], args: argparse.Namespace) -> xr.DataArray:
    """Ocean mask for the AMV box index, from the observed reference field.

    Same rule as the SST EOF mask (frequently finite in the reference and not
    Natural Earth land), applied to the full grid so the 60S-60N mean is masked
    too. Observations and models share it.
    """
    field_path, _ = modes_analysis.product_paths(
        Path(args.outdir), str(settings["mode"]), "obs", None,
        modes_analysis.grid_token(args.target_dlat, args.target_dlon),
        settings, args.legacy_nao_layout,
    )
    key = (str(field_path), field_path.stat().st_mtime)
    if key not in _AMV_OCEAN_MASKS:
        with xr.open_dataset(field_path) as obs_field:
            anomalies = obs_field[f"{settings['field']}_anom"].load()
        _AMV_OCEAN_MASKS[key] = modes_analysis.generate_reference_ocean_mask(
            anomalies,
            min_valid_fraction=float(getattr(args, "sst_ocean_mask_min_valid_fraction", 0.5)),
            natural_earth_resolution=str(getattr(args, "sst_ocean_mask_resolution", "110m")),
        ).load()
    return _AMV_OCEAN_MASKS[key]


def index_dataset(
    field_ds: xr.Dataset,
    source: str,
    settings: dict[str, object],
    station_definition: modes_analysis.StationNaoDefinition,
    args: argparse.Namespace,
    references: dict[int, dict[str, object]] | None = None,
) -> tuple[xr.Dataset, dict[int, dict[str, object]] | None]:
    field = str(settings["field"])
    mode = str(settings["mode"])
    anomalies = field_ds[f"{field}_anom"]
    if source == "obs":
        reference_anomalies = anomalies.sel(
            time=slice(
                str(args.eof_reference_start_year),
                str(args.eof_reference_end_year),
            )
        )
        mode_ds, references = modes_analysis.pcmdi_mode_reference(
            reference_anomalies, settings, args
        )
        if mode == "NAO":
            mode_ds["nao_station"] = modes_analysis.station_nao_obs(
                reference_anomalies, station_definition
            ).load()
        if wants_amv_box(source, settings):
            mode_ds["amo_box"] = modes_analysis.amv_box_index(
                reference_anomalies, amv_ocean_mask(settings, args)
            ).load()
        return add_mode_aliases(mode_ds, mode), references

    if references is None:
        raise ValueError(f"Observational PCMDI EOF references are required for {mode}.")
    mode_ds = modes_analysis.pcmdi_mode_model(
        anomalies,
        field_ds["valid_time"],
        references,
        settings,
        args,
    )
    if mode == "NAO":
        mode_ds["nao_station"] = modes_analysis.station_nao_model(
            anomalies, station_definition
        ).load()
    if wants_amv_box(source, settings):
        box = modes_analysis.amv_box_index(anomalies, amv_ocean_mask(settings, args)).load()
        mode_ds["amo_box"] = box.transpose(*mode_ds["mode_index"].dims)
    mode_ds["valid_time"] = field_ds["valid_time"]
    mode_ds = add_skill_lead_subset(mode_ds, mode)
    return add_mode_aliases(mode_ds, mode), references


def write_product(
    dataset: xr.Dataset,
    path: Path,
    source: str,
    settings: dict[str, object],
    args: argparse.Namespace,
    station_definition: modes_analysis.StationNaoDefinition,
    product_kind: str,
    reference_digest: str | None = None,
) -> None:
    dataset = dataset.copy()
    modes_analysis.validate_spatial_coordinates(dataset, f"{source} {product_kind} product")
    mode = str(settings["mode"])
    if product_kind == "index" and "mode_index" in dataset:
        finite_count = int(dataset["mode_index"].notnull().sum().compute())
        if finite_count == 0:
            raise ValueError(
                f"Refusing to write {source} {mode} index product: mode_index "
                "contains no finite values."
            )
    dataset.attrs.update(
        title=f"Processed {mode} mode-of-variability diagnostics",
        source=source.upper(),
        mode=mode,
        eof_number=int(settings["eof_number"]),
        origin_domain=str(settings["domain_mode"]),
        source_field=str(settings["field"]),
        frequency=str(settings["frequency"]),
        climatology=f"{args.clim_start}-{args.clim_end}",
        processing_script="scripts/run_process_modes_of_variability.py",
        eof_method="PCMDI Metrics Package variability_mode",
        eof_strategy=getattr(args, "eof_strategy", "fixed_obs_projection"),
        model_pattern_definition=(
            "regression of model anomalies onto projected observed-EOF PC"
            if source != "obs" and getattr(args, "eof_strategy", "fixed_obs_projection") == "fixed_obs_projection"
            else "PCMDI conventional EOF pattern"
        ),
        common_basis_reference=str(settings["obs_product"]),
        observation_data_period=(
            f"{args.obs_start_year}-{args.obs_end_year}"
        ),
        eof_reference_period=(
            f"{args.eof_reference_start_year}-{args.eof_reference_end_year}"
        ),
        hindcast_initialization_period=(
            "not_applicable"
            if source == "obs"
            else f"{args.start_year}-{args.end_year}"
        ),
        eof_scaling=str(args.eof_scaling),
        remove_domain_mean=str(args.remove_domain_mean),
        sst_ocean_mask_min_valid_fraction=str(
            getattr(args, "sst_ocean_mask_min_valid_fraction", 0.5)
        ),
        sst_ocean_mask_resolution=str(
            getattr(args, "sst_ocean_mask_resolution", "110m")
        ),
        eof_bootstrap_iterations=int(args.eof_bootstrap_iterations),
        eof_bootstrap_seed=int(args.eof_bootstrap_seed),
        eof_bootstrap_confidence=float(args.eof_bootstrap_confidence),
        history=f"created {datetime.now(timezone.utc).isoformat()}",
        spatial_coordinate_convention=(
            "strictly increasing regular latitude/longitude; regional mode "
            "longitudes are continuous in the PCMDI domain convention"
        ),
    )
    if mode == "NAO":
        dataset.attrs["station_nao_definition"] = json.dumps(
            asdict(station_definition), sort_keys=True
        )
    if product_kind == "index" and "amo_box" in dataset:
        dataset.attrs["amv_box_definition"] = json.dumps(
            asdict(modes_analysis.AmvBoxDefinition()), sort_keys=True
        )
    if product_kind == "field":
        dataset.attrs["field_configuration"] = configuration_signature(
            source, settings, args, include_mode=False
        )
    elif product_kind == "index":
        dataset.attrs["index_configuration"] = configuration_signature(
            source, settings, args, include_mode=True,
            reference_digest=None if source == "obs" else reference_digest,
        )
        if source == "obs" and reference_digest is not None:
            # Lets checks that do not rebuild the basis find the digest that
            # model indices projected onto it must carry.
            dataset.attrs["eof_reference_digest"] = reference_digest
    else:
        raise ValueError(f"Unknown product_kind={product_kind!r}")
    encoding = {
        name: {"zlib": True, "complevel": 1}
        for name, variable in dataset.data_vars.items()
        if np.issubdtype(variable.dtype, np.number)
    }
    modes_analysis.atomic_to_netcdf(dataset, path, encoding=encoding)


def process_one(
    source: str,
    init_month: int | None,
    settings: dict[str, object],
    args: argparse.Namespace,
    destination_grid: xr.Dataset,
    station_definition: modes_analysis.StationNaoDefinition,
    references: dict[int, dict[str, object]] | None = None,
    force_field: bool = False,
) -> tuple[dict[str, str], dict[int, dict[str, object]] | None]:
    mode = str(settings["mode"])
    output_source = modes_analysis.output_source_name(
        source, getattr(args, "e3sm_cache_tag", "e3sm")
    )
    field_path, index_path = modes_analysis.product_paths(
        Path(args.outdir),
        mode,
        output_source,
        init_month,
        modes_analysis.grid_token(args.target_dlat, args.target_dlon),
        settings,
        args.legacy_nao_layout,
    )
    if source == "obs":
        source_label = str(settings["obs_product"])
    elif source == "e3sm":
        source_label = str(getattr(args, "e3sm_display_name", "E3SM"))
    elif source == "nmme":
        source_label = "NMME"
    else:
        source_label = source.upper()
    label = source_label if init_month is None else f"{source_label} init {init_month:02d}"
    field_signature = configuration_signature(
        source, settings, args, include_mode=False
    )
    index_signature = configuration_signature(
        source, settings, args, include_mode=True,
        reference_digest=None if source == "obs" else reference_digest(references),
    )

    if args.dry_run:
        LOG.info("[dry-run] %s %s field: %s", mode, label, field_path)
        LOG.info("[dry-run] %s %s index: %s", mode, label, index_path)
        return (
            {"field": str(field_path), "index": str(index_path), "status": "dry_run"},
            references,
        )

    field_reusable = (
        field_path.exists()
        and not force_field
        and cached_product_matches(
            field_path, "field_configuration", field_signature
        )
    )
    if field_reusable:
        LOG.info("%s %s: using field product %s", mode, label, field_path)
        field_ds = xr.open_dataset(field_path)
    else:
        LOG.info("%s %s: processing %s", mode, label, settings["field"])
        if source == "obs":
            field_ds = modes_analysis.obs_field_dataset(settings, args, destination_grid)
        else:
            if init_month is None:
                raise ValueError(f"{source} requires an initialization month.")
            field_ds = modes_analysis.model_field_dataset(
                source, init_month, settings, args, destination_grid
            )
        write_product(
            field_ds,
            field_path,
            source,
            settings,
            args,
            station_definition,
            product_kind="field",
        )
        field_ds = xr.open_dataset(field_path)

    needs_reference_build = source == "obs" and references is None
    index_compatible = (
        index_path.exists()
        and not args.force
        and cached_product_matches(
            index_path, "index_configuration", index_signature
        )
    )
    index_reusable = index_compatible and not needs_reference_build
    if index_reusable:
        LOG.info("%s %s: using mode product %s", mode, label, index_path)
        status = "skipped"
    else:
        indices, references = index_dataset(
            field_ds,
            source,
            settings,
            station_definition,
            args,
            references=references,
        )
        if args.force or not index_compatible:
            write_product(
                indices,
                index_path,
                source,
                settings,
                args,
                station_definition,
                product_kind="index",
                reference_digest=reference_digest(references),
            )
            status = "ok"
        else:
            status = "skipped"
    field_ds.close()
    return (
        {"field": str(field_path), "index": str(index_path), "status": status},
        references,
    )


def eof_configs_compatible(eof1: dict, eof2: dict) -> bool:
    if not isinstance(eof1, dict) or not isinstance(eof2, dict):
        return False
    ignore_keys = {"reference_years"}
    keys = set(eof1.keys()) | set(eof2.keys())
    for k in keys - ignore_keys:
        if eof1.get(k) != eof2.get(k):
            return False
    return True


def write_manifest(
    args: argparse.Namespace,
    mode_configs: dict[str, dict[str, object]],
    products: dict[str, dict[str, str]],
    station_definition: modes_analysis.StationNaoDefinition,
) -> Path:
    if args.legacy_nao_layout:
        path = Path(args.outdir) / "nao_manifest.json"
    else:
        path = Path(args.outdir) / "tmp" / "_manifests" / "modes_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": PRODUCT_CONFIGURATION_SCHEMA,
        "created": datetime.now(timezone.utc).isoformat(),
        "processing_script": "scripts/run_process_modes_of_variability.py",
        "sources": args.sources,
        "modes": {
            modes_analysis.manifest_mode_key(mode, settings): settings
            for mode, settings in mode_configs.items()
        },
        "init_months": args.init_months,
        "years": [args.start_year, args.end_year],
        "hindcast_initialization_years": [args.start_year, args.end_year],
        "climatology": [args.clim_start, args.clim_end],
        "monthly_nlead": args.monthly_nlead,
        "target_grid": {
            "dlat": args.target_dlat,
            "dlon": args.target_dlon,
            "method": args.regrid_method,
            "periodic": not args.no_periodic,
        },
        "eof": {
            "package": "pcmdi_metrics",
            "method": "observational EOF reference with model common-basis projection",
            "strategy": getattr(args, "eof_strategy", "fixed_obs_projection"),
            "reference_source": getattr(args, "eof_reference_source", "obs"),
            "reference_years": [
                getattr(args, "eof_reference_start_year", args.obs_start_year),
                getattr(args, "eof_reference_end_year", args.obs_end_year),
            ],
            "eof_scaling": args.eof_scaling,
            "remove_domain_mean": args.remove_domain_mean,
            "bootstrap_iterations": args.eof_bootstrap_iterations,
            "bootstrap_seed": args.eof_bootstrap_seed,
            "bootstrap_confidence": args.eof_bootstrap_confidence,
            "regression_confidence": getattr(args, "regression_confidence", 0.95),
            "sst_ocean_mask": {
                "min_valid_fraction": getattr(
                    args, "sst_ocean_mask_min_valid_fraction", 0.5
                ),
                "natural_earth_resolution": getattr(
                    args, "sst_ocean_mask_resolution", "110m"
                ),
            },
        },
        "products": products,
    }
    if "NAO" in mode_configs:
        payload["nao_definition"] = asdict(station_definition)
    if args.legacy_nao_layout:
        payload["eof"].update(
            mode="NAO",
            common_basis_reference=mode_configs["NAO"]["obs_product"],
        )
    lock_path = path.with_suffix(path.suffix + ".lock")
    with exclusive_lock(lock_path):
        source_manifest_path = path
        if not source_manifest_path.exists():
            legacy_path = Path(args.outdir) / "_manifests" / "modes_manifest.json"
            if legacy_path.exists():
                source_manifest_path = legacy_path
        if getattr(args, "merge_manifest", False) and source_manifest_path.exists():
            existing = json.loads(source_manifest_path.read_text())
            compatible_keys = (
                "schema_version",
                "processing_script",
                "years",
                "climatology",
                "monthly_nlead",
                "target_grid",
            )
            if (
                all(existing.get(key) == payload.get(key) for key in compatible_keys)
                and eof_configs_compatible(existing.get("eof", {}), payload.get("eof", {}))
            ):
                payload["sources"] = list(
                    dict.fromkeys([*existing.get("sources", []), *payload["sources"]])
                )
                payload["init_months"] = sorted(
                    set(existing.get("init_months", [])) | set(payload["init_months"])
                )
                payload["modes"] = {
                    **existing.get("modes", {}),
                    **payload["modes"],
                }
                payload["products"] = {
                    **existing.get("products", {}),
                    **payload["products"],
                }
                if "nao_definition" in existing and "nao_definition" not in payload:
                    payload["nao_definition"] = existing["nao_definition"]

        temporary = path.with_name(f".{path.name}.tmp.{uuid.uuid4().hex}")
        try:
            temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def validate_args(args: argparse.Namespace) -> None:
    if args.start_year > args.end_year:
        raise ValueError("--start-year must not exceed --end-year.")
    if args.obs_start_year > args.obs_end_year:
        raise ValueError("--obs-start-year must not exceed --obs-end-year.")
    if args.clim_start > args.clim_end:
        raise ValueError("--clim-start must not exceed --clim-end.")
    if not (args.start_year <= args.clim_start <= args.clim_end <= args.end_year):
        raise ValueError(
            "The climatology period must lie within the model processing years."
        )
    if not (
        args.obs_start_year
        <= args.clim_start
        <= args.clim_end
        <= args.obs_end_year
    ):
        raise ValueError(
            "The climatology period must lie within the observation years."
        )
    eof_reference_start_year = getattr(
        args, "eof_reference_start_year", args.start_year
    )
    eof_reference_end_year = getattr(args, "eof_reference_end_year", args.end_year)
    if eof_reference_start_year > eof_reference_end_year:
        raise ValueError(
            "--eof-reference-start-year must not exceed --eof-reference-end-year."
        )
    if not (
        args.obs_start_year
        <= eof_reference_start_year
        <= eof_reference_end_year
        <= args.obs_end_year
    ):
        raise ValueError(
            "The EOF reference period must lie within the observation years."
        )
    if not set(args.init_months).issubset(range(1, 13)):
        raise ValueError("--init-months values must be between 1 and 12.")
    if args.monthly_nlead < 1:
        raise ValueError("--monthly-nlead must be positive.")
    if args.target_dlat <= 0 or args.target_dlon <= 0:
        raise ValueError("--target-dlat and --target-dlon must be positive.")
    if args.dask_workers < 1:
        raise ValueError("--dask-workers must be positive.")
    if args.e3sm_nens < 1 or args.smyle_nens < 1:
        raise ValueError("Ensemble sizes must be positive.")
    if "nmme" in args.sources:
        if not Path(args.nmme_root).is_dir():
            raise FileNotFoundError(f"--nmme-root does not exist: {args.nmme_root}")
        if not args.nmme_models:
            raise ValueError("--nmme-models is required when --sources includes nmme.")
    if args.eof_bootstrap_iterations < 0:
        raise ValueError("--eof-bootstrap-iterations must be nonnegative.")
    if not 0 < args.eof_bootstrap_confidence < 1:
        raise ValueError("--eof-bootstrap-confidence must lie between 0 and 1.")
    if getattr(args, "eof_strategy", "fixed_obs_projection") not in {"fixed_obs_projection", "conventional"}:
        raise ValueError("--eof-strategy must be 'fixed_obs_projection' or 'conventional'.")
    if getattr(args, "eof_reference_source", "obs") not in {"obs", "era5", "hadisst1.1"}:
        raise ValueError("--eof-reference-source must be one of obs, era5, hadisst1.1.")
    if not 0 < getattr(args, "regression_confidence", 0.95) < 1:
        raise ValueError("--regression-confidence must lie between 0 and 1.")
    if not 0 <= getattr(args, "sst_ocean_mask_min_valid_fraction", 0.5) <= 1:
        raise ValueError(
            "--sst-ocean-mask-min-valid-fraction must lie between 0 and 1."
        )
    if getattr(args, "sst_ocean_mask_resolution", "110m") not in {"110m", "50m", "10m"}:
        raise ValueError(
            "--sst-ocean-mask-resolution must be one of 110m, 50m, or 10m."
        )
    if (
        getattr(args, "eof_strategy", "fixed_obs_projection") == "fixed_obs_projection"
        and args.eof_bootstrap_iterations
    ):
        LOG.warning(
            "--eof-bootstrap-iterations applies to observational reference EOFs only "
            "when --eof-strategy=fixed_obs_projection; model EOF bootstrap is skipped."
        )
    if args.legacy_nao_layout and args.modes != ["NAO"]:
        raise ValueError("--legacy-nao-layout only supports --modes NAO.")


def configured_mode_settings(
    args: argparse.Namespace,
) -> dict[str, dict[str, object]]:
    """Return mode settings with the run's observation contracts applied."""
    settings_by_mode = {
        mode: modes_analysis.mode_settings(
            mode, psl_frequency=getattr(args, "psl_frequency", "seasonal")
        )
        for mode in args.modes
    }
    for settings in settings_by_mode.values():
        if settings["field"] == "PSL":
            settings["obs_product"] = args.psl_obs_product
            settings["obs_var"] = args.psl_obs_var
        else:
            settings["obs_product"] = args.ts_obs_product
            settings["obs_var"] = args.ts_obs_var
        settings["obs_years"] = [args.obs_start_year, args.obs_end_year]
        settings["eof_reference_years"] = [
            args.eof_reference_start_year,
            args.eof_reference_end_year,
        ]
    return settings_by_mode


def expected_product_issues(
    args: argparse.Namespace,
    *,
    allow_year_superset: bool = False,
) -> list[str]:
    """Return missing or incompatible products for a configured runner call."""
    products = expected_products(args)
    issues: list[str] = []
    for details in products.values():
        for path, attribute, signature in (
            (Path(details["field"]), "field_configuration", details["field_configuration"]),
            (Path(details["index"]), "index_configuration", details["index_configuration"]),
        ):
            if not path.is_file():
                issues.append(f"missing {path}")
            elif not cached_product_matches(
                path,
                attribute,
                signature,
                allow_year_superset=allow_year_superset,
            ):
                issues.append(f"incompatible {path}")
    return issues


def expected_products(args: argparse.Namespace) -> dict[str, dict[str, str]]:
    """Describe the products and signatures expected from one configured call."""
    args.sources = list(dict.fromkeys(
        "obs" if source == "era5" else source for source in args.sources
    ))
    args.modes = list(dict.fromkeys(mode.upper() for mode in args.modes))
    validate_args(args)
    products: dict[str, dict[str, str]] = {}
    settings_by_mode = configured_mode_settings(args)
    sources = [source for source in modes_analysis.MODEL_SOURCES if source in args.sources]
    for mode, settings in settings_by_mode.items():
        obs_digest: str | None = None
        product_specs: list[tuple[str, int | None]] = []
        if "obs" in args.sources or sources:
            product_specs.append(("obs", None))
        product_specs.extend(
            (source, month) for source in sources for month in args.init_months
        )
        for source, init_month in product_specs:
            output_source = modes_analysis.output_source_name(source, args.e3sm_cache_tag)
            field_path, index_path = modes_analysis.product_paths(
                Path(args.outdir), mode, output_source, init_month,
                modes_analysis.grid_token(args.target_dlat, args.target_dlon),
                settings, args.legacy_nao_layout,
            )
            mode_key = modes_analysis.manifest_mode_key(mode, settings)
            key = (
                "era5" if args.legacy_nao_layout and source == "obs"
                else source_init_prefix(output_source, init_month)
                if args.legacy_nao_layout
                else f"{mode_key}:reference" if source == "obs"
                else f"{mode_key}:{source_init_prefix(output_source, init_month)}"
            )
            if source == "obs":
                obs_digest = stored_reference_digest(index_path)
            products[key] = {
                "field": str(field_path),
                "index": str(index_path),
                "field_configuration": configuration_signature(
                    source, settings, args, include_mode=False
                ),
                "index_configuration": configuration_signature(
                    source, settings, args, include_mode=True,
                    reference_digest=None if source == "obs" else obs_digest,
                ),
            }
    return products


def run(args: argparse.Namespace) -> Path | None:
    """Run preprocessing for an already parsed, programmatic configuration."""
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    args.sources = list(dict.fromkeys(
        "obs" if source == "era5" else source for source in args.sources
    ))
    args.modes = list(dict.fromkeys(mode.upper() for mode in args.modes))
    validate_args(args)

    destination_grid = modes_analysis.regrid.make_latlon_grid(
        dlat=args.target_dlat, dlon=args.target_dlon
    )
    station_definition = modes_analysis.StationNaoDefinition()
    mode_configs = configured_mode_settings(args)
    LOG.info("Modes: %s", ", ".join(args.modes))
    LOG.info("Sources: %s", ", ".join(args.sources))
    LOG.info("Output: %s", args.outdir)
    LOG.info("EOF strategy: %s", getattr(args, "eof_strategy", "fixed_obs_projection"))
    LOG.info(
        "EOF reference period: %s-%s",
        args.eof_reference_start_year,
        args.eof_reference_end_year,
    )

    products: dict[str, dict[str, str]] = {}
    materialized_fields: set[str] = set()
    with dask.config.set(scheduler="threads", num_workers=args.dask_workers):
        for mode, settings in mode_configs.items():
            references: dict[int, dict[str, object]] | None = None
            if "obs" in args.sources or any(
                source in args.sources for source in modes_analysis.MODEL_SOURCES
            ):
                field_path, _ = modes_analysis.product_paths(
                    Path(args.outdir), mode, "obs", None,
                    modes_analysis.grid_token(args.target_dlat, args.target_dlon),
                    settings, args.legacy_nao_layout,
                )
                product, references = process_one(
                    "obs", None, settings, args, destination_grid,
                    station_definition,
                    force_field=args.force and str(field_path) not in materialized_fields,
                )
                materialized_fields.add(str(field_path))
                mode_key = modes_analysis.manifest_mode_key(mode, settings)
                key = "era5" if args.legacy_nao_layout else f"{mode_key}:reference"
                products[key] = product

            for source in modes_analysis.MODEL_SOURCES:
                if source not in args.sources:
                    continue
                for init_month in args.init_months:
                    output_source = modes_analysis.output_source_name(
                        source, getattr(args, "e3sm_cache_tag", "e3sm")
                    )
                    field_path, _ = modes_analysis.product_paths(
                        Path(args.outdir), mode, output_source, init_month,
                        modes_analysis.grid_token(args.target_dlat, args.target_dlon),
                        settings, args.legacy_nao_layout,
                    )
                    product, references = process_one(
                        source, init_month, settings, args, destination_grid,
                        station_definition, references=references,
                        force_field=args.force and str(field_path) not in materialized_fields,
                    )
                    materialized_fields.add(str(field_path))
                    key = (
                        source_init_prefix(output_source, init_month)
                        if args.legacy_nao_layout
                        else f"{modes_analysis.manifest_mode_key(mode, settings)}:"
                        f"{source_init_prefix(output_source, init_month)}"
                    )
                    products[key] = product

    if args.dry_run:
        LOG.info("Dry run complete; no manifest was written.")
        return None
    manifest = write_manifest(args, mode_configs, products, station_definition)
    LOG.info("Manifest: %s", manifest)
    return manifest


def main(argv: list[str] | None = None) -> Path | None:
    """Parse command-line arguments and run preprocessing."""
    return run(modes_analysis.parse_args(argv))


if __name__ == "__main__":
    main()
