"""Reusable loading and skill helpers for Equatorial Longitude Index diagnostics."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr

from esp_lab.case_coverage import case_init_years, format_init_years_arg, sparse_init_years
from esp_lab.utils.filename_utils import resolve_year_span_path


@dataclass(frozen=True)
class ELIModelSpec:
    """Description of one monthly hindcast ELI product family."""

    key: str
    label: str
    root: Path
    filename_template: str
    ensemble_size: int
    color: str
    marker: str
    year_start: int | None = None
    year_end: int | None = None
    # As E3SM_CASES "init_years_by_month": {month: start years or None}; None = every month and year.
    init_years_by_month: Mapping[int, Sequence[int] | None] | None = field(default=None, compare=False)

    def start_years(
        self, init_month: int, year_start: int | None = None, year_end: int | None = None,
    ) -> list[int]:
        """Start years this system has for ``init_month`` within the span ([] = no starts)."""
        y0 = int(self.year_start if year_start is None else year_start)
        y1 = int(self.year_end if year_end is None else year_end)
        listed = case_init_years(self.init_years_by_month, init_month, (y0, y1))
        return list(range(y0, y1 + 1)) if listed is None else listed

    def covers(self, init_month: int) -> bool:
        """Whether this system has starts for ``init_month`` (in its year span, when set)."""
        if self.year_start is None or self.year_end is None:
            return case_init_years(self.init_years_by_month, init_month, (-9999, 9999)) != []
        return bool(self.start_years(init_month))

    def path(self, init_month: int, nlead: int) -> Path:
        """Return the cache for this spec, or the narrowest one covering its years.

        Templates may use ``{year_start}``/``{year_end}`` for the ``y<a>-<b>``
        span token (the first and last start year of ``init_month``); a longer
        series is accepted because years are selected after loading.
        """
        year_start, year_end = self.year_start, self.year_end
        if year_start is not None and year_end is not None:
            years = self.start_years(init_month)
            if years:
                year_start, year_end = years[0], years[-1]
        name = self.filename_template.format(
            init_month=int(init_month),
            nens=int(self.ensemble_size),
            nlead=int(nlead),
            year_start=year_start,
            year_end=year_end,
        )
        return resolve_year_span_path(Path(self.root) / name)


def initialization_years(values) -> np.ndarray:
    """Return integer initialization years from numeric or tagged Y values."""

    years = []
    for value in np.asarray(values):
        text = str(value)
        if len(text) < 4 or not text[:4].isdigit():
            raise ValueError(f"Cannot determine initialization year from Y={value!r}")
        years.append(int(text[:4]))
    return np.asarray(years, dtype=int)


def load_model_hindcasts(
    specs: Mapping[str, ELIModelSpec],
    init_months: Sequence[int],
    *,
    nlead: int,
    start_year: int,
    end_year: int,
    chunks: Mapping[str, int] | str | None = None,
    resource_tracker: Any | None = None,
) -> tuple[dict, dict, dict]:
    """Load and validate every requested model/month ELI cache.

    Returns nested dictionaries containing ELI data, valid times, and source
    provenance. Each model holds only the start months it covers
    (``ELIModelSpec.init_years_by_month``), on its own start years.  All products are normalized to integer initialization-year
    coordinates so E3SM and CESM-SMYLE can be compared directly. Passing
    ``chunks`` keeps the ELI arrays Dask-backed; in that mode a resource
    tracker is required so the open NetCDF datasets remain valid until the
    notebook's explicit cleanup step.
    """

    if chunks is not None and resource_tracker is None:
        raise ValueError("resource_tracker is required when loading ELI data lazily")

    data = {key: {} for key in specs}
    valid_time = {key: {} for key in specs}
    provenance = {key: {} for key in specs}
    missing = []

    for key, spec in specs.items():
        for init_month in init_months:
            expected_years = np.asarray(spec.start_years(init_month, start_year, end_year), dtype=int)
            if not expected_years.size:
                continue
            path = spec.path(init_month, nlead)
            if not path.is_file():
                missing.append(path)
                continue

            source = xr.open_dataset(path, chunks=chunks)
            try:
                required = {"eli", "time"}
                absent = required - set(source.variables)
                if absent:
                    raise ValueError(f"{path} is missing variables {sorted(absent)}")
                eli = source["eli"]
                time = source["time"].load()
                attrs = dict(source.attrs)
                if chunks is None:
                    eli.load()
                else:
                    resource_tracker.track(source)
                    source = None
            finally:
                if source is not None:
                    source.close()

            if eli.dims != ("Y", "L", "M"):
                raise ValueError(f"{path}: expected eli dims ('Y', 'L', 'M'), got {eli.dims}")
            if time.dims != ("Y", "L"):
                raise ValueError(f"{path}: expected time dims ('Y', 'L'), got {time.dims}")
            if eli.sizes["M"] != spec.ensemble_size:
                raise ValueError(
                    f"{path}: expected {spec.ensemble_size} members, got {eli.sizes['M']}"
                )
            if eli.sizes["L"] != nlead:
                raise ValueError(f"{path}: expected {nlead} leads, got {eli.sizes['L']}")

            years = initialization_years(eli.Y.values)
            if len(np.unique(years)) != len(years):
                raise ValueError(f"{path}: duplicate initialization years")
            absent_years = sorted(set(expected_years.tolist()) - set(years.tolist()))
            if absent_years:
                raise ValueError(
                    f"{path}: missing initialization years {absent_years} "
                    "(rebuild it with derivation_mode='rebuild')"
                )
            eli = eli.assign_coords(Y=years).sel(Y=expected_years)
            time = time.assign_coords(Y=years).sel(Y=expected_years)
            if not bool(eli.notnull().any()):
                raise ValueError(f"{path}: ELI data are entirely missing")
            if not eli.L.identical(time.L):
                raise ValueError(f"{path}: ELI and valid-time lead coordinates differ")

            data[key][int(init_month)] = eli
            valid_time[key][int(init_month)] = time
            provenance[key][int(init_month)] = {"path": str(path), **attrs}

    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Missing required ELI model caches:\n{formatted}")
    return data, valid_time, provenance


def remove_lead_drift(
    data: Mapping[str, Mapping[int, xr.DataArray]],
    *,
    clim_start: int,
    clim_end: int,
) -> tuple[dict, dict]:
    """Remove each model's lead-dependent ensemble climatology."""

    anomaly = {model: {} for model in data}
    drift = {model: {} for model in data}
    for model, by_month in data.items():
        for init_month, values in by_month.items():
            climatology = values.sel(Y=slice(clim_start, clim_end)).mean(("Y", "M"))
            if not bool(climatology.notnull().all()):
                raise ValueError(
                    f"{model} init {init_month:02d}: missing lead climatology values"
                )
            drift[model][init_month] = climatology
            anomaly[model][init_month] = values - climatology
    return anomaly, drift


def common_target_years_by_lead(
    anomaly: Mapping[str, Mapping[int, xr.DataArray]],
    valid_time: Mapping[str, Mapping[int, xr.DataArray]],
    observation: xr.DataArray,
    init_month: int,
) -> dict[int, list[int]]:
    """Find one identical valid target-year cohort for all models with ``init_month`` starts."""

    models = [model for model in anomaly if init_month in anomaly[model]]
    if not models:
        raise ValueError(f"No model has init {init_month:02d} starts")
    obs_year = np.asarray(observation.time.dt.year.values, dtype=int)
    obs_month = np.asarray(observation.time.dt.month.values, dtype=int)
    obs_valid = np.asarray(observation.notnull().values, dtype=bool)
    common_leads = sorted(
        set.intersection(
            *(set(map(int, anomaly[model][init_month].L.values)) for model in models)
        )
    )
    cohorts = {}
    for lead in common_leads:
        target_months = set()
        common = None
        for model in models:
            values = anomaly[model][init_month].sel(L=lead)
            times = valid_time[model][init_month].sel(L=lead)
            years = np.asarray(times.dt.year.values, dtype=int)
            months = np.asarray(times.dt.month.values, dtype=int)
            target_months.update(np.unique(months).tolist())
            finite = np.asarray(values.notnull().any("M").values, dtype=bool)
            available = set(years[finite].tolist())
            common = available if common is None else common & available
        if len(target_months) != 1:
            raise ValueError(
                f"Init {init_month:02d}, lead {lead}: inconsistent target months "
                f"{sorted(target_months)}"
            )
        target_month = target_months.pop()
        observed = set(obs_year[(obs_month == target_month) & obs_valid].tolist())
        cohorts[lead] = sorted((common or set()) & observed)
        if len(cohorts[lead]) < 3:
            raise ValueError(
                f"Init {init_month:02d}, lead {lead}: only "
                f"{len(cohorts[lead])} common samples"
            )
    return cohorts


def observations_for_times(observation: xr.DataArray, times) -> np.ndarray:
    """Return observation values matched exactly by target year and month."""

    def year_month(value):
        if hasattr(value, "year") and hasattr(value, "month"):
            return int(value.year), int(value.month)
        timestamp = pd.Timestamp(value)
        return int(timestamp.year), int(timestamp.month)

    lookup = {
        year_month(t): float(value)
        for t, value in zip(observation.time.values, observation.values)
        if np.isfinite(value)
    }
    return np.asarray(
        [lookup.get(year_month(t), np.nan) for t in times],
        dtype=float,
    )


def compute_multimodel_skill(
    anomaly: Mapping[str, Mapping[int, xr.DataArray]],
    valid_time: Mapping[str, Mapping[int, xr.DataArray]],
    observation: xr.DataArray,
    init_months: Sequence[int],
) -> tuple[dict, dict]:
    """Compute ACC/RMSE on common model-observation cohorts for every lead.

    A model without starts in a month is left out of that month (its skill
    dictionary has no entry for it); the others share one cohort.
    """

    skill = {model: {} for model in anomaly}
    cohorts = {}
    for init_month in init_months:
        cohort = common_target_years_by_lead(
            anomaly, valid_time, observation, int(init_month)
        )
        cohorts[int(init_month)] = cohort
        for model in (m for m in anomaly if int(init_month) in anomaly[m]):
            leads = np.asarray(sorted(cohort), dtype=int)
            records = {name: [] for name in (
                "acc", "pval", "rmse", "nrmse", "sample_count",
                "target_year_start", "target_year_end",
            )}
            for lead in leads:
                values = anomaly[model][init_month].sel(L=lead).mean("M")
                times = valid_time[model][init_month].sel(L=lead)
                target_year = np.asarray(times.dt.year.values, dtype=int)
                selected = np.isin(target_year, cohort[int(lead)])
                model_values = np.asarray(values.values, dtype=float)[selected]
                selected_times = np.asarray(times.values, dtype=object)[selected]
                obs_values = observations_for_times(observation, selected_times)
                finite = np.isfinite(model_values) & np.isfinite(obs_values)
                model_values = model_values[finite]
                obs_values = obs_values[finite]
                years = target_year[selected][finite]
                if model_values.size != len(cohort[int(lead)]):
                    raise ValueError(
                        f"{model} init {init_month:02d} lead {lead}: cohort changed "
                        "during exact observation alignment"
                    )
                corr, pvalue = pearsonr(model_values, obs_values)
                error = model_values - obs_values
                rmse = float(np.sqrt(np.mean(error**2)))
                records["acc"].append(float(corr))
                records["pval"].append(float(pvalue))
                records["rmse"].append(rmse)
                records["nrmse"].append(rmse / float(np.std(obs_values)))
                records["sample_count"].append(int(model_values.size))
                records["target_year_start"].append(int(years.min()))
                records["target_year_end"].append(int(years.max()))
            skill[model][int(init_month)] = xr.Dataset(
                {
                    name: xr.DataArray(values, dims="L", coords={"L": leads})
                    for name, values in records.items()
                },
                attrs={
                    "model": model,
                    "init_month": int(init_month),
                    "sample_alignment": "common valid target years across all compared models and observations, independently by lead",
                },
            )
    return skill, cohorts


# ---------------------------------------------------------------------------
# Input preparation shared by the ELI notebooks (4a, 4b)
# ---------------------------------------------------------------------------
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
SST_INDEX_SCRIPT = _SCRIPTS_DIR / "run_process_sst_index.py"
NATIVE_ELI_SCRIPT = _SCRIPTS_DIR / "run_process_native_eli.py"

# Gridded CESM-SMYLE TS input stays at the production root, so a test output
# root does not trigger a full rebuild from the raw CESM-SMYLE archive.
SMYLE_BENCHMARK_DIR = Path("/global/cfs/cdirs/e3sm/S2S2D/s2d_diag/CESM-SMYLE")
SMYLE_CACHE_TAG = "CESM-SMYLE"

# E3SM case prefixes by cache tag, for the regridded SST-index processor.
E3SM_CASE_PREFIXES = {
    "JRA55_FOSIRL": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL",
    "Reanalysis": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_BruteForce",
    "4DEnVarOcn": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_4DEnVarOcn",
    "4DEnVarLnd": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_4DEnVarLnd",
}


def ensure_eli_inputs(
    *,
    mode: str,
    diag_root: Path | str,
    obs_files: Mapping[str, Sequence[Path]],
    model_files: Mapping[str, Mapping[str, Sequence[Path]]],
    ensemble_sizes: Mapping[str, int],
    init_months: Sequence[int],
    year_start: int,
    year_end: int,
    nlead: int,
    climatology_years: tuple[int, int],
    eli_grid: str = "native",
    e3sm_field: str = "TS",
    raw_model_root: Path | str | None = None,
    workers: int = 4,
    init_years: Mapping[str, Mapping[int, Sequence[int] | None] | None] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> list[list[str]]:
    """Build the ELI and regional SST-index files an ELI notebook needs.

    ``obs_files`` maps an index (``"ELI"``, ``"Nino3.4"``) to its HadISST1.1
    files; ``model_files`` maps a cache tag (``"CESM-SMYLE"`` or an E3SM tag
    such as ``"JRA55_FOSIRL"``) to the same kind of mapping. ``mode`` follows
    the notebooks' ``derivation_mode``: ``"auto"`` builds only sources with a
    missing file, ``"rebuild"`` regenerates every source, ``"require"`` never
    builds. HadISST1.1 and CESM-SMYLE indices (and regridded E3SM indices) come
    from ``run_process_sst_index.py``; native E3SM ELI from
    ``run_process_native_eli.py``. Raises ``FileNotFoundError`` listing every
    file still missing afterwards, and returns the commands that were run.

    ``init_years`` maps an E3SM cache tag to its ``init_years_by_month``
    (as in ``E3SM_CASES``): a tag is built only for the months it covers, with
    sparse start years passed as ``--init-years-by-month``. An existing file
    for sparse years is rebuilt when it does not hold exactly those years.
    """
    if mode not in {"auto", "rebuild", "require"}:
        raise ValueError("mode must be 'auto', 'rebuild', or 'require'")
    if eli_grid not in {"native", "regridded"}:
        raise ValueError("eli_grid must be 'native' or 'regridded'")
    diag_root = Path(diag_root)

    from esp_lab.utils.sst_utils import SST_PREPROCESSING_VERSION
    from esp_lab.diagnostics.config import (
        DEFAULT_CLIMATOLOGY_END_YEAR,
        DEFAULT_CLIMATOLOGY_START_YEAR,
    )

    def outdated(path: Path) -> bool:
        # Files from run_process_sst_index.py record the SST preparation (land
        # mask) and climatology they used; others are rebuilt like a missing file.
        try:
            with xr.open_dataset(path, decode_times=False) as dataset:
                attrs = dict(dataset.attrs)
        except Exception:
            return False  # unreadable files are reported where they are loaded
        version = attrs.get("sst_preprocessing_version")
        if version is not None and int(version) != int(SST_PREPROCESSING_VERSION):
            return True
        requested = tuple(int(year) for year in climatology_years)
        if "climatology_year_start" in attrs:
            recorded = (int(attrs["climatology_year_start"]), int(attrs["climatology_year_end"]))
        else:  # written before the climatology was recorded: the default period
            recorded = (DEFAULT_CLIMATOLOGY_START_YEAR, DEFAULT_CLIMATOLOGY_END_YEAR)
        return recorded != requested

    def wrong_years(path: Path, sparse: Mapping[int, Sequence[int]]) -> bool:
        match = re.search(r"_init(\d{2})_", path.name)
        wanted = sparse.get(int(match.group(1))) if match else None
        if wanted is None:
            return False
        try:
            with xr.open_dataset(path, decode_times=False) as dataset:
                held = set(initialization_years(dataset["Y"].values).tolist())
        except Exception:
            return True
        return held != set(map(int, wanted))

    def stale(files: Sequence[Path], *, check_version: bool = True, sparse=None) -> bool:
        if mode == "rebuild":
            return True
        if any(not Path(path).is_file() for path in files):
            return True
        if sparse and any(wrong_years(Path(path), sparse) for path in files):
            return True
        return check_version and any(outdated(Path(path)) for path in files)

    def span_args(months: Sequence[int], sparse: Mapping[int, Sequence[int]], force: bool) -> list[str]:
        return [
            "--init-months", *map(str, months),
            "--year-start", str(year_start), "--year-end", str(year_end),
            *(["--init-years-by-month", *format_init_years_arg(sparse)] if sparse else []),
            "--nlead", str(nlead), "--workers", str(workers),
            *(["--force"] if force else []),
        ]

    def sst_index(months, sparse=None, force=mode == "rebuild"):
        return [
            sys.executable, str(SST_INDEX_SCRIPT), *span_args(months, sparse or {}, force),
            "--climy0", str(climatology_years[0]), "--climy1", str(climatology_years[1]),
        ]
    commands: list[list[str]] = []
    if mode != "require":
        obs_regions = [index for index, files in obs_files.items() if stale(files)]
        if obs_regions:
            obs_dir = Path(next(iter(next(iter(obs_files.values()))))).parent
            commands.append([
                *sst_index(init_months), "--sources", "obs", "--regions", *obs_regions,
                "--obs-outdir", str(obs_dir),
            ])
        native_by_span: dict[tuple, list[str]] = {}
        for tag, files_by_index in model_files.items():
            coverage = (init_years or {}).get(tag)
            months = [m for m in init_months
                      if case_init_years(coverage, m, (year_start, year_end)) != []]
            sparse = sparse_init_years(coverage, months, (year_start, year_end))
            # Native E3SM ELI reads ocean-only MPAS SST (no land mask), so only
            # a missing file (or one with other start years) triggers its rebuild.
            native = tag != SMYLE_CACHE_TAG and eli_grid == "native"
            regions = [
                index for index, files in files_by_index.items()
                if stale(files, check_version=not (native and index == "ELI"), sparse=sparse)
            ]
            # The SST-index processor does not check start years, so files
            # holding other years are only replaced when forced.
            force = mode == "rebuild" or any(
                wrong_years(Path(path), sparse)
                for index in regions for path in files_by_index[index] if Path(path).is_file()
            )
            nens = int(ensemble_sizes[tag])
            if tag == SMYLE_CACHE_TAG:
                if regions:
                    commands.append([
                        *sst_index(init_months), "--sources", "smyle", "--regions", *regions,
                        "--smyle-outdir", str(diag_root / tag),
                        "--smyle-benchmark-dir", str(SMYLE_BENCHMARK_DIR),
                        "--smyle-nens", str(nens),
                    ])
                continue
            if "ELI" in regions and eli_grid == "native":
                key = (nens, tuple(months), tuple((m, tuple(y)) for m, y in sparse.items()))
                native_by_span.setdefault(key, []).append(tag)
                regions.remove("ELI")
            if regions:
                if tag not in E3SM_CASE_PREFIXES:
                    raise KeyError(f"No E3SM case prefix known for cache tag {tag!r}")
                commands.append([
                    *sst_index(months, sparse, force), "--sources", "e3sm", "--regions", *regions,
                    "--outdir", str(diag_root),
                    "--e3sm-case-prefix", E3SM_CASE_PREFIXES[tag],
                    "--e3sm-cache-tag", tag, "--e3sm-field", e3sm_field,
                    "--e3sm-nens", str(nens), "--eli-grid", "regridded",
                    *(["--e3sm-data-dir", str(raw_model_root)] if raw_model_root else []),
                ])
        for (nens, months, sparse), tags in native_by_span.items():
            commands.append([
                sys.executable, str(NATIVE_ELI_SCRIPT),
                *span_args(months, dict(sparse), mode == "rebuild"),
                "--cases", *tags, "--outdir", str(diag_root), "--e3sm-nens", str(nens),
            ])
        for command in commands:
            print("Preparing ELI inputs:", " ".join(command[2:]))
            runner(command, check=True)

    required = [
        *(path for files in obs_files.values() for path in files),
        *(path for files_by_index in model_files.values()
          for files in files_by_index.values() for path in files),
    ]
    missing = [Path(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing ELI inputs after derivation_mode={mode!r}:\n"
            + "\n".join(f"  {path}" for path in missing)
        )
    return commands
