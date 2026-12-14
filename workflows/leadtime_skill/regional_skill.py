"""Regional skill-vs-lead figures (2a_atm / 2a_lnd / 2a_ocn / 2a_ice).

Each curve is the area-weighted regional mean of a gridded skill map from the
1a notebooks (ACC and nRMSE), not the skill of a regionally averaged index.
Rows: one per start month (3-month means at each lead season) plus an
"ALL init average" row of monthly-mean skill. Layout and line styles follow
the 3a/4a/5a skill figures.

Skill files are chosen by what they contain, never by modification time:
detrended, full record (no "overlap" subsets), latest verification end year;
monthly caches must match the requested start years and be detrended.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.ticker import MultipleLocator

from esp_lab.paths import leadtime_acc_dir
from esp_lab.plot_styles import FORECAST_SYSTEM_ORDER, system_style
from workflows.leadtime_skill.regional_acc import regional_skill_metrics

_MONTH_LETTERS = "JFMAMJJASOND"
_YEAR_SPAN = re.compile(r"_y(\d{4})-(\d{4})")
_TRUE = {1, "1", "true", "True", True}

# Bounds are (west, east, south, north); longitudes may wrap (west > east).
# Tropics/extratropics split at 20 degrees as in the WMO standard verification
# of long-range forecasts. Ocean and land regions keep only ocean or land cells.
REGIONS: dict[str, dict[str, object]] = {
    # --- atmosphere (fields defined everywhere) ---
    "global": {"bounds": (0.0, 360.0, -90.0, 90.0), "mask": None, "label": "Global"},
    "land": {"bounds": (0.0, 360.0, -90.0, 90.0), "mask": "land", "label": "Land"},
    "ocean": {"bounds": (0.0, 360.0, -90.0, 90.0), "mask": "ocean", "label": "Ocean"},
    "tropics": {"bounds": (0.0, 360.0, -20.0, 20.0), "mask": None, "label": "Tropics (20°S–20°N)"},
    "nhex": {"bounds": (0.0, 360.0, 20.0, 90.0), "mask": None, "label": "NH Extratropics (20–90°N)"},
    "shex": {"bounds": (0.0, 360.0, -90.0, -20.0), "mask": None, "label": "SH Extratropics (20–90°S)"},
    # Broad diagnostic boxes; use AR6 polygons for formal continental claims.
    "na_box": {"bounds": (-170.0, -50.0, 20.0, 75.0), "mask": None, "label": "North America"},
    "eurasia_box": {"bounds": (-10.0, 180.0, 20.0, 75.0), "mask": None, "label": "Eurasia"},
    "conus": {"bounds": (-124.78, -66.92, 24.7, 49.4), "mask": None, "label": "CONUS"},
    # --- ocean basins (ocean cells only) ---
    "global_ocean": {"bounds": (0.0, 360.0, -90.0, 90.0), "mask": "ocean", "label": "Global ocean"},
    "tropical_pacific": {"bounds": (120.0, 290.0, -20.0, 20.0), "mask": "ocean", "label": "Tropical Pacific"},
    "tropical_atlantic": {"bounds": (-70.0, 20.0, -20.0, 20.0), "mask": "ocean", "label": "Tropical Atlantic"},
    "tropical_indian": {"bounds": (40.0, 120.0, -20.0, 20.0), "mask": "ocean", "label": "Tropical Indian Ocean"},
    "north_pacific": {"bounds": (120.0, 250.0, 20.0, 65.0), "mask": "ocean", "label": "North Pacific"},
    "north_atlantic": {"bounds": (-80.0, 0.0, 20.0, 65.0), "mask": "ocean", "label": "North Atlantic"},
    # Subpolar gyre: the best-documented source of decadal skill.
    "subpolar_north_atlantic": {"bounds": (-60.0, -10.0, 45.0, 65.0), "mask": "ocean",
                                "label": "Subpolar North Atlantic"},
    # North of the Antarctic shelf and most sea ice (HadISST holds SST at freezing there).
    "southern_ocean": {"bounds": (0.0, 360.0, -70.0, -50.0), "mask": "ocean", "label": "Southern Ocean (50–70°S)"},
    # --- land (land cells only) ---
    "global_land": {"bounds": (0.0, 360.0, -90.0, 90.0), "mask": "land", "label": "Global land"},
    "tropical_land": {"bounds": (0.0, 360.0, -20.0, 20.0), "mask": "land", "label": "Tropical land (20°S–20°N)"},
    "nh_extratropical_land": {"bounds": (0.0, 360.0, 20.0, 90.0), "mask": "land",
                              "label": "NH extratropical land (20–90°N)"},
    "north_america_land": {"bounds": (-170.0, -50.0, 15.0, 75.0), "mask": "land", "label": "North America"},
    "conus_land": {"bounds": (-124.78, -66.92, 24.7, 49.4), "mask": "land", "label": "CONUS"},
    "south_america": {"bounds": (-85.0, -30.0, -60.0, 15.0), "mask": "land", "label": "South America"},
    "europe": {"bounds": (-10.0, 40.0, 35.0, 72.0), "mask": "land", "label": "Europe"},
    "asia": {"bounds": (40.0, 180.0, 5.0, 75.0), "mask": "land", "label": "Asia"},
    "eurasia_land": {"bounds": (-10.0, 180.0, 20.0, 75.0), "mask": "land", "label": "Eurasia"},
    "africa": {"bounds": (-18.0, 52.0, -35.0, 37.0), "mask": "land", "label": "Africa"},
    "australia": {"bounds": (110.0, 155.0, -45.0, -10.0), "mask": "land", "label": "Australia"},
    # --- sea ice: polar caps used by 1a_ice (poleward of 50 degrees) ---
    "arctic": {"bounds": (0.0, 360.0, 50.0, 90.0), "mask": None, "label": "Arctic (50–90°N)"},
    "antarctic": {"bounds": (0.0, 360.0, -90.0, -50.0), "mask": None, "label": "Antarctic (50–90°S)"},
}

FIGURE_SETTINGS = {
    "font_size": 12, "line_width": 1.6, "marker_size": 5.0, "fig_width": 13.0,
    "row_height": 2.5, "top_inches": 0.45, "bottom_inches": 0.55, "legend_inches": 0.3,
    "acc_ylim": (-0.2, 1.0), "acc_reference": 0.0, "nrmse_reference": 1.0,
    "max_seasonal_lead": 21, "monthly_label": "ALL init average (monthly)",
    "init_labels": {2: "FEB init", 5: "MAY init", 8: "AUG init", 11: "NOV init"},
}


# ---------------------------------------------------------------------------
# Choosing skill files by content
# ---------------------------------------------------------------------------
def _year_span(path: Path) -> tuple[int, int] | None:
    match = _YEAR_SPAN.search(path.name)
    return (int(match.group(1)), int(match.group(2))) if match else None


def select_seasonal_skill_file(directory: Path, init_month: int) -> Path | None:
    """Detrended full-record seasonal skill map with the latest verification end
    year (ties: longer record, then coarser grid). ``None`` if there is none."""
    candidates = []
    for path in sorted(Path(directory).glob("*.nc")):
        if "overlap" in path.name:
            continue
        span = _year_span(path)
        try:
            with xr.open_dataset(path) as dataset:
                attrs = dataset.attrs
                usable = (
                    int(attrs.get("initialization_month", -1)) == int(init_month)
                    and attrs.get("detrend") in _TRUE
                    and "overlap" not in str(attrs.get("cache_kind", ""))
                    and {"corr", "rmse"} <= set(dataset.data_vars)
                    and {"L", "lat", "lon"} <= set(dataset["corr"].dims)
                    and attrs.get("frequency", "seasonal") != "monthly"
                )
                nlat = dataset.sizes.get("lat", 0)
        except (OSError, ValueError):
            continue
        if usable and span:
            candidates.append(((span[1], span[1] - span[0], -nlat), path))
    return max(candidates)[1] if candidates else None


def select_monthly_skill_file(
    directory: Path, init_month: int, year_range: tuple[int, int],
    climatology_years: tuple[int, int] | None = None,
) -> Path | None:
    """Detrended monthly skill cache for exactly the requested start years.

    ``climatology_years`` narrows the choice when given. More than one
    matching file raises instead of taking whichever sorts first.
    """
    matches: list[Path] = []
    for path in sorted(Path(directory).glob("*.nc")):
        try:
            with xr.open_dataset(path) as dataset:
                attrs = dataset.attrs
                if (
                    attrs.get("frequency") == "monthly"
                    and int(attrs.get("initialization_month", -1)) == int(init_month)
                    and int(attrs.get("initialization_year_start", -1)) == int(year_range[0])
                    and int(attrs.get("initialization_year_end", -1)) == int(year_range[1])
                    and attrs.get("detrend") in _TRUE
                    and dataset.sizes.get("L", 0) >= 23
                    and (
                        climatology_years is None
                        or (
                            int(attrs.get("climatology_year_start", -1)) == int(climatology_years[0])
                            and int(attrs.get("climatology_year_end", -1)) == int(climatology_years[1])
                        )
                    )
                ):
                    matches.append(path)
        except (OSError, ValueError):
            continue
    if len(matches) > 1:
        listing = "\n  ".join(map(str, matches))
        raise ValueError(
            f"Several monthly skill files match init {int(init_month):02d} "
            f"{year_range[0]}-{year_range[1]}; pass climatology_years or remove "
            f"the extra files:\n  {listing}"
        )
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def season_label(centre_month: int) -> str:
    return "".join(_MONTH_LETTERS[(int(centre_month) - 2 + i) % 12] for i in range(3))


def _axis_range(values: np.ndarray, base: tuple[float, float] | None, *, cap: float | None = None):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return base or (0.0, 1.0)
    low, high = np.floor((finite.min() - 0.03) * 10) / 10, np.ceil((finite.max() + 0.03) * 10) / 10
    if base is not None:
        low, high = min(low, base[0]), max(high, base[1])
    return low, (min(high, cap) if cap is not None else high)


def plot_regional_skill(
    seasonal: Mapping[tuple[str, int], xr.Dataset],
    monthly: Mapping[tuple[str, int], xr.Dataset],
    *,
    region: str,
    title: str,
    init_months: Sequence[int],
    settings: Mapping[str, object] = FIGURE_SETTINGS,
):
    """ACC | nRMSE skill-vs-lead figure for one region.

    ``seasonal``/``monthly`` map (system label, start month) to regional
    metrics with ``corr``/``rmse`` along ``L`` and ``region``. Markers are all
    filled: a regional mean of gridded skill carries no significance test.
    """
    s = dict(FIGURE_SETTINGS, **settings)
    fontz = s["font_size"]
    systems = [label for label in FORECAST_SYSTEM_ORDER if any(k[0] == label for k in seasonal)]
    systems += sorted({k[0] for k in seasonal} - set(systems))
    nrow = len(init_months) + 1
    top = s["top_inches"] + 0.22 * title.count("\n")
    height = nrow * s["row_height"] + top + s["bottom_inches"] + s["legend_inches"]
    fig, axes = plt.subplots(nrow, 2, figsize=(s["fig_width"], height), squeeze=False)

    def curve(metrics, metric):
        return metrics[metric].sel(region=region)

    for col, metric in enumerate(("corr", "rmse")):
        values = np.concatenate([
            np.asarray(curve(ds, metric).values, dtype=float).ravel()
            for ds in (*seasonal.values(), *monthly.values())
        ] or [np.array([np.nan])])
        ylim = (_axis_range(values, s["acc_ylim"], cap=1.0) if metric == "corr"
                else _axis_range(values, (0.8, 1.1)))
        reference = s["acc_reference"] if metric == "corr" else s["nrmse_reference"]
        for row in range(nrow):
            ax = axes[row, col]
            monthly_row = row == nrow - 1
            month = None if monthly_row else int(init_months[row])
            label = s["monthly_label"] if monthly_row else s["init_labels"].get(month, f"{month:02d} init")
            ax.set_title(f"({chr(97 + row * 2 + col)}) {label}", loc="left", fontsize=fontz)
            if row == 0:
                ax.set_title("ACC" if metric == "corr" else "nRMSE", loc="center", fontsize=fontz)
            ticks = None
            for system in systems:
                style = system_style(system)
                if monthly_row:
                    by_month = [curve(monthly[(system, m)], metric) for m in init_months if (system, m) in monthly]
                    if len(by_month) != len(init_months):
                        continue
                    data = xr.concat(by_month, dim="startmonth", join="outer").mean("startmonth", skipna=False)
                    x = np.asarray(data["L"].values, dtype=float)
                else:
                    if (system, month) not in seasonal:
                        continue
                    data = curve(seasonal[(system, month)], metric)
                    data = data.sel(L=[lead for lead in data["L"].values if lead <= s["max_seasonal_lead"]])
                    x = np.asarray(data["L"].values, dtype=float) - 2
                    if ticks is None:
                        # Lead L is the centre month of the season: init + L - 1 (May, L=3 -> Jul -> JJA).
                        ticks = [(int(lead) - 2, season_label((month + int(lead) - 2) % 12 + 1))
                                 for lead in data["L"].values]
                ax.plot(x, data.values, color=style["color"], linestyle=style["linestyle"],
                        linewidth=s["line_width"], marker=style["marker"], markersize=s["marker_size"],
                        label=system)
            if monthly_row:
                ax.set_xticks(np.arange(1, 25, 2))
                ax.set_xticks(np.arange(2, 25, 2), minor=True)
                ax.set_xlim(0.5, 24.5)
                ax.set_xlabel("Lead time (months)", fontsize=fontz * 0.95)
            elif ticks:
                ax.set_xticks([t for t, _ in ticks])
                ax.set_xticklabels([f"{number}:{name}" for number, (_, name) in enumerate(ticks, start=1)])
                ax.set_xlim(ticks[0][0] - 1.5, ticks[-1][0] + 1.5)
            ax.axhline(reference, color="black", linewidth=1.0)
            ax.set_ylim(*ylim)
            if metric == "corr":
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
            ax.yaxis.set_minor_locator(MultipleLocator(0.1))
            ax.grid(True, which="both", color="0.82", linewidth=0.6)
            ax.tick_params(labelsize=fontz * 0.95)
            ax.set_ylabel("ACC" if metric == "corr" else "nRMSE", fontsize=fontz * 0.95)

    handles, labels = [], []
    for ax in axes[:, 1]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.08 / height),
               ncol=max(1, len(labels)), fontsize=fontz * 0.8, frameon=False,
               handlelength=2.2, columnspacing=1.6)
    fig.suptitle(title, fontsize=fontz * 1.15, fontweight="bold", y=1.0 - 0.12 / height)
    fig.tight_layout(rect=[0.02, (s["legend_inches"] + 0.1) / height, 0.99, 1.0 - top / height])
    return fig


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _masked(skill: xr.Dataset, min_obs_std: float | None) -> xr.Dataset:
    """Blank cells whose observed standard deviation is below ``min_obs_std``
    (sea ice: cells that are almost never, or always, ice covered)."""
    if not min_obs_std or "sig_obs" not in skill:
        return skill
    keep = skill["sig_obs"] >= float(min_obs_std)
    return skill.assign(corr=skill["corr"].where(keep), rmse=skill["rmse"].where(keep))


def run_regional_skill(
    *,
    realm: str,
    fields: Mapping[str, Mapping[str, object]],
    systems: Mapping[str, str],
    diag_root: str | Path,
    figure_dir: str | Path,
    save_figure: Callable[..., None],
    monthly_builder: Callable[..., object] | None,
    smyle_builder: Callable[..., object] | None = None,
    init_months: Sequence[int] = (5, 11),
    year_range: tuple[int, int] = (1980, 2018),
    cache_mode: str = "auto",
    regions: Sequence[str] | None = None,
    show: bool = True,
) -> list[Path]:
    """Make every region's figure for each field.

    ``fields[field]`` holds ``label``, ``regions`` and optionally ``smyle``
    (True when CESM-SMYLE skill exists for the field) and ``min_obs_std``.
    ``systems`` maps display label to cache tag (E3SM only; CESM-SMYLE is added
    per field). Builders are called as ``builder(field=..., force_compute=...)``
    and must write monthly caches readable by :func:`select_monthly_skill_file`.
    """
    if cache_mode not in {"auto", "rebuild", "require"}:
        raise ValueError("cache_mode must be auto, rebuild or require")
    diag_root, figure_dir = Path(diag_root), Path(figure_dir)
    written: list[Path] = []
    for field, setup in fields.items():
        sources = dict(systems)
        if setup.get("smyle"):
            sources["CESM-SMYLE"] = "CESM-SMYLE"
        if cache_mode != "require":
            force = cache_mode == "rebuild"
            if monthly_builder is not None:
                monthly_builder(field=field, force_compute=force)
            if setup.get("smyle") and smyle_builder is not None:
                smyle_builder(field=field, force_compute=force)
        seasonal_files, monthly_files, missing = {}, {}, []
        for label, tag in sources.items():
            for month in init_months:
                seasonal_path = select_seasonal_skill_file(
                    leadtime_acc_dir(tag, "skill", realm, field, root=diag_root), month)
                monthly_path = select_monthly_skill_file(
                    leadtime_acc_dir(tag, "skill_monthly", realm, field, root=diag_root), month, year_range)
                if seasonal_path is None:
                    missing.append(f"{label} init {month:02d}: seasonal skill (run 1a_{realm} for {field})")
                if monthly_path is None:
                    missing.append(f"{label} init {month:02d}: monthly skill {year_range[0]}-{year_range[1]}")
                seasonal_files[(label, month)] = seasonal_path
                monthly_files[(label, month)] = monthly_path
        if missing:
            raise FileNotFoundError(f"{realm}/{field} regional skill inputs missing:\n  " + "\n  ".join(missing))
        for key in seasonal_files:
            print(f"{field} {key}: {seasonal_files[key].name} | {monthly_files[key].name}")

        region_specs = {name: REGIONS[name] for name in (regions or setup["regions"])}
        seasonal = {key: regional_skill_metrics(_masked(xr.open_dataset(path).load(), setup.get("min_obs_std")),
                                                region_specs)
                    for key, path in seasonal_files.items()}
        monthly = {key: regional_skill_metrics(_masked(xr.open_dataset(path).load(), setup.get("min_obs_std")),
                                               region_specs)
                   for key, path in monthly_files.items()}
        # Land skill files carry the years their reference covers (e.g. TWS from
        # 2002), not the forecast start years; name both when they differ.
        spans = sorted({_year_span(path) for path in seasonal_files.values()} - {None})
        period = f"{year_range[0]}–{year_range[1]}"
        verified = ", ".join(f"{a}–{b}" for a, b in spans if (a, b) != tuple(year_range))
        if verified:
            period += f" | verified {verified}"
        for region, spec in region_specs.items():
            title = f"{field} ({setup['label']}) — {spec['label']}\nForecasts started {period}"
            fig = plot_regional_skill(seasonal, monthly, region=region, title=title, init_months=init_months)
            path = figure_dir / f"fig_regional_acc_nrmse_{realm}_{field.lower()}_{region}.png"
            save_figure(
                fig, path, mode="", metric="regional_acc_nrmse_skill",
                title=f"{field} ({setup['label']}): {spec['label']} skill vs lead",
                caption=(
                    "Each curve is the area-weighted regional mean of gridded ACC / nRMSE "
                    "(not the skill of a regional-mean index). MAY/NOV rows: 3-month means; "
                    f"bottom row: monthly means averaged over start months. Forecasts started {period}, "
                    "detrended."
                ),
                dpi=300,
            )
            print("Saved figure:", path)
            written.append(path)
            if show:
                plt.show()
            else:
                plt.close(fig)
    return written


__all__ = [
    "FIGURE_SETTINGS", "REGIONS", "plot_regional_skill", "run_regional_skill",
    "season_label", "select_monthly_skill_file", "select_seasonal_skill_file",
]
