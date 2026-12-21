"""Figures for the seasonal probabilistic skill notebooks (1d and 2b).

Layouts follow the existing lead-time figures so the new products read the
same way in the gallery:

* :func:`plot_score_overview` -- the 1a ACC overview: one column per
  (system, start month), one row per lead season, ``lead: season`` badge at
  the lower right, stippled significant cells with their area share at the
  lower left, horizontal colour bar.
* :func:`plot_case_difference` -- the 1a/1b case-difference figure: MAY and
  NOV column blocks separated by a divider, experiment minus control.
* :func:`plot_regional_scores`, :func:`plot_rank_histograms`,
  :func:`plot_reliability` and :func:`plot_paired_differences` -- the 2a
  skill-vs-lead style (panel letters, ``1:JJA`` ticks, black reference line,
  one style per forecast system, legend below).

Every function returns the figure; saving and gallery registration stay in the
notebook (``mov.save_figure``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.offsetbox import AnchoredText
from matplotlib.ticker import MultipleLocator

from esp_lab import probabilistic_skill as ps
from esp_lab.leadtime_plot_utils import (
    add_lead_badge,
    add_missing_map_panel,
    polar_projection,
    seasonal_label,
    style_global_map_axis,
    style_polar_map_axis,
)
from esp_lab.plot_styles import FORECAST_SYSTEM_ORDER, system_style
from esp_lab.utils import mapplot_utils as maps
from esp_lab.utils.colormap_utils import blue2red_cmap
from workflows.leadtime_skill.regional_nrmse import season_label

INIT_MONTH_NAMES = {1: "JAN", 2: "FEB", 3: "MAR", 4: "APR", 5: "MAY", 6: "JUN",
                    7: "JUL", 8: "AUG", 9: "SEP", 10: "OCT", 11: "NOV", 12: "DEC"}

# Colour scales. ``ci``/``cmin``/``cmax`` follow mapplot_utils; ``centre`` is the
# no-skill value drawn white (spread/RMSE is centred on 1, not 0).
METRICS: dict[str, dict[str, object]] = {
    "rpss": {"label": "RPSS", "long": "tercile RPSS", "ci": 0.05, "cmin": -0.5, "cmax": 0.5, "centre": 0.0,
             "significance": True, "diff_ci": 0.05, "diff_max": 0.3},
    "crpss": {"label": "CRPSS", "long": "CRPSS", "ci": 0.05, "cmin": -0.5, "cmax": 0.5, "centre": 0.0,
              "significance": True, "diff_ci": 0.05, "diff_max": 0.3},
    "rocss_above": {"label": "ROCSS (upper tercile)", "long": "upper-tercile ROCSS", "ci": 0.1, "cmin": -1.0,
                    "cmax": 1.0, "centre": 0.0, "significance": True, "diff_ci": 0.1, "diff_max": 0.6},
    "rocss_below": {"label": "ROCSS (lower tercile)", "long": "lower-tercile ROCSS", "ci": 0.1, "cmin": -1.0,
                    "cmax": 1.0, "centre": 0.0, "significance": True, "diff_ci": 0.1, "diff_max": 0.6},
    "spread_ratio": {"label": "Spread / RMSE", "long": "spread/RMSE ratio", "ci": 0.1, "cmin": 0.3, "cmax": 1.7,
                     "centre": 1.0, "significance": False, "diff_ci": 0.05, "diff_max": 0.5},
}
CURVE_METRICS = ("rpss", "crpss", "rocss_above", "rocss_below", "spread_ratio")
DIFFERENCE_METRICS = ("rpss", "crpss", "spread_ratio")

# 1a overview geometry (1a_atm "Read saved ... skill data and plot side by side" cell).
OVERVIEW = {
    "global": {"col_width": 5.0, "row_height": 3.0, "cbar": [0.25, 0.055, 0.5, 0.02]},
    "polar": {"col_width": 3.6, "row_height": 3.6, "cbar": [0.15, 0.055, 0.7, 0.02]},
    "font_size": 20, "max_leads": 7, "tight_layout_rect": [0, 0.16, 1, 0.985], "bottom": 0.10, "wspace": 0.05,
    "suptitle_y": 0.995, "latlim": 80, "marker_size": 5, "dpi": 300,
    "lon_ticks": [-160, -80, 0, 80, 160], "lat_ticks": [-60, -30, 0, 30, 60],
    "tick_length": 2.5, "tick_width": 0.5, "grid_linewidth": 0.35, "grid_color": "0.35", "grid_alpha": 0.35,
    "lead_label_bbox": {"facecolor": (1, 1, 1, 0.72), "edgecolor": "black", "linewidth": 0.3,
                        "boxstyle": "round,pad=0.1"},
    "value_bbox": {"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "lightgray",
                   "alpha": 0.85, "linewidth": 0.8},
}
# 1a case-difference geometry (WORKFLOW_SETTINGS["final_acc_figures"]["case_difference"]).
CASE_DIFFERENCE = {
    "global": {"col_width": 8.0, "row_height": 2.55},
    "polar": {"col_width": 4.6, "row_height": 4.3},
    "font_size": 18, "title_font_scale": 1.1, "month_header_font_scale": 1.0, "axis_label_font_scale": 0.75,
    "lead_label_font_scale": 0.75, "colorbar_tick_font_scale": 0.8, "title_y": 0.992,
    "layout_edges": (0.035, 0.10, 0.995, 0.91), "month_header_y": 0.945, "divider_y0": 0.085,
    "divider_y1": 0.91, "divider_color": "0.25", "divider_linewidth": 1.0, "layout_pad": 0.3,
    "layout_h_pad": 0.15, "layout_w_pad": 0.1, "subplot_top": 0.91, "subplot_bottom": 0.10,
    "subplot_hspace": 0.025, "subplot_wspace": 0.02, "section_gap": 0.04,
    "colorbar_rect": (0.30, 0.025, 0.40, 0.014), "dpi": 300,
}
# Layout for the 1d rank histograms and reliability diagrams.
CURVES = {"font_size": 12, "line_width": 1.6, "marker_size": 5.0, "col_width": 6.2, "row_height": 2.5,
          "top_inches": 0.45, "bottom_inches": 0.55, "legend_inches": 0.3, "dpi": 300}


# ---------------------------------------------------------------- helpers
def ordered_systems(labels) -> list[str]:
    """Systems in the shared legend order (CESM-SMYLE first in maps as in 1a)."""
    labels = list(dict.fromkeys(labels))
    known = [label for label in FORECAST_SYSTEM_ORDER if label in labels]
    return known + [label for label in labels if label not in known]


def _is_benchmark(label: str) -> bool:
    return label.startswith("CESM-SMYLE")


def _map_systems(labels) -> list[str]:
    """CESM-SMYLE columns first, as in the 1a maps."""
    labels = ordered_systems(labels)
    return [x for x in labels if _is_benchmark(x)] + [x for x in labels if not _is_benchmark(x)]


def monthly_lead(lead_coordinate) -> int:
    """Seasonal lead coordinate (3, 6, ...) as the 1a map label (first lead month: 1, 4, ...)."""
    return int(lead_coordinate) - 2


def lead_season(lead_coordinate) -> int:
    """Lead-season number of a seasonal lead coordinate (L=3 -> 1, L=9 -> 3).

    Taken from the coordinate itself, so it stays right when some lead seasons
    were dropped (e.g. snow seasons without reference data).
    """
    return int(lead_coordinate) // 3


def lead_season_ticks(data, init_month: int) -> list[str]:
    """2a-style tick labels ``1:JJA`` numbered by the native lead season."""
    return [f"{lead_season(lead)}:{seasonal_label(init_month, monthly_lead(lead))}"
            for lead in np.atleast_1d(data["L"].values)]


def filled_leads(datasets, variable: str, max_leads: int | None = None) -> list[int]:
    """Lead positions with data in every dataset (all leads are positions 0..L-1)."""
    datasets = list(datasets)
    nlead = min(ds.sizes["L"] for ds in datasets)
    keep = [i for i in range(nlead)
            if all(bool(ds[variable].isel(L=i).notnull().any()) for ds in datasets)]
    return keep[:max_leads] if max_leads else keep


def _cmap(metric: str, *, difference: bool = False):
    spec = METRICS[metric]
    if difference:
        top = float(spec["diff_max"])
        ci, cmin, cmax, centre = float(spec["diff_ci"]), -top, top, 0.0
    else:
        ci, cmin, cmax, centre = (float(spec[k]) for k in ("ci", "cmin", "cmax", "centre"))
    levels = np.round(np.arange(cmin, cmax + ci / 2, ci), 6)
    return ci, cmin, cmax, blue2red_cmap(levels - centre)


def _significant_share(sig, valid, *, latlim=None):
    lat = valid["lat"]
    keep = valid & (abs(lat) < latlim) if latlim else valid
    area = np.cos(np.deg2rad(lat)).clip(min=0) * xr.ones_like(valid["lon"])
    total = float(area.where(keep).sum())
    return float(area.where(keep & sig).sum()) / total if total > 0 else np.nan


def _area_mean(field, *, latlim=None):
    lat = field["lat"]
    keep = field.notnull() & (abs(lat) < latlim) if latlim else field.notnull()
    w = (np.cos(np.deg2rad(lat)) * xr.ones_like(field["lon"])).where(keep, 0.0)
    total = float(w.sum())
    return float((field.fillna(0) * w).sum()) / total if total > 0 else np.nan


def _value_badge(ax, text, font_size, bbox):
    ax.text(0.02, 0.05, text, fontsize=font_size, fontweight="bold", bbox=dict(bbox), zorder=10,
            transform=ax.transAxes, ha="left", va="bottom")


def _lead_label(ax, text, font_size, bbox):
    label = AnchoredText(text, loc="lower right", frameon=True, pad=0.25, borderpad=0.35,
                         prop=dict(size=font_size, weight="bold", family="monospace"))
    label.patch.set(**bbox)
    ax.add_artist(label)


def _style_map(ax, *, kind, row, column, nrows, hemisphere, boundary_lat, label_size):
    style = {k: OVERVIEW[k] for k in ("lon_ticks", "lat_ticks", "tick_length", "tick_width",
                                      "grid_linewidth", "grid_color", "grid_alpha")}
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    if kind == "polar":
        style_polar_map_axis(ax, hemisphere=hemisphere, boundary_lat=boundary_lat, style=style)
    else:
        style_global_map_axis(ax, row=row, column=column, nrows=nrows, label_size=label_size, style=style)


def _panel(fig, data, *, metric, title, nrows, ncols, subplot, projection, font_size, difference=False):
    ci, cmin, cmax, cmap = _cmap(metric, difference=difference)
    return maps.map_pcolor_global_subplot(
        fig, data, data["lon"], data["lat"], ci, cmin, cmax, title, nrows, ncols, subplot, projection,
        cmap=cmap, fontsize=font_size,
    )


# ---------------------------------------------------------------- maps (1a overview)
def plot_score_overview(
    maps_by_key: Mapping[tuple[str, int], xr.Dataset],
    metric: str,
    *,
    title: str,
    significance: Mapping[tuple[str, int], Mapping[str, xr.DataArray]] | None = None,
    hemisphere: str | None = None,
    boundary_lat: float = 50.0,
    max_leads: int = OVERVIEW["max_leads"],
    systems: Sequence[str] | None = None,
):
    """1a-style overview of one score: columns (system, start month), rows lead seasons.

    ``systems`` limits the columns to these labels (default: every system).

    ``maps_by_key[(label, month)]`` comes from :func:`esp_lab.probabilistic_skill.score_maps`.
    Significant cells (``significance[key][metric]``) are stippled and their
    cos-latitude area share is written at the lower left; scores without a test
    (spread/RMSE) show their area mean there instead.
    """
    kind = "polar" if hemisphere else "global"
    geometry = OVERVIEW[kind]
    font = OVERVIEW["font_size"]
    months = sorted({m for _, m in maps_by_key})
    columns = [(m, label) for m in months for label in _map_systems(l for l, _ in maps_by_key)
               if (label, m) in maps_by_key and (systems is None or label in systems)]
    leads = filled_leads((maps_by_key[(label, m)] for m, label in columns), metric, max_leads)
    nrows, ncols = len(leads), len(columns)
    projection = polar_projection(hemisphere) if hemisphere else None
    if projection is None:
        import cartopy.crs as ccrs
        projection = ccrs.PlateCarree()
    fig = plt.figure(figsize=(geometry["col_width"] * ncols, geometry["row_height"] * nrows))
    fig.suptitle(title, fontsize=font * 1.15, fontweight="bold", y=OVERVIEW["suptitle_y"])
    latlim = None if hemisphere else OVERVIEW["latlim"]
    mappable = None
    for i, pos in enumerate(leads):
        for col, (month, label) in enumerate(columns):
            data = maps_by_key[(label, month)][metric].isel(L=pos)
            title_text = f"{label} ({INIT_MONTH_NAMES[month]})" if i == 0 else ""
            ax, mappable = _panel(fig, data, metric=metric, title=title_text, nrows=nrows, ncols=ncols,
                                  subplot=i * ncols + col + 1, projection=projection, font_size=font)
            lead = monthly_lead(data["L"].values)
            _lead_label(ax, f"{lead:2d}: {seasonal_label(month, lead)}", font * 0.85, OVERVIEW["lead_label_bbox"])
            sig = (significance or {}).get((label, month), {}).get(metric)
            if METRICS[metric]["significance"] and sig is not None:
                sig = sig.isel(L=pos) & data.notnull()
                if latlim:
                    sig = sig & (abs(sig["lat"]) < latlim)
                lon2, lat2 = np.meshgrid(data["lon"], data["lat"])
                mask = np.asarray(sig.transpose("lat", "lon"))
                ax.scatter(lon2[mask], lat2[mask], s=OVERVIEW["marker_size"], c="black", linewidth=0,
                           zorder=10, transform=_plate())
                share = _significant_share(sig, data.notnull(), latlim=latlim)
                text = "(n/a)" if not np.isfinite(share) else f"({share * 100:3.1f}% sig.)"
            else:
                mean = _area_mean(data, latlim=latlim)
                text = "(n/a)" if not np.isfinite(mean) else f"(mean {mean:.2f})"
            _value_badge(ax, text, font * 0.7, OVERVIEW["value_bbox"])
            _style_map(ax, kind=kind, row=i, column=col, nrows=nrows, hemisphere=hemisphere,
                       boundary_lat=boundary_lat, label_size=font * 0.8)
    fig.tight_layout(rect=OVERVIEW["tight_layout_rect"])
    fig.subplots_adjust(bottom=OVERVIEW["bottom"], wspace=OVERVIEW["wspace"])
    cbar = fig.colorbar(mappable, cax=fig.add_axes(geometry["cbar"]), orientation="horizontal")
    cbar.set_label(METRICS[metric]["label"], fontsize=font, fontweight="bold")
    cbar.ax.tick_params(labelsize=font * 0.85)
    return fig


def _plate():
    import cartopy.crs as ccrs

    return ccrs.PlateCarree()


# ---------------------------------------------------------------- case difference (1a/1b)
def plot_case_difference(
    maps_by_key: Mapping[tuple[str, int], xr.Dataset],
    metric: str,
    *,
    control: str,
    title: str,
    hemisphere: str | None = None,
    boundary_lat: float = 50.0,
    max_leads: int = OVERVIEW["max_leads"],
):
    """Experiment minus ``control`` for one score, MAY and NOV blocks as in the 1a case-difference figure."""
    cfg = CASE_DIFFERENCE
    kind = "polar" if hemisphere else "global"
    font = cfg["font_size"]
    months = sorted({m for _, m in maps_by_key})
    experiments = [x for x in ordered_systems(l for l, _ in maps_by_key) if x != control and not _is_benchmark(x)]
    columns = [(m, x) for m in months for x in experiments
               if (x, m) in maps_by_key and (control, m) in maps_by_key]
    if not columns:
        raise ValueError(f"No experiment/control pairs for control {control!r}")
    months = list(dict.fromkeys(m for m, _ in columns))
    leads = filled_leads((maps_by_key[k] for m, x in columns for k in ((x, m), (control, m))), metric, max_leads)
    nrows, ncols = len(leads), len(columns)
    projection = polar_projection(hemisphere) if hemisphere else _plate()
    fig = plt.figure(figsize=(cfg[kind]["col_width"] * ncols, cfg[kind]["row_height"] * nrows + 2.4))
    section_gap = cfg["section_gap"] if len(months) > 1 else 0.0
    mappable = None
    for row, pos in enumerate(leads):
        for col, (month, experiment) in enumerate(columns):
            subplot = row * ncols + col + 1
            diff = (maps_by_key[(experiment, month)][metric] - maps_by_key[(control, month)][metric]).isel(L=pos)
            title_text = experiment if row == 0 else ""
            if bool(diff.notnull().any()):
                ax, mappable = _panel(fig, diff, metric=metric, title=title_text, nrows=nrows, ncols=ncols,
                                      subplot=subplot, projection=projection, font_size=font, difference=True)
            else:
                ax = add_missing_map_panel(fig, nrows=nrows, ncols=ncols, subplot=subplot, title=title_text,
                                           message="No data", font_size=font, hemisphere=hemisphere,
                                           boundary_lat=boundary_lat)
            _style_map(ax, kind=kind, row=row, column=col, nrows=nrows, hemisphere=hemisphere,
                       boundary_lat=boundary_lat, label_size=font * cfg["axis_label_font_scale"])
            if col == 0 or columns[col - 1][0] != month:
                lead = monthly_lead(diff["L"].values)
                add_lead_badge(ax, f"lead {lead}: {seasonal_label(month, lead)}",
                               font_size=font * cfg["lead_label_font_scale"])
    fig.suptitle(title, fontsize=font * cfg["title_font_scale"], fontweight="bold", y=cfg["title_y"])
    left, bottom, right, top = cfg["layout_edges"]
    fig.tight_layout(rect=(left, bottom, right - section_gap * (len(months) - 1), top), pad=cfg["layout_pad"],
                     h_pad=cfg["layout_h_pad"], w_pad=cfg["layout_w_pad"])
    fig.subplots_adjust(top=cfg["subplot_top"], bottom=cfg["subplot_bottom"], hspace=cfg["subplot_hspace"],
                        wspace=cfg["subplot_wspace"])
    axes = [ax for ax in fig.axes]
    for group, month in enumerate(months[1:], start=1):
        for row in range(nrows):
            for col in (c for c, (m, _) in enumerate(columns) if m == month):
                ax = axes[row * ncols + col]
                pos = ax.get_position()
                ax.set_position([pos.x0 + group * section_gap, pos.y0, pos.width, pos.height])
    for month in months:
        cols = [c for c, (m, _) in enumerate(columns) if m == month]
        x0 = min(axes[c].get_position().x0 for c in cols)
        x1 = max(axes[c].get_position().x1 for c in cols)
        fig.text((x0 + x1) / 2, cfg["month_header_y"], f"{INIT_MONTH_NAMES[month]} initialization",
                 ha="center", va="bottom", fontsize=font * cfg["month_header_font_scale"], fontweight="bold")
    for left_month, right_month in zip(months, months[1:]):
        x_left = max(axes[c].get_position().x1 for c, (m, _) in enumerate(columns) if m == left_month)
        x_right = min(axes[c].get_position().x0 for c, (m, _) in enumerate(columns) if m == right_month)
        fig.add_artist(plt.Line2D([(x_left + x_right) / 2] * 2, [cfg["divider_y0"], cfg["divider_y1"]],
                                  transform=fig.transFigure, color=cfg["divider_color"],
                                  linewidth=cfg["divider_linewidth"]))
    if mappable is not None:
        cbar = fig.colorbar(mappable, cax=fig.add_axes(cfg["colorbar_rect"]), orientation="horizontal")
        cbar.set_label(rf"$\Delta${METRICS[metric]['label']}", fontsize=font, fontweight="bold")
        cbar.ax.tick_params(labelsize=font * cfg["colorbar_tick_font_scale"])
    return fig


def conus_fields(maps_by_key: Mapping[tuple[str, int], xr.Dataset], metric: str):
    """``fields_by_model[label][month]`` for :func:`esp_lab.leadtime_plot_utils.plot_conus_rmse_panels`."""
    out: dict[str, dict[int, xr.DataArray]] = {}
    for label in _map_systems(l for l, _ in maps_by_key):
        out[label] = {m: ds[metric] for (l, m), ds in maps_by_key.items() if l == label}
    return out


def conus_levels(metric: str):
    """Levels and colour map for the CONUS layout."""
    ci, cmin, cmax, cmap = _cmap(metric)
    return np.round(np.arange(cmin, cmax + ci / 2, ci), 6), cmap


# ---------------------------------------------------------------- 2a-style line figures
def _curve_axes(nrows, ncols, title, *, s, col_width=None, row_height=None):
    top = s["top_inches"] + 0.22 * title.count("\n")
    height = nrows * (row_height or s["row_height"]) + top + s["bottom_inches"] + s["legend_inches"]
    fig, axes = plt.subplots(nrows, ncols, figsize=((col_width or s["col_width"]) * ncols + 0.6, height),
                             squeeze=False)
    return fig, axes, height, top


def _finish_curves(fig, axes, title, height, top, labels, *, s, markers=True):
    handles = []
    for label in labels:
        style = system_style(label)
        handles.append(plt.Line2D([], [], color=style["color"], linestyle=style["linestyle"],
                                  marker=style["marker"] if markers else None, markersize=s["marker_size"],
                                  linewidth=s["line_width"], label=label))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.08 / height),
               ncol=max(1, len(handles)), fontsize=s["font_size"] * 0.8, frameon=False,
               handlelength=2.2, columnspacing=1.6)
    fig.suptitle(title, fontsize=s["font_size"] * 1.15, fontweight="bold", y=1.0 - 0.12 / height)
    fig.tight_layout(rect=[0.02, (s["legend_inches"] + 0.1) / height, 0.99, 1.0 - top / height])
    return fig


def _style_curve_axis(ax, *, s, ticks, reference, letter, row_label, column_label=None):
    ax.set_title(f"({letter}) {row_label}", loc="left", fontsize=s["font_size"])
    if column_label:
        ax.set_title(column_label, loc="center", fontsize=s["font_size"])
    ax.axhline(reference, color="black", linewidth=1.0)
    ax.set_xticks(np.arange(1, len(ticks) + 1))
    ax.set_xticklabels(ticks)
    ax.set_xlim(0.5, len(ticks) + 0.5)
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.grid(True, which="both", color="0.82", linewidth=0.6)
    ax.tick_params(labelsize=s["font_size"] * 0.85)


def plot_regional_scores(
    curves: Mapping[tuple[str, int], xr.Dataset],
    *,
    region: str,
    title: str,
    settings: Mapping[str, float],
    metrics: Sequence[str] = CURVE_METRICS,
):
    """2a-style area-pooled scores vs lead season for one region: columns start months, rows scores.

    ``curves[(label, month)]`` comes from
    :func:`workflows.leadtime_skill.probabilistic_skill.regional_scores`.
    """
    s = settings
    months = sorted({m for _, m in curves})
    labels = ordered_systems(l for l, _ in curves)
    leads = filled_leads((c.sel(region=region) for c in curves.values()), metrics[0])
    fig, axes, height, top = _curve_axes(len(metrics), len(months), title, s=s)
    for col, month in enumerate(months):
        ref = next(c for (l, m), c in curves.items() if m == month)
        ticks = lead_season_ticks(ref.isel(L=leads), month)
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            for label in labels:
                if (label, month) not in curves:
                    continue
                values = curves[(label, month)][metric].sel(region=region).isel(L=leads).values
                style = system_style(label)
                ax.plot(np.arange(1, len(values) + 1), values, color=style["color"], linestyle=style["linestyle"],
                        marker=style["marker"], markersize=s["marker_size"], linewidth=s["line_width"])
            _style_curve_axis(ax, s=s, ticks=ticks, reference=float(METRICS[metric]["centre"]),
                              letter=chr(97 + row * len(months) + col),
                              row_label=f"{INIT_MONTH_NAMES[month]} init",
                              column_label=METRICS[metric]["label"])
            ax.set_ylabel(METRICS[metric]["label"], fontsize=s["font_size"] * 0.95)
    for ax in axes[-1]:
        ax.set_xlabel("Lead season", fontsize=s["font_size"] * 0.95)
    return _finish_curves(fig, axes, title, height, top, labels, s=s)


def plot_rank_histograms(
    scores: Mapping[tuple[str, int], xr.Dataset],
    weights: xr.DataArray,
    *,
    title: str,
    leads: Sequence[int] = (0, 3, 6),
):
    """Rows start months, columns lead seasons: relative frequency of the observed rank (flat = 1).

    The rank is drawn as its position in the ensemble (0 = below every member,
    1 = above every member), so 10- and 20-member systems share an axis. All
    panels share one y range centred on 1. U shape: under-dispersive (the
    observation often falls outside the ensemble); dome: over-dispersive; slope: biased.
    """
    s = CURVES
    months = sorted({m for _, m in scores})
    labels = ordered_systems(l for l, _ in scores)
    positions = [p for p in leads if p in filled_leads(scores.values(), "rps")]
    histograms = {}
    for (label, month), ds in scores.items():
        members = int(ds.attrs.get("ensemble_member_count", int(ds["n_members"].max())))
        for pos in positions:
            counts = ps.rank_histogram(ds["obs_rank"].isel(L=pos), members, weights)
            if counts.sum() > 0:
                histograms[(label, month, pos)] = (counts / counts.mean(), np.linspace(0.0, 1.0, members + 2))
    values = np.concatenate([freq for freq, _ in histograms.values()]) if histograms else np.array([1.0])
    half = max(0.3, float(np.nanmax(np.abs(values - 1.0))) + 0.08)
    half = np.ceil(half * 10) / 10
    # Near-square panels: the histogram shape, not the lead axis, is what is read here.
    fig, axes, height, top = _curve_axes(len(months), len(positions), title, s=s, col_width=4.4, row_height=3.6)
    for row, month in enumerate(months):
        ref = next(ds for (l, m), ds in scores.items() if m == month)
        for col, pos in enumerate(positions):
            ax = axes[row, col]
            ax.axhspan(0.9, 1.1, color="0.92", zorder=0, linewidth=0)
            ax.axhline(1.0, color="black", linewidth=1.0, zorder=1)
            for label in labels:
                if (label, month, pos) not in histograms:
                    continue
                freq, edges = histograms[(label, month, pos)]
                style = system_style(label)
                ax.stairs(freq, edges, baseline=None, color=style["color"], linestyle=style["linestyle"],
                          linewidth=s["line_width"] * 1.2, zorder=3)
            lead = monthly_lead(ref["L"].values[pos])
            ax.set_title(f"({chr(97 + row * len(positions) + col)}) {INIT_MONTH_NAMES[month]} init, "
                         f"lead {lead_season(ref['L'].values[pos])}: {seasonal_label(month, lead)}", loc="left", fontsize=s["font_size"])
            ax.set_xlim(0, 1)
            ax.set_ylim(max(0.0, 1.0 - half), 1.0 + half)
            ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["below all", "", "middle", "", "above all"])
            ax.yaxis.set_minor_locator(MultipleLocator(0.05))
            ax.grid(True, which="major", color="0.85", linewidth=0.6)
            ax.tick_params(labelsize=s["font_size"] * 0.85)
            if col == 0:
                ax.set_ylabel("Relative frequency", fontsize=s["font_size"] * 0.95)
            else:
                ax.tick_params(labelleft=False)
            if row == len(months) - 1:
                ax.set_xlabel("Rank of the observation among the members", fontsize=s["font_size"] * 0.95)
    return _finish_curves(fig, axes, title, height, top, labels, s=s, markers=False)


def plot_reliability(
    scores: Mapping[tuple[str, int], xr.Dataset],
    weights: xr.DataArray,
    *,
    title: str,
    leads: Sequence[int] = (0, 3),
    edges: Sequence[float] = tuple(np.linspace(0.0, 1.0, 11)),
):
    """Rows upper/lower tercile event, columns (start month, lead season): reliability diagrams.

    Diagonal: perfectly reliable; dashed: no skill (half way to the
    climatological frequency 1/3). Marker area grows with the share of cases.
    """
    s = CURVES
    months = sorted({m for _, m in scores})
    labels = ordered_systems(l for l, _ in scores)
    positions = [p for p in leads if p in filled_leads(scores.values(), "rps")]
    columns = [(m, p) for m in months for p in positions]
    events = (("above", "Upper tercile"), ("below", "Lower tercile"))
    fig, axes, height, top = _curve_axes(2, len(columns), title, s=s)
    fig.set_size_inches(4.2 * len(columns) + 0.6, fig.get_size_inches()[1] + 1.4)
    clim = 1 / 3
    for row, (event, event_label) in enumerate(events):
        for col, (month, pos) in enumerate(columns):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], color="black", linewidth=1.0)
            ax.plot([0, 1], [clim / 2, (1 + clim) / 2], color="0.45", linewidth=0.9, linestyle="--")
            ax.axhline(clim, color="0.6", linewidth=0.7, linestyle=":")
            ax.axvline(clim, color="0.6", linewidth=0.7, linestyle=":")
            for label in labels:
                ds = scores.get((label, month))
                if ds is None:
                    continue
                n, pm, of = ps.reliability_counts(ds[f"p_{event}"].isel(L=pos), ds[f"o_{event}"].isel(L=pos),
                                                  edges, weights=weights)
                ok = n > 0
                if not ok.any():
                    continue
                style = system_style(label)
                ax.plot(pm[ok], of[ok], color=style["color"], linestyle=style["linestyle"],
                        linewidth=s["line_width"])
                ax.scatter(pm[ok], of[ok], s=10 + 250 * n[ok] / n.sum(), color=style["color"], zorder=3)
            ref = next(ds for (l, m), ds in scores.items() if m == month)
            lead = monthly_lead(ref["L"].values[pos])
            ax.set_title(f"({chr(97 + row * len(columns) + col)}) {INIT_MONTH_NAMES[month]} init, "
                         f"{lead_season(ref['L'].values[pos])}:{seasonal_label(month, lead)}", loc="left", fontsize=s["font_size"] * 0.95)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.grid(True, which="both", color="0.82", linewidth=0.6)
            ax.tick_params(labelsize=s["font_size"] * 0.8)
            if col == 0:
                ax.set_ylabel(f"{event_label}\nobserved frequency", fontsize=s["font_size"] * 0.9)
            if row == 1:
                ax.set_xlabel("Forecast probability", fontsize=s["font_size"] * 0.9)
    return _finish_curves(fig, axes, title, fig.get_size_inches()[1], top, labels, s=s)


# Fixed colours for the usual system differences (A - B); other pairs take the
# next unused colour of PAIR_FALLBACK_COLORS, so no two pairs share a colour.
PAIR_COLORS = {
    ("E3SMv3-FOSIRL", "E3SMv3-Reanalysis"): "0.45",
    ("E3SMv3-FOSIRL", "CESM-SMYLE"): "tab:blue",
    ("E3SMv3-Reanalysis", "CESM-SMYLE"): "tab:red",
}
PAIR_FALLBACK_COLORS = ("tab:green", "tab:purple", "tab:orange", "tab:brown", "tab:pink", "tab:olive", "tab:cyan")


def pair_style(a: str, b: str, pairs: Sequence[tuple[str, str]]) -> str:
    """Colour of the difference ``a - b`` among ``pairs`` (distinct for every pair)."""
    if (a, b) in PAIR_COLORS:
        return PAIR_COLORS[(a, b)]
    others = [p for p in dict.fromkeys(pairs) if p not in PAIR_COLORS]
    return PAIR_FALLBACK_COLORS[others.index((a, b)) % len(PAIR_FALLBACK_COLORS)]


def plot_paired_differences(
    differences: Mapping[tuple[str, str, int], Mapping[str, np.ndarray]],
    ticks_by_month: Mapping[int, Sequence[str]],
    *,
    title: str,
    settings: Mapping[str, float],
    metrics: Sequence[str] = DIFFERENCE_METRICS,
):
    """Rows start months, columns scores: median A - B with its 95% start-year bootstrap range.

    Each pair has its own colour (:func:`pair_style`); a band that excludes 0
    is a difference the start years resolve.
    """
    s = settings
    months = sorted({m for _, _, m in differences})
    pairs = list(dict.fromkeys((a, b) for a, b, _ in differences))
    fig, axes, height, top = _curve_axes(len(months), len(metrics), title, s=s)
    for row, month in enumerate(months):
        ticks = list(ticks_by_month[month])
        nlead = 0
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            for a, b in pairs:
                pct = differences.get((a, b, month), {}).get(metric)
                if pct is None:
                    continue
                finite = np.flatnonzero(np.isfinite(pct[1]))
                n = int(finite[-1]) + 1 if finite.size else 0
                nlead = max(nlead, n)
                x = np.arange(1, n + 1)
                color = pair_style(a, b, pairs)
                ax.fill_between(x, pct[0][:n], pct[2][:n], color=color, alpha=0.18, linewidth=0)
                ax.plot(x, pct[1][:n], color=color, linestyle="-", marker="o",
                        markersize=s["marker_size"], linewidth=s["line_width"])
            _style_curve_axis(ax, s=s, ticks=ticks[:max(nlead, 1)], reference=0.0,
                              letter=chr(97 + row * len(metrics) + col),
                              row_label=f"{INIT_MONTH_NAMES[month]} init",
                              column_label=f"Δ{METRICS[metric]['label']}" if row == 0 else None)
            ax.set_ylabel(f"Δ{METRICS[metric]['label']}", fontsize=s["font_size"] * 0.95)
    for ax in axes[-1]:
        ax.set_xlabel("Lead season", fontsize=s["font_size"] * 0.95)
    handles = [plt.Line2D([], [], color=pair_style(a, b, pairs), linestyle="-", marker="o", markersize=s["marker_size"], linewidth=s["line_width"], label=f"{a} − {b}")
               for a, b in pairs]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.08 / height),
               ncol=max(1, len(handles)), fontsize=s["font_size"] * 0.8, frameon=False)
    fig.suptitle(title, fontsize=s["font_size"] * 1.15, fontweight="bold", y=1.0 - 0.12 / height)
    fig.tight_layout(rect=[0.02, (s["legend_inches"] + 0.1) / height, 0.99, 1.0 - top / height])
    return fig


__all__ = [
    "CASE_DIFFERENCE", "CURVES", "CURVE_METRICS", "DIFFERENCE_METRICS", "METRICS", "OVERVIEW",
    "conus_fields", "conus_levels", "filled_leads", "lead_season", "lead_season_ticks", "monthly_lead", "ordered_systems",
    "pair_style", "plot_case_difference", "plot_paired_differences", "plot_rank_histograms", "plot_regional_scores",
    "plot_reliability", "plot_score_overview",
]
