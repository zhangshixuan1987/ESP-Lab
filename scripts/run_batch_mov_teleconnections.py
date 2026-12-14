#!/usr/bin/env python3
"""Batch execution of Modes of Variability (MOV) teleconnection diagnostics.

Computes teleconnection NetCDF datasets and generates the 3 diagnostic figures:
1. Multi-panel teleconnection correlation maps
2. Teleconnection fidelity summary (leads vs. metrics)
3. Taylor diagram synthesis

Usage:
    python scripts/run_batch_mov_teleconnections.py
    python scripts/run_batch_mov_teleconnections.py --modes NPO NAO --variables TS PRECT
"""

import argparse
import datetime
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.offsetbox import AnchoredText
import numpy as np
import pandas as pd
import xarray as xr

# Silence proj/gdal warnings if standard paths are present
proj_candidate = os.path.join(sys.prefix, "share", "proj")
if os.path.isdir(proj_candidate) and "PROJ_DATA" not in os.environ:
    os.environ["PROJ_DATA"] = proj_candidate
gdal_candidate = os.path.join(sys.prefix, "share", "gdal")
if os.path.isdir(gdal_candidate) and "GDAL_DATA" not in os.environ:
    os.environ["GDAL_DATA"] = gdal_candidate

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    HAVE_CARTOPY = True
except ImportError:
    HAVE_CARTOPY = False

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from esp_lab.leadtime_plot_utils import seasonal_label
from esp_lab import env_paths
from esp_lab.utils import colormap_utils as mycolors
from workflows.diagnostics import mov_teleconnections as mov_telecon

ALL_MODES = [
    "NAM", "NAO", "SAM", "PNA", "NPO", "EA",
    "SCA", "PSA1", "PSA2", "PDO", "NPGO", "AMO",
]
ALL_VARIABLES = [
    "TREFHT", "TS", "PRECT", "PSL", "SST", "H2OSNO", "H2OSOI",
]

DEFAULT_DIAG_ROOT = str(env_paths.s2d_diag_root())
DEFAULT_OUTPUT_DIR = str(env_paths.s2d_diag_root() / "multimodel" / "leadtime_telec")
DEFAULT_FIGURE_DIR = str(env_paths.figure_root() / "teleconnections")


def initialization_label(month: int) -> str:
    return pd.Timestamp(2000, int(month), 1).strftime("%b").upper()


def display_lead(lead: int) -> int:
    """Convert stored centered-season L coordinate to displayed lead months."""
    return int(lead) - 2


def draw_map(
    ax,
    da,
    *,
    pvalue=None,
    correlation_limits=(-1.0, 1.0),
    correlation_interval=0.1,
    correlation_cutoff=0.5,
    cmap_name="blue2red_acc",
    show_significant=True,
    alpha_sig=0.10,
    sig_hatch="...",
    coastline_color="0.25",
    coastline_width=0.5,
    border_color="0.45",
    border_width=0.2,
    gridline_color="0.65",
    gridline_width=0.25,
    gridline_alpha=0.4,
    gridline_style=":",
):
    lat = "lat" if "lat" in da.coords else "latitude"
    lon = "lon" if "lon" in da.coords else "longitude"
    lower, upper = correlation_limits
    interval = correlation_interval
    levels = np.arange(lower, upper + 0.5 * interval, interval)
    cmap = (
        mycolors.blue2red_acc_cmap(levels, correlation_cutoff)
        if cmap_name == "blue2red_acc" else plt.get_cmap(cmap_name)
    )
    norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)
    kwargs = dict(
        x=lon, y=lat, ax=ax, cmap=cmap, norm=norm,
        add_colorbar=False, transform=ccrs.PlateCarree() if HAVE_CARTOPY else None
    )
    image = da.plot(**{k: v for k, v in kwargs.items() if v is not None})

    if show_significant and pvalue is not None:
        sig = (pvalue.values <= alpha_sig).astype(float)
        if np.any(sig > 0):
            ax.contourf(
                da[lon].values, da[lat].values, sig,
                levels=[0.5, 1.5],
                colors="none",
                hatches=[sig_hatch],
                transform=ccrs.PlateCarree() if HAVE_CARTOPY else None,
            )

    if HAVE_CARTOPY:
        ax.set_global()
        ax.coastlines(linewidth=coastline_width, color=coastline_color)
        ax.add_feature(cfeature.BORDERS, linewidth=border_width, edgecolor=border_color)
        ax.gridlines(linewidth=gridline_width, color=gridline_color, alpha=gridline_alpha, linestyle=gridline_style)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    return image


def plot_correlation_maps(
    metrics_ds: xr.Dataset,
    config: Mapping[str, Any],
    mode: str,
    variable: str,
    out_file: Path,
) -> None:
    fontz = 18
    fs_suptitle = fontz * 1.0
    fs_group_header = fontz * 0.95
    fs_col_title = fontz * 0.9
    fs_cbar_label = fontz * 0.95
    fs_cbar_ticks = fontz * 0.9
    fs_axis_ticks = fontz * 0.9
    fs_badge = fontz * 0.9
    fs_unavailable = fontz * 0.9

    badge_loc = "lower left"
    badge_pad = 0.18
    badge_borderpad = 0.25
    badge_facecolor = (1.0, 1.0, 1.0, 0.85)
    badge_edgecolor = "0.4"
    badge_linewidth = 0.5
    badge_boxstyle = "round,pad=0.15"

    col_width = 3.3
    row_height = 1.75
    width_pad = 0.8
    height_pad = 2.2
    grid_left = 0.035
    grid_right = 0.985
    grid_bottom = 0.08
    grid_top = 0.90
    grid_hspace = 0.07
    grid_wspace = 0.03
    gap_ratio = 0.22

    lon_ticks = [-120, 0, 120]
    lat_ticks = [-60, -30, 0, 30, 60]
    coastline_color = "0.25"
    coastline_width = 0.5
    border_color = "0.45"
    border_width = 0.2
    gridline_color = "0.65"
    gridline_width = 0.25
    gridline_alpha = 0.4
    gridline_style = ":"

    group_header_y = 0.938
    group_line_y = 0.925
    group_line_color = "0.4"
    group_line_width = 1.2
    suptitle_y = 0.985

    colorbar_rect = [0.18, 0.024, 0.64, 0.016]
    colorbar_ticks = config["figures"].get("colorbar_ticks", (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9))
    correlation_limits = config["figures"].get("correlation_limits", (-1.0, 1.0))
    correlation_interval = config["figures"].get("correlation_interval", 0.1)
    correlation_cutoff = config["figures"].get("correlation_cutoff", 0.5)
    cmap_name = config["figures"].get("cmap", "blue2red_acc")

    show_significant = config["figures"].get("show_significant_only", True)
    alpha_sig = config["analysis"].get("alpha", 0.10)

    available_leads = [int(lead) for lead in metrics_ds.L.values]
    configured_leads = config["figures"].get("map_leads", None)
    map_leads = (
        available_leads if configured_leads is None
        else [int(lead) for lead in configured_leads if int(lead) in available_leads]
    )
    plot_systems = [
        s for s in config["selection"]["systems"]
        if s in set(metrics_ds.system.values.astype(str))
    ]
    plot_months = [
        int(m) for m in config["selection"]["init_months"]
        if int(m) in set(map(int, metrics_ds.init_month.values))
    ]
    figure_dpi = config["figures"].get("dpi", 300)
    index_display = mode

    variable_leads = [
        lead for lead in map_leads
        if not metrics_ds.model_correlation.sel(variable=variable, L=lead).isnull().all()
    ]
    if not variable_leads:
        print(f"Skipped correlation maps for {variable}: no valid leads")
        return

    nrows = len(variable_leads)
    nsys = len(plot_systems)
    group_width = nsys + 1
    width_ratios = []
    for month_index in range(len(plot_months)):
        width_ratios.extend([1.0] * group_width)
        if month_index < len(plot_months) - 1:
            width_ratios.append(gap_ratio)
    total_cols = len(width_ratios)
    projection = ccrs.PlateCarree() if HAVE_CARTOPY else None

    fig = plt.figure(figsize=(col_width * len(plot_months) * group_width + width_pad, row_height * nrows + height_pad))
    grid = fig.add_gridspec(
        nrows, total_cols, width_ratios=width_ratios,
        left=grid_left, right=grid_right, bottom=grid_bottom, top=grid_top,
        hspace=grid_hspace, wspace=grid_wspace,
    )
    axes = {}
    image = None

    for month_index, init_month in enumerate(plot_months):
        column_offset = month_index * (group_width + 1)
        for row, lead in enumerate(variable_leads):
            ax = fig.add_subplot(grid[row, column_offset], projection=projection)
            axes[(init_month, "Reference", lead)] = ax
            reference = reference_pvalue = None
            for system in plot_systems:
                candidate = metrics_ds.sel(
                    variable=variable, system=system, init_month=init_month, L=lead
                )
                if not candidate.observed_correlation.isnull().all():
                    reference = candidate.observed_correlation
                    reference_pvalue = candidate.observed_pvalue
                    break
            if reference is None:
                if HAVE_CARTOPY:
                    ax.set_global()
                    ax.coastlines(linewidth=coastline_width, color=coastline_color)
                ax.text(
                    0.5, 0.5, "Unavailable", transform=ax.transAxes,
                    ha="center", va="center", color="0.45", fontsize=fs_unavailable,
                )
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                drawn = draw_map(
                    ax, reference, pvalue=reference_pvalue,
                    correlation_limits=correlation_limits,
                    correlation_interval=correlation_interval,
                    correlation_cutoff=correlation_cutoff,
                    cmap_name=cmap_name,
                    show_significant=show_significant,
                    alpha_sig=alpha_sig,
                )
                image = drawn if image is None else image

            if HAVE_CARTOPY:
                ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
                ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
                ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False))
                ax.yaxis.set_major_formatter(LatitudeFormatter())
                ax.tick_params(
                    labelsize=fs_axis_ticks, length=2, pad=1,
                    labelbottom=(row == nrows - 1),
                    labelleft=True,
                )
            if row == 0:
                ax.set_title("Observed Reference", fontsize=fs_col_title, fontweight="bold", pad=6)
            season_str = seasonal_label(init_month, display_lead(lead))
            badge_text = f"L{display_lead(lead)}: {season_str}"
            at = AnchoredText(
                badge_text, loc=badge_loc,
                prop=dict(size=fs_badge, weight="bold", family="sans-serif"),
                frameon=True, pad=badge_pad, borderpad=badge_borderpad,
            )
            at.patch.set(
                facecolor=badge_facecolor,
                edgecolor=badge_edgecolor,
                linewidth=badge_linewidth,
                boxstyle=badge_boxstyle,
            )
            ax.add_artist(at)

        for system_index, system in enumerate(plot_systems):
            column = column_offset + 1 + system_index
            for row, lead in enumerate(variable_leads):
                ax = fig.add_subplot(grid[row, column], projection=projection)
                axes[(init_month, system, lead)] = ax
                subset = metrics_ds.sel(
                    variable=variable, system=system, init_month=init_month, L=lead
                )
                if subset.model_correlation.isnull().all():
                    if HAVE_CARTOPY:
                        ax.set_global()
                        ax.coastlines(linewidth=coastline_width, color=coastline_color)
                    ax.text(
                        0.5, 0.5, "Unavailable", transform=ax.transAxes,
                        ha="center", va="center", color="0.45", fontsize=fs_unavailable,
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                else:
                    drawn = draw_map(
                        ax, subset.model_correlation, pvalue=subset.model_pvalue,
                        correlation_limits=correlation_limits,
                        correlation_interval=correlation_interval,
                        correlation_cutoff=correlation_cutoff,
                        cmap_name=cmap_name,
                        show_significant=show_significant,
                        alpha_sig=alpha_sig,
                    )
                    image = drawn if image is None else image
                if HAVE_CARTOPY:
                    ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
                    ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
                    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False))
                    ax.yaxis.set_major_formatter(LatitudeFormatter())
                    ax.tick_params(
                        labelsize=fs_axis_ticks, length=2, pad=1,
                        labelbottom=(row == nrows - 1),
                        labelleft=False,
                    )
                if row == 0:
                    disp_name = mov_telecon.E3SM_CASES.get(system, {}).get("display_name", system)
                    ax.set_title(disp_name, fontsize=fs_col_title, fontweight="bold", pad=6)

    for month_index, init_month in enumerate(plot_months):
        left_ax = axes[(init_month, "Reference", variable_leads[0])]
        right_ax = axes[(init_month, plot_systems[-1], variable_leads[0])]
        left_pos = left_ax.get_position()
        right_pos = right_ax.get_position()
        center_x = (left_pos.x0 + right_pos.x1) / 2
        month_name = initialization_label(init_month)
        fig.text(
            center_x, group_header_y,
            f"{month_name.upper()} INITIALIZATION",
            ha="center", va="center",
            fontsize=fs_group_header, fontweight="bold",
            color="0.15",
        )
        fig.add_artist(plt.Line2D(
            [left_pos.x0, right_pos.x1], [group_line_y, group_line_y],
            transform=fig.transFigure,
            color=group_line_color, linewidth=group_line_width,
        ))

    if image is None:
        plt.close(fig)
        print(f"Skipped {variable}: no image drawn")
        return

    significance_note = f"stippled where p ≤ {alpha_sig:.2f}" if show_significant else ""
    detrend_note = "linear detrend" if config["analysis"]["detrend"] else "no detrend"
    notes = ", ".join(filter(None, [detrend_note, significance_note]))
    title_suffix = f"\n({notes})" if notes else ""
    fig.suptitle(
        f"{index_display}–{variable} Teleconnection Correlation Patterns{title_suffix}",
        y=suptitle_y, fontsize=fs_suptitle, fontweight="bold",
    )

    colorbar_ax = fig.add_axes(colorbar_rect)
    colorbar = fig.colorbar(
        image, cax=colorbar_ax, orientation="horizontal",
        ticks=colorbar_ticks,
    )
    colorbar.set_label(f"Teleconnection Correlation $r$ ({index_display} vs. {variable})", fontsize=fs_cbar_label, fontweight="bold")
    colorbar.ax.tick_params(labelsize=fs_cbar_ticks, length=3)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=figure_dpi, bbox_inches="tight")
    plt.close(fig)


def plot_fidelity_summary(
    metrics_ds: xr.Dataset,
    config: Mapping[str, Any],
    mode: str,
    variable: str,
    out_file: Path,
) -> None:
    """Shared figure (workflows/diagnostics/telecon_summary_figure.py), as in 3b/4c/5b."""
    from workflows.diagnostics import telecon_summary_figure as telecon_figures

    systems = [
        system for system in config["selection"]["systems"]
        if system in mov_telecon.E3SM_CASES and system in set(metrics_ds.system.values.astype(str))
    ]
    init_months = [
        int(month) for month in config["selection"]["init_months"]
        if int(month) in set(map(int, metrics_ds.init_month.values))
    ]
    fig = telecon_figures.plot_fidelity_summary(
        metrics_ds,
        variable=variable,
        index_display=mode.replace("Nino", "Niño"),
        systems=systems,
        display_names={system: mov_telecon.E3SM_CASES[system]["display_name"] for system in systems},
        init_months=init_months,
        initialization_years=tuple(config["inputs"]["initialization_years"]),
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=config["figures"].get("dpi", 300), bbox_inches="tight")
    plt.close(fig)


def plot_taylor_diagram(
    metrics_ds: xr.Dataset,
    config: Mapping[str, Any],
    mode: str,
    variable: str,
    out_file: Path,
) -> None:
    """Shared figure (workflows/diagnostics/telecon_summary_figure.py), as in 3b/4c/5b."""
    from workflows.diagnostics import telecon_summary_figure as telecon_figures

    systems = [
        system for system in config["selection"]["systems"]
        if system in mov_telecon.E3SM_CASES and system in set(metrics_ds.system.values.astype(str))
    ]
    init_months = [
        int(month) for month in config["selection"]["init_months"]
        if int(month) in set(map(int, metrics_ds.init_month.values))
    ]
    fig = telecon_figures.plot_taylor_diagram(
        metrics_ds,
        variable=variable,
        index_display=mode.replace("Nino", "Niño"),
        systems=systems,
        display_names={system: mov_telecon.E3SM_CASES[system]["display_name"] for system in systems},
        init_months=init_months,
        initialization_years=tuple(config["inputs"]["initialization_years"]),
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=config["figures"].get("dpi", 300), bbox_inches="tight")
    plt.close(fig)


def _pair_config(mode: str, var: str, args: argparse.Namespace) -> dict[str, Any]:
    """Teleconnection configuration for one (mode, variable) pair."""
    return {
        "paths": {
            "diag_root": str(args.diag_root),
            "output_dir": str(args.output_dir),
            "figure_dir": str(args.figure_dir),
        },
        "inputs": {
            "mode": "auto",
            "initialization_years": (1980, int(args.year_end)),
            "year_end": args.year_end,
            "raw_model_root": str(env_paths.raw_model_root()),
            "observation_root": str(env_paths.obs_root()),
            "ensemble_member_count": 10,
            "monthly_nlead": 24,
            "workers": args.workers,
        },
        "selection": {
            "upstream_mode": mode,
            "downstream_variable": var,
            "systems": args.selected_systems,
            "init_months": [5, 11],
            "leads": "all",
            "year_end": args.year_end,
            "verification_years": (1981, int(args.year_end)),
            "climatology_years": (1981, 2010),
        },
        "regrid": {
            "target_dlat": 5.0,
            "target_dlon": 5.0,
            "method": "conservative",
            "periodic": True,
        },
        "analysis": {
            "detrend": True,
            "alpha": 0.10,
            "minimum_years": 20,
            "latitude_bounds": (-80.0, 80.0),
            "area_weighted": True,
            "sign_agreement_threshold": 0.0,
        },
        "cache": {
            "mode": "rebuild" if args.force else "auto",
            "allow_ambiguous_matches": True,
        },
        "figures": {
            "map_leads": None,
            "dpi": 300,
            "cmap": "blue2red_acc",
            "correlation_limits": (-1.0, 1.0),
            "correlation_interval": 0.1,
            "correlation_cutoff": 0.5,
            "colorbar_ticks": (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9),
            "show_significant_only": True,
        },
    }


def _pair_results_current(mode: str, var: str, args: argparse.Namespace) -> bool:
    """True when every system's saved result for the pair matches the current settings."""
    if args.force:
        return False
    config = _pair_config(mode, var, args)
    try:
        inventory = mov_telecon.build_mov_teleconnection_inventory(config)
    except Exception as exc:  # noqa: BLE001 - an unreadable inventory means rerun
        print(f"[{mode} - {var}] Could not check saved results: {exc}")
        return False
    if (inventory["status"] == "missing").any():
        return False
    return not mov_telecon.stale_mov_teleconnection_systems(config, inventory)


def process_pair(mode: str, var: str, args: argparse.Namespace) -> bool:
    figure_dir = Path(args.figure_dir)

    fig1 = figure_dir / f"teleconnection_{mode}_{var}_correlation_reference_comparison.png"
    fig2 = figure_dir / f"teleconnection_{mode}_{var}_summary.png"
    fig3 = figure_dir / f"teleconnection_{mode}_{var}_taylor_diagram.png"

    print(f"\n{'='*70}\nProcessing [{mode} - {var}] (fig1: {fig1.exists()}, fig2: {fig2.exists()}, fig3: {fig3.exists()})\n{'='*70}")
    t0 = time.time()

    config = _pair_config(mode, var, args)

    try:
        # Step 1: load each system's saved result when its fingerprint matches,
        # otherwise compute it; figures are redrawn whenever a result changed.
        inventory = mov_telecon.ensure_upstream_products(config)
        metrics_ds, out_path, status = mov_telecon.ensure_mov_teleconnection_dataset(config, inventory=inventory)
        print(f"Dataset ready ({status}): {out_path}")
        redraw = args.force or status != "loaded"

        # Step 2: Render missing figures
        if not fig1.exists() or redraw:
            print(f"Rendering Figure 1 (Correlation Reference Comparison)...")
            t_fig = time.time()
            plot_correlation_maps(metrics_ds, config, mode, var, fig1)
            print(f"Figure 1 saved ({time.time() - t_fig:.1f}s): {fig1}")
        else:
            print(f"Figure 1 already exists: {fig1}")

        if not fig2.exists() or redraw:
            print(f"Rendering Figure 2 (Fidelity Summary)...")
            t_fig = time.time()
            plot_fidelity_summary(metrics_ds, config, mode, var, fig2)
            print(f"Figure 2 saved ({time.time() - t_fig:.1f}s): {fig2}")
        else:
            print(f"Figure 2 already exists: {fig2}")

        if not fig3.exists() or redraw:
            print(f"Rendering Figure 3 (Taylor Diagram Synthesis)...")
            t_fig = time.time()
            plot_taylor_diagram(metrics_ds, config, mode, var, fig3)
            print(f"Figure 3 saved ({time.time() - t_fig:.1f}s): {fig3}")
        else:
            print(f"Figure 3 already exists: {fig3}")

        metrics_ds.close()
        del metrics_ds
        plt.close("all")
        gc.collect()

        print(f"Completed [{mode} - {var}] in {time.time() - t0:.1f}s")
        return True

    except Exception as e:
        print(f"ERROR processing [{mode} - {var}]: {e}")
        import traceback
        traceback.print_exc()
        plt.close("all")
        gc.collect()
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch MOV teleconnections")
    parser.add_argument("--modes", nargs="+", default=ALL_MODES, help="Modes of variability")
    parser.add_argument("--variables", nargs="+", default=ALL_VARIABLES, help="Downstream variables")
    parser.add_argument(
        "--systems",
        "--system",
        dest="systems",
        nargs="+",
        default=["E3SM-FOSIRL", "E3SM-Reanalysis", "E3SM-4DEnVarOcn"],
        help="Systems/experiments to process (e.g. BruteForce, 4DEnVarOcn, JRA55_FOSIRL, Reanalysis)",
    )
    parser.add_argument("--diag-root", default=DEFAULT_DIAG_ROOT, help="Diagnostic root directory")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="NetCDF output directory")
    parser.add_argument("--figure-dir", default=DEFAULT_FIGURE_DIR, help="Figure output directory")
    parser.add_argument("--year-end", type=int, default=2011, help="Verification end year")
    parser.add_argument("--workers", type=int, default=4, help="Worker count")
    parser.add_argument("--force", action="store_true", help="Force recomputation of existing files")
    args = parser.parse_args()

    system_alias_map = {
        "4DEnVarOcn": "E3SM-4DEnVarOcn",
        "E3SM-4DEnVarOcn": "E3SM-4DEnVarOcn",
        "JRA55_FOSIRL": "E3SM-FOSIRL",
        "FOSIRL": "E3SM-FOSIRL",
        "E3SM-FOSIRL": "E3SM-FOSIRL",
        "Reanalysis": "E3SM-Reanalysis",
        "BruteForce": "E3SM-Reanalysis",
        "E3SM-BruteForce": "E3SM-Reanalysis",
    }
    args.selected_systems = [system_alias_map.get(s, s) for s in args.systems]

    # If output_dir was left as default and a single experiment was requested, route to that experiment's dir
    if args.output_dir == DEFAULT_OUTPUT_DIR and len(args.selected_systems) == 1:
        single_sys = args.selected_systems[0]
        sys_dir_map = {
            "E3SM-4DEnVarOcn": "4DEnVarOcn",
            "E3SM-FOSIRL": "JRA55_FOSIRL",
            "E3SM-Reanalysis": "Reanalysis",
            "E3SM-BruteForce": "Reanalysis",
            "BruteForce": "Reanalysis",
        }
        exp_name = sys_dir_map.get(single_sys, single_sys)
        args.output_dir = str(Path(args.diag_root) / exp_name / "leadtime_telec")

    # Create directories if they do not exist
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.figure_dir).mkdir(parents=True, exist_ok=True)

    pairs = [(m, v) for m in args.modes for v in args.variables]
    total_pairs = len(pairs)
    print(f"Starting batch MOV teleconnections run at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Total pairs to evaluate: {total_pairs}")
    print(f"Modes ({len(args.modes)}): {args.modes}")
    print(f"Variables ({len(args.variables)}): {args.variables}")
    print(f"NetCDF Dir: {args.output_dir}")
    print(f"Figure Dir: {args.figure_dir}")
    print("-" * 70)

    start_time = time.time()
    success_count = 0
    fail_count = 0
    skipped_count = 0

    for idx, (mode, var) in enumerate(pairs, start=1):
        fig1 = Path(args.figure_dir) / f"teleconnection_{mode}_{var}_correlation_reference_comparison.png"
        fig2 = Path(args.figure_dir) / f"teleconnection_{mode}_{var}_summary.png"
        fig3 = Path(args.figure_dir) / f"teleconnection_{mode}_{var}_taylor_diagram.png"
        
        is_done = (
            fig1.exists() and fig2.exists() and fig3.exists()
            and _pair_results_current(mode, var, args)
        )
        if is_done:
            skipped_count += 1
            print(f"[{idx}/{total_pairs}] Mode: {mode:<4} Var: {var:<7} -> ALREADY COMPLETED (Skipping)")
            continue

        print(f"\n[{idx}/{total_pairs}] Mode: {mode:<4} Var: {var:<7} -> PROCESSING")
        ok = process_pair(mode, var, args)
        if ok:
            success_count += 1
        else:
            fail_count += 1

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"Batch execution finished at {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Total: {total_pairs}, Skipped (pre-existing): {skipped_count}, Newly completed: {success_count}, Failed: {fail_count}")
    print(f"Total time elapsed: {elapsed / 60:.1f} minutes")
    print("=" * 70)


if __name__ == "__main__":
    main()

