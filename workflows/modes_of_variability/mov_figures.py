"""Figure code for the modes-of-variability notebooks (4a).

Moved out of the notebook so the atmospheric and ocean-mode notebooks can
share it. Each function takes ``ctx``, a mapping of the notebook's settings and
loaded data (names as in the notebook), draws and saves its figures, and returns
what later functions need (merge it into ``ctx``).
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from esp_lab.utils import mov_utils as mov

try:
    from IPython.display import display
except ImportError:  # outside IPython: print tables
    display = print

CONTEXT_NAMES = ('ALBERS_PROJECTION_BY_MODE', 'FIGURE_OUTDIR', 'FIGURE_SETUP', 'analysis_methods', 'climy0', 'climy1', 'eof_bootstrap_confidence', 'eof_reference_year0', 'eof_reference_year1', 'field_units', 'figure_dpi', 'fontz', 'hindcast_init_year0', 'hindcast_init_year1', 'init_months', 'model_datasets', 'model_display_names', 'model_index', 'model_index_files', 'model_product_tags', 'model_time', 'models', 'modes_variability_root', 'mov_teleconnections', 'obs_dataset', 'obs_index', 'obs_index_file', 'reference_product', 'selected_mode', 'significance_level', 'skill', 'source_field', 'suptitle_fontsize', 'table_outdir', 'write_summary_tables')


def plot_pc_time_series(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Projected-EOF PC time series figure (year 1 and 2, four seasons).

    Code moved unchanged from notebook 4a; ``ctx`` holds the notebook settings
    and data it reads (FIGURE_OUTDIR, FIGURE_SETUP, analysis_methods, climy0, climy1, eof_reference_year0, eof_reference_year1, figure_dpi, hindcast_init_year0, hindcast_init_year1, init_months, model_display_names, model_index, model_time, models, obs_index, reference_product, selected_mode, skill).
    """
    FIGURE_OUTDIR = ctx['FIGURE_OUTDIR']
    FIGURE_SETUP = ctx['FIGURE_SETUP']
    analysis_methods = ctx['analysis_methods']
    climy0 = ctx['climy0']
    climy1 = ctx['climy1']
    eof_reference_year0 = ctx['eof_reference_year0']
    eof_reference_year1 = ctx['eof_reference_year1']
    figure_dpi = ctx['figure_dpi']
    hindcast_init_year0 = ctx['hindcast_init_year0']
    hindcast_init_year1 = ctx['hindcast_init_year1']
    init_months = ctx['init_months']
    model_display_names = ctx['model_display_names']
    model_index = ctx['model_index']
    model_time = ctx['model_time']
    models = ctx['models']
    obs_index = ctx['obs_index']
    reference_product = ctx['reference_product']
    selected_mode = ctx['selected_mode']
    skill = ctx['skill']

    import matplotlib.lines as mlines
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker

    # -----------------------------
    # Plot projected EOF PC time series
    # -----------------------------
    def _time_part_values(time_da, part, drop_missing=False):
        values = np.asarray(time_da.values).ravel()
        out = []

        for t in values:
            value = np.nan
            try:
                if t is not None:
                    if hasattr(t, part):
                        value = getattr(t, part)
                    else:
                        ts = pd.Timestamp(t)
                        if not pd.isna(ts):
                            value = getattr(ts, part)
            except (TypeError, ValueError, OverflowError):
                value = np.nan

            out.append(value)

        arr = np.asarray(out, dtype=float)
        if drop_missing:
            arr = arr[np.isfinite(arr)]
        return arr


    def _year_values(time_da):
        return _time_part_values(time_da, "year")


    def _month_values(time_da):
        return _time_part_values(time_da, "month")


    def _member_dim(data_array):
        for candidate in ("M", "member", "ensemble"):
            if candidate in data_array.dims:
                return candidate
        return None


    def _obs_pc_for_target_month(obs_da, target_month):
        if "time" not in obs_da.dims:
            raise ValueError("Observed PC series must include a time dimension.")

        month_values = _month_values(obs_da["time"])
        valid = np.isfinite(month_values)
        valid[valid] = month_values[valid].astype(int) == int(target_month)
        obs_series = obs_da.isel(time=valid)
        obs_years = _year_values(obs_series["time"])
        obs_valid_years = np.isfinite(obs_years)
        obs_series = obs_series.isel(time=obs_valid_years)
        obs_years = obs_years[obs_valid_years].astype(int)
        return obs_series.assign_coords(time=("time", obs_years))


    def _model_pc_series(model, init_month, lead, target_month):
        """Target years, ensemble mean and ±1 std of one model's PC at one lead."""
        data = model_index[model][pc_method][init_month].sel(L=lead)
        valid_time = model_time[model][init_month].sel(L=lead)
        years = _year_values(valid_time)
        valid = np.isfinite(years)
        data = data.isel(Y=valid)
        months = _month_values(valid_time.isel(Y=valid))
        months = months[np.isfinite(months)]
        if months.size and not np.all(months.astype(int) == int(target_month)):
            raise ValueError(
                f"Expected target month {target_month} for {model} init={init_month}, "
                f"L={lead}; found months {np.unique(months.astype(int))}"
            )
        member_dim = _member_dim(data)
        mean = data.mean(member_dim) if member_dim else data
        spread = data.std(member_dim) if member_dim else xr.zeros_like(data)
        return years[valid], np.asarray(mean.values, dtype=float), np.asarray(spread.values, dtype=float)


    def _metric_badge(ax, metrics):
        """Compact two-column ACC / nRMSE badge, as in the ELI and Niño3.4 time series."""
        def item(name, acc, nrmse, color):
            return HPacker(children=[
                TextArea(f"{name} ", textprops={"color": color, "fontweight": "bold", "fontsize": pc_annotation_fontz}),
                TextArea(f"ACC={acc:.2f}, nRMSE={nrmse:.2f}", textprops={"color": "black", "fontsize": pc_annotation_fontz}),
            ], align="baseline", pad=0, sep=1)
        columns = [VPacker(children=[item(*entry) for entry in metrics[start::2]], align="left", pad=0, sep=2)
                   for start in (0, 1) if metrics[start::2]]
        badge = AnchoredOffsetbox(
            loc=pc_settings["annotation_loc"], child=HPacker(children=columns, align="top", pad=0, sep=10),
            pad=0.3, frameon=True, bbox_to_anchor=pc_settings["annotation_bbox"],
            bbox_transform=ax.transAxes, borderpad=0.0,
        )
        badge.patch.set_boxstyle("round,pad=0.3")
        badge.patch.set(**pc_settings["annotation_box"])
        badge.set_zorder(7)
        ax.add_artist(badge)


    # Same layout as the DJF ELI / Niño3.4 time series (5a, 3a): observations in
    # dark grey, model ensemble means with ±1 std shading, metric badge in each panel.
    pc_method = "eof"
    pc_settings = FIGURE_SETUP["pc_time_series"]
    pc_styles = pc_settings["model_styles"]
    pc_fontz = pc_settings["font_size"]
    pc_title_fontz = pc_fontz * pc_settings["title_font_scale"]
    pc_tick_fontz = pc_fontz * pc_settings["tick_font_scale"]
    pc_legend_fontz = pc_fontz * pc_settings["legend_font_scale"]
    pc_annotation_fontz = pc_fontz * pc_settings["annotation_font_scale"]
    pc_line_width = pc_settings["line_width"]
    pc_target_season_labels = pc_settings["target_season_labels"]

    pc_startmonths_plot = [
        month for month in init_months
        if any(pc_method in model_index.get(model, {}) and month in model_index[model][pc_method]
               for model in models)
    ]
    if not pc_startmonths_plot:
        raise ValueError("No requested initialization months are available for PC plotting.")

    pc_target_year_min = min(
        int(ds.target_year_start.min())
        for model in models for method in analysis_methods for ds in skill[model][method].values()
    )
    pc_target_year_max = max(
        int(ds.target_year_end.max())
        for model in models for method in analysis_methods for ds in skill[model][method].values()
    )
    pc_major_years = np.arange(
        int(np.ceil(pc_target_year_min / pc_settings["major_year_step"]) * pc_settings["major_year_step"]),
        pc_target_year_max + pc_settings["major_year_step"], pc_settings["major_year_step"],
    )
    pc_minor_years = np.arange(
        int(np.floor(pc_target_year_min / pc_settings["minor_year_step"]) * pc_settings["minor_year_step"]),
        pc_target_year_max + 1, pc_settings["minor_year_step"],
    )
    pc_ylim = pc_settings["plot_ylim"]
    pc_minor_yticks = np.arange(np.ceil(pc_ylim[0]), pc_ylim[1] + 1e-9, pc_settings["minor_yticks_step"])

    # Select the 8 cases consistent with EOF patterns:
    pattern_years = FIGURE_SETUP["eof_patterns"].get("pattern_years", (1, 2))
    pattern_seasons = FIGURE_SETUP["eof_patterns"].get("pattern_seasons", ("DJF", "MAM", "JJA", "SON"))
    preferred_init_by_season = FIGURE_SETUP["eof_patterns"].get("preferred_init_by_season", {
        "DJF": 11,
        "MAM": 11,
        "JJA": 5,
        "SON": 5,
    })

    # Let's gather all available (init_month, lead, target_year, target_season, target_month)
    available_cases = []
    for init_month in pc_startmonths_plot:
        ref_model = None
        for m in models:
            if m in model_index and pc_method in model_index[m] and init_month in model_index[m][pc_method]:
                ref_model = m
                break
        if ref_model is None:
            continue
    
        ref_ds = model_index[ref_model][pc_method][init_month]
        for lead_val in ref_ds.L.values:
            lead = int(lead_val)
            display_lead = lead - 2
        
            target_month = int(model_time[ref_model][init_month].sel(L=lead).dt.month.values[0])
            target_season = pc_target_season_labels.get(target_month, f"month {target_month:02d}")
            target_year = mov.target_year_from_display_lead(display_lead)
        
            available_cases.append({
                "init_month": init_month,
                "lead": lead,
                "display_lead": display_lead,
                "target_year": target_year,
                "target_month": target_month,
                "target_season": target_season,
            })

    # 4 rows and 2 columns: column is year, row is season
    pc_cases = []
    for target_season in pattern_seasons:
        for target_year in pattern_years:
            candidates = [
                c for c in available_cases
                if c["target_year"] == target_year and c["target_season"] == target_season
            ]
            if not candidates:
                continue
            preferred_init = preferred_init_by_season.get(target_season)
            candidates = sorted(
                candidates,
                key=lambda c: (
                    c["init_month"] != preferred_init,
                    c["display_lead"],
                    c["init_month"],
                )
            )
            pc_cases.append(candidates[0])

    if not pc_cases:
        raise ValueError("No PC time series cases were selected.")

    pc_ncol = 2
    pc_nrow = max(1, int(np.ceil(len(pc_cases) / pc_ncol)))
    pc_fig_height = pc_nrow * pc_settings["row_height"] + pc_settings["top_inches"] + pc_settings["legend_inches"]
    fig, pc_axes = plt.subplots(pc_nrow, pc_ncol, figsize=(pc_settings["fig_width"], pc_fig_height), squeeze=False)
    for ax in pc_axes.ravel()[len(pc_cases):]:
        ax.set_visible(False)

    for idx, case in enumerate(pc_cases):
        row, col = divmod(idx, pc_ncol)
        ax = pc_axes[row, col]
        init_month, lead, target_month = case["init_month"], case["lead"], case["target_month"]

        obs_pc = _obs_pc_for_target_month(obs_index[pc_method], target_month)
        ax.plot(obs_pc.time, obs_pc, color=pc_settings["obs_color"], marker=pc_settings["obs_marker"],
                markersize=pc_settings["obs_marker_size"], linewidth=pc_line_width * 0.8,
                label=reference_product, zorder=5)

        metrics = []
        for model in models:
            if (pc_method not in model_index.get(model, {})
                    or init_month not in model_index[model][pc_method]
                    or lead not in model_index[model][pc_method][init_month].L.values):
                continue
            style = pc_styles.get(model, {"label": model_display_names.get(model, model),
                                          "short_name": model, "color": "tab:gray", "linestyle": "-"})
            years, mean, spread = _model_pc_series(model, init_month, lead, target_month)
            ax.plot(years, mean, color=style["color"], linewidth=pc_line_width,
                    linestyle=style["linestyle"], label=style["label"], zorder=4)
            ax.fill_between(years, mean - spread, mean + spread, color=style["color"],
                            alpha=pc_settings["spread_alpha"], linewidth=0)
            if lead in skill[model][pc_method][init_month].L.values:
                score = skill[model][pc_method][init_month].sel(L=lead)
                metrics.append((style["short_name"], float(score.corr), float(score.rmse), style["color"]))
        if metrics:
            _metric_badge(ax, metrics)

        init_label = pc_settings["init_labels"].get(init_month, f"{init_month:02d}")
        ax.set_title(
            f"({chr(ord('a') + idx)}) {init_label} init \u2192 {case['target_season']}, "
            f"year {case['target_year']} ({case['display_lead']}-mon lead)",
            loc="left", fontsize=pc_title_fontz,
        )
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.set_xlim(pc_target_year_min - 1, pc_target_year_max + 1)
        ax.set_xticks(pc_major_years)
        ax.set_xticks(pc_minor_years, minor=True)
        ax.set_ylim(pc_ylim)
        ax.set_yticks(pc_settings["major_yticks"])
        ax.set_yticks(pc_minor_yticks, minor=True)
        ax.tick_params(axis="both", labelsize=pc_tick_fontz)
        ax.grid(True, which="major")
        ax.grid(True, which="minor", alpha=pc_settings["minor_grid_alpha"])
        if col == 0:
            ax.set_ylabel(pc_settings["ylabel"], fontsize=pc_tick_fontz)
        if row == pc_nrow - 1:
            ax.set_xlabel(pc_settings["xlabel"], fontsize=pc_tick_fontz)

    # One framed legend row below the panels: observations, CESM-SMYLE, then E3SM.
    legend_entries = {}
    for ax in pc_axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend_entries.setdefault(label, handle)
    legend_order = [reference_product] + [
        pc_styles[model]["label"] for model in ("SMYLE", *models) if model in pc_styles
    ]
    labels = list(dict.fromkeys(label for label in legend_order if label in legend_entries))
    fig.legend(
        [legend_entries[label] for label in labels], labels, loc="lower center", ncol=len(labels),
        bbox_to_anchor=(0.5, 0.15 / pc_fig_height), frameon=True, fontsize=pc_legend_fontz,
        facecolor=pc_settings["legend_facecolor"], edgecolor=pc_settings["legend_edgecolor"],
        framealpha=pc_settings["legend_framealpha"],
    )
    fig.suptitle(f"{selected_mode} Projected EOF PC Time Series", fontsize=pc_fontz * 1.15,
                 fontweight="bold", y=1.0 - 0.15 / pc_fig_height)
    fig.tight_layout(rect=[0.01, pc_settings["legend_inches"] / pc_fig_height, 0.99,
                           1.0 - pc_settings["top_inches"] / pc_fig_height])
    figpath = FIGURE_OUTDIR / mov.figure_filename("mov", selected_mode, "pc_time_series")
    mov.save_figure(
        fig,
        figpath,
        mode=selected_mode,
        metric="pc_time_series",
        title=f"{selected_mode} Projected EOF PC Time Series",
        caption=(
            f"Observed PC and hindcast ensemble-mean PCs (shading: \u00b11 ensemble standard deviation) "
            f"for hindcasts initialized {hindcast_init_year0}-{hindcast_init_year1}; EOF reference "
            f"{eof_reference_year0}-{eof_reference_year1}; "
            f"{climy0}-{climy1} anomaly baseline, {reference_product} reference"
        ),
        dpi=figure_dpi,
        reference=reference_product,
    )
    print(figpath)
    plt.show()

    return {}


def write_skill_summary(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Compact numeric backup of lead-dependent skill (CSV).

    Code moved unchanged from notebook 4a; ``ctx`` holds the notebook settings
    and data it reads (analysis_methods, climy0, climy1, eof_reference_year0, eof_reference_year1, hindcast_init_year0, hindcast_init_year1, init_months, model_time, models, obs_dataset, selected_mode, significance_level, skill, table_outdir, write_summary_tables).
    """
    analysis_methods = ctx['analysis_methods']
    climy0 = ctx['climy0']
    climy1 = ctx['climy1']
    eof_reference_year0 = ctx['eof_reference_year0']
    eof_reference_year1 = ctx['eof_reference_year1']
    hindcast_init_year0 = ctx['hindcast_init_year0']
    hindcast_init_year1 = ctx['hindcast_init_year1']
    init_months = ctx['init_months']
    model_time = ctx['model_time']
    models = ctx['models']
    obs_dataset = ctx['obs_dataset']
    selected_mode = ctx['selected_mode']
    significance_level = ctx['significance_level']
    skill = ctx['skill']
    table_outdir = ctx['table_outdir']
    write_summary_tables = ctx['write_summary_tables']

    summary_rows = []
    for model in models:
        for method in analysis_methods:
            for init_month in init_months:
                dataset = skill[model][method][init_month]
                for lead in dataset.L.values:
                    target_month_value = int(
                        model_time[model][init_month].sel(L=lead).dt.month.values[0]
                    )
                    north_separated = (
                        bool(obs_dataset["mode_north_separated_from_next"].sel(
                            target_month=target_month_value
                        ))
                        if "mode_north_separated_from_next" in obs_dataset
                        else np.nan
                    )
                    summary_rows.append(
                        {
                            "mode": selected_mode,
                            "model": model,
                            "method": method,
                            "init_month": init_month,
                            "lead": int(lead),
                            "target_month": target_month_value,
                            "hindcast_initialization_start_year": hindcast_init_year0,
                            "hindcast_initialization_end_year": hindcast_init_year1,
                            "target_year_start": int(dataset["target_year_start"].sel(L=lead)),
                            "target_year_end": int(dataset["target_year_end"].sel(L=lead)),
                            "sample_count": int(dataset["sample_count"].sel(L=lead)),
                            "reference_north_separated_from_next": north_separated,
                            "potentially_mode_mixed": bool(not north_separated) if pd.notna(north_separated) else np.nan,
                            "anomaly_climatology_start_year": climy0,
                            "anomaly_climatology_end_year": climy1,
                            "eof_reference_start_year": eof_reference_year0,
                            "eof_reference_end_year": eof_reference_year1,
                            "acc": float(dataset["corr"].sel(L=lead)),
                            "pval": float(dataset["pval"].sel(L=lead)),
                            "nrmse": float(dataset["rmse"].sel(L=lead)),
                        }
                    )

    summary_df = pd.DataFrame(summary_rows)
    summary_df[f"significant_p_lt_{significance_level:g}"] = (
        summary_df["pval"] < significance_level
    )

    if write_summary_tables:
        table_outdir.mkdir(parents=True, exist_ok=True)
        stem = (
            f"{selected_mode.lower()}_multimodel_skill_eofref{eof_reference_year0}_{eof_reference_year1}_"
            f"init{hindcast_init_year0}_{hindcast_init_year1}_common_by_lead_clim{climy0}_{climy1}"
        )
        csv_path = table_outdir / f"{stem}.csv"
        txt_path = table_outdir / f"{stem}.txt"
        summary_df.to_csv(csv_path, index=False, float_format="%.4f")
        txt_path.write_text(
            summary_df.to_string(
                index=False, float_format=lambda value: f"{value:.4f}"
            )
        )
        print(csv_path)
        print(txt_path)

    summary_df.head(12)

    return {}


def plot_eof_patterns(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """PCMDI EOF pattern figure: reference and model patterns by season.

    Code moved unchanged from notebook 4a; ``ctx`` holds the notebook settings
    and data it reads (ALBERS_PROJECTION_BY_MODE, FIGURE_OUTDIR, FIGURE_SETUP, eof_bootstrap_confidence, field_units, figure_dpi, fontz, init_months, model_datasets, model_display_names, models, obs_dataset, reference_product, selected_mode, source_field, suptitle_fontsize).
    """
    ALBERS_PROJECTION_BY_MODE = ctx['ALBERS_PROJECTION_BY_MODE']
    FIGURE_OUTDIR = ctx['FIGURE_OUTDIR']
    FIGURE_SETUP = ctx['FIGURE_SETUP']
    eof_bootstrap_confidence = ctx['eof_bootstrap_confidence']
    field_units = ctx['field_units']
    figure_dpi = ctx['figure_dpi']
    fontz = ctx['fontz']
    init_months = ctx['init_months']
    model_datasets = ctx['model_datasets']
    model_display_names = ctx['model_display_names']
    models = ctx['models']
    obs_dataset = ctx['obs_dataset']
    reference_product = ctx['reference_product']
    selected_mode = ctx['selected_mode']
    source_field = ctx['source_field']
    suptitle_fontsize = ctx['suptitle_fontsize']

    def model_pattern_variable(dataset):
        return "mode_pattern"


    def pattern_significance_for_plot(dataset, selector, *, is_reference=False):
        return mov.pattern_significance(
            dataset,
            selector,
            allow_regression=not is_reference,
            eof_bootstrap_confidence=eof_bootstrap_confidence,
        )


    def build_pattern_cases(*, include_all_initializations=False):
        available = []

        for init_month in init_months:
            reference_dataset = model_datasets[pattern_model_order[0]][init_month]

            for lead_value in reference_dataset["mode_pattern"].L.values:
                lead = int(lead_value)
                display_lead = lead - 2

                target_months = {
                    model: int(
                        model_datasets[model][init_month]["target_month"].sel(L=lead)
                    )
                    for model in pattern_model_order
                    if lead in set(map(
                        int, model_datasets[model][init_month]["mode_pattern"].L.values
                    ))
                }

                if len(set(target_months.values())) != 1:
                    raise ValueError(
                        f"Target-month mismatch for init {init_month:02d}, "
                        f"lead {lead}: {target_months}"
                    )

                target_month = next(iter(target_months.values()))
                target_season = target_seasons.get(target_month, month_names[target_month])

                available.append(
                    {
                        "init_month": init_month,
                        "lead": lead,
                        "display_lead": display_lead,
                        "target_year": mov.target_year_from_display_lead(display_lead),
                        "target_month": target_month,
                        "target_season": target_season,
                    }
                )

        selected = []

        for target_year in eof_plot["pattern_years"]:
            for target_season in eof_plot["pattern_seasons"]:
                candidates = [
                    case
                    for case in available
                    if case["target_year"] == target_year
                    and case["target_season"] == target_season
                ]

                if not candidates:
                    print(f"No pattern panel available for year {target_year} {target_season}.")
                    continue

                if include_all_initializations:
                    for init_month in init_months:
                        init_candidates = [
                            case for case in candidates
                            if case["init_month"] == init_month
                        ]
                        if not init_candidates:
                            print(
                                f"No pattern panel available for year {target_year} "
                                f"{target_season}, {month_names[init_month]} init."
                            )
                            continue
                        selected.append(
                            min(init_candidates, key=lambda case: case["display_lead"])
                        )
                    continue

                preferred_init = eof_plot["preferred_init_by_season"].get(target_season)

                candidates = sorted(
                    candidates,
                    key=lambda case: (
                        case["init_month"] != preferred_init,
                        case["display_lead"],
                        case["init_month"],
                    ),
                )

                selected.append(candidates[0])

        return selected

    eof_plot = FIGURE_SETUP["eof_patterns"]

    # ---------------------------------------------------------------------
    # Derived font sizes for EOF-pattern figure
    # ---------------------------------------------------------------------
    year_section_title_fontsize = fontz * eof_plot.get("year_section_title_scale", 0.90)
    column_header_fontsize = fontz * eof_plot.get("column_header_scale", 0.85)
    panel_title_fontsize = fontz * eof_plot.get("panel_title_scale", 0.60)
    metric_box_fontsize = fontz * eof_plot.get("metric_box_font_scale", 0.62)
    map_label_fontsize = fontz * eof_plot.get("map_label_scale", 0.45)
    axis_label_fontsize = fontz * eof_plot.get("axis_label_scale", 0.90)
    tick_label_fontsize = fontz * eof_plot.get("tick_label_scale", 0.58)
    colorbar_label_fontsize = fontz * eof_plot.get("colorbar_label_scale", 0.78)
    colorbar_tick_fontsize = fontz * eof_plot.get("colorbar_tick_scale", 0.66)

    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    target_seasons = {1: "DJF", 4: "MAM", 7: "JJA", 10: "SON"}
    pattern_model_order = tuple(
        model
        for model in ("SMYLE", "E3SM-FOSIRL", "E3SM-Reanalysis", "E3SM-4DEnVarOcn", "NMME")
        if model in models
    ) or tuple(models)
    column_titles = [f"{reference_product} reference"] + [
        model_display_names[model] for model in pattern_model_order
    ]

    reference_pattern_variable = "mode_pattern"
    reference_mask_variable = "mode_ocean_mask"
    print("EOF map pattern variable:", reference_pattern_variable, "(regional EOF-domain maps)")

    pattern_rows = []
    missing_significance_panels = []
    significance_sources = set()

    pattern_cases = build_pattern_cases()
    if not pattern_cases:
        raise ValueError("No pattern panels were selected.")

    for case in pattern_cases:
        init_month = case["init_month"]
        lead = case["lead"]
        display_lead = case["display_lead"]
        target_month = case["target_month"]
        target_season = case["target_season"]
        target_year = case["target_year"]

        reference_pattern = obs_dataset[reference_pattern_variable].sel(
            target_month=target_month
        )
        plot_ocean_mask = None
        if reference_mask_variable in obs_dataset:
            plot_ocean_mask = (
                obs_dataset[reference_mask_variable]
                .sel(target_month=target_month)
                .astype(bool)
            )
            reference_pattern = mov.mask_pattern_for_plot(
                reference_pattern, plot_ocean_mask
            )

        reference_significant, significance_label = pattern_significance_for_plot(
            obs_dataset,
            {"target_month": target_month},
            is_reference=True,
        )

        if significance_label:
            significance_sources.add(significance_label)

        if reference_significant is None:
            missing_significance_panels.append(f"{reference_product} {target_season}")
        elif plot_ocean_mask is not None:
            reference_significant = (
                reference_significant.astype(bool) & plot_ocean_mask
            ).astype(bool)

        panels = [
            (
                reference_pattern,
                f"Y{target_year} {target_season} reference",
                None,
                reference_significant,
            )
        ]

        for model in pattern_model_order:
            dataset = model_datasets[model][init_month]
            model_leads = set(map(int, dataset[model_pattern_variable(dataset)].L.values))
            if lead not in model_leads:
                panels.append((None, f"{model} lead not available", None, None))
                continue
            model_pattern = dataset[model_pattern_variable(dataset)].sel(L=lead)
            model_pattern = mov.mask_pattern_for_plot(model_pattern, plot_ocean_mask)

            model_significant, significance_label = pattern_significance_for_plot(
                dataset,
                {"L": lead},
                is_reference=False,
            )

            if significance_label:
                significance_sources.add(significance_label)

            if model_significant is None:
                missing_significance_panels.append(
                    f"{model} init {init_month:02d} lead {display_lead}"
                )
            elif plot_ocean_mask is not None:
                model_significant = (
                    model_significant.astype(bool) & plot_ocean_mask
                ).astype(bool)

            rmse, pcc = mov.spatial_pattern_metrics(model_pattern, reference_pattern)

            if {
                "mode_pattern_rmse_reference",
                "mode_pattern_pcc_reference",
            } <= set(dataset.data_vars):
                stored_rmse = float(dataset["mode_pattern_rmse_reference"].sel(L=lead))
                stored_pcc = float(dataset["mode_pattern_pcc_reference"].sel(L=lead))

                if not np.isclose(rmse, stored_rmse, rtol=1e-3, atol=1e-3):
                    warnings.warn(
                        f"Computed pattern RMSE ({rmse:.4f}) diverges from stored value ({stored_rmse:.4f}) for {model} init={init_month:02d} L={lead}"
                    )
                if not np.isclose(pcc, stored_pcc, rtol=1e-3, atol=1e-3):
                    warnings.warn(
                        f"Computed pattern PCC ({pcc:.4f}) diverges from stored value ({stored_pcc:.4f}) for {model} init={init_month:02d} L={lead}"
                    )

            panels.append(
                (
                    model_pattern,
                    (
                        f"Y{target_year} Lead-{display_lead} {target_season} "
                        f"({month_names[init_month]} init)"
                    ),
                    (
                        f"RMSE = {rmse:.{eof_plot['rmse_decimals']}f}; "
                        f"PCC = {pcc:.{eof_plot['pcc_decimals']}f}"
                    ),
                    model_significant,
                )
            )

        pattern_rows.append(panels)


    levels = np.asarray(eof_plot["levels"], dtype=float)
    if levels.ndim != 1 or levels.size < 2 or not np.all(np.diff(levels) > 0):
        raise ValueError(
            "FIGURE_SETUP['eof_patterns']['levels'] must be a strictly "
            "increasing 1D sequence."
        )

    reference_pattern = pattern_rows[0][0][0]
    map_projection, map_projection_name = mov.make_projection(
        selected_mode,
        albers_projection_by_mode=ALBERS_PROJECTION_BY_MODE,
        use_cartopy=eof_plot.get("use_cartopy", True),
    )
    data_crs = mov.data_crs() if map_projection is not None else None
    map_extent = mov.mode_extent(selected_mode, reference_pattern)

    lon_limits = (
        float(reference_pattern.lon.min()),
        float(reference_pattern.lon.max()),
    )
    lon_ticks = np.linspace(lon_limits[0], lon_limits[1], 5)

    subplot_kw = {"projection": map_projection} if map_projection is not None else {}

    if map_projection is None and mov.CARTOPY_IMPORT_ERROR is not None:
        print(
            "Cartopy unavailable; using plain latitude-longitude axes:",
            mov.CARTOPY_IMPORT_ERROR,
        )
    elif map_projection_name is not None:
        print(f"Using {map_projection_name} map projection for {selected_mode} panels.")

    ncols = len(column_titles)
    if map_projection_name in {"north_polar", "south_polar"}:
        polar_column_width = eof_plot.get("polar_column_width", 4.45)
        polar_colorbar_width = eof_plot.get("polar_colorbar_width", 1.45)
        eof_plot["figsize_width"] = max(
            eof_plot.get("figsize_width", 0),
            polar_column_width * ncols + polar_colorbar_width,
        )

    fig_width = eof_plot["figsize_width"]

    if missing_significance_panels:
        print("Missing significance diagnostics:", missing_significance_panels)

    season_label = "/".join(eof_plot["pattern_seasons"])

    for target_year in eof_plot["pattern_years"]:
        year_case_indices = [
            i for i, c in enumerate(pattern_cases)
            if c["target_year"] == target_year
        ]
        if not year_case_indices:
            continue

        nrows = len(year_case_indices)
        fig_height = max(
            eof_plot.get("figsize_min_height", 4.0),
            nrows * eof_plot.get("figsize_row_height", 3.8),
        )

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(fig_width, fig_height),
            subplot_kw=subplot_kw,
        )
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = np.expand_dims(axes, axis=0)
        elif ncols == 1:
            axes = np.expand_dims(axes, axis=1)

        fig.subplots_adjust(
            left=eof_plot.get("subplot_left", 0.06),
            right=eof_plot.get("subplot_right", 0.86),
            bottom=eof_plot.get("subplot_bottom", 0.06),
            top=eof_plot.get("subplot_top", 0.88),
            wspace=eof_plot.get("subplot_wspace", 0.70),
            hspace=eof_plot.get("subplot_hspace", 0.22),
        )

        fig.suptitle(
            f"Year {target_year}: {selected_mode} {source_field} EOF Patterns",
            fontsize=suptitle_fontsize,
            fontweight="bold",
            y=eof_plot.get("suptitle_y", 0.98),
        )

        # Column titles above top row
        for col, title in enumerate(column_titles):
            col_x_shift = eof_plot.get("column_header_shift_by_col", {}).get(col, 0.0)
            col_y_shift = eof_plot.get("column_header_y_shift", 0.16)
            axes[0, col].text(
                0.5 + col_x_shift,
                1.0 + col_y_shift,
                title,
                transform=axes[0, col].transAxes,
                ha="center",
                va="bottom",
                fontsize=column_header_fontsize,
                fontweight="bold",
            )

        last_image = None
        section_last_rows = {nrows - 1}

        for row, case_idx in enumerate(year_case_indices):
            panels = pattern_rows[case_idx]
            for col, (pattern, title, metrics_text, significant) in enumerate(panels):
                ax = axes[row, col]
                panel_label = chr(ord("a") + row * ncols + col)

                if pattern is None:
                    ax.set_axis_off()
                    ax.set_title(
                        f"({panel_label}) {title}",
                        loc=eof_plot.get("panel_title_loc", "left"),
                        fontsize=panel_title_fontsize,
                        pad=eof_plot.get("panel_title_pad", 3),
                    )
                    continue

                plot_pattern = mov.add_cyclic_longitude_for_plot(pattern)

                if map_projection is not None:
                    mov.apply_polar_circular_boundary(
                        ax,
                        map_projection_name,
                        enabled=eof_plot.get("polar_circular_boundary", True),
                    )

                # Project the regular regional grid before contour construction.
                # Besides being faster, this avoids Cartopy/Shapely failures when
                # an Albers contour crossing the map boundary becomes a
                # GeometryCollection during figure rendering.
                transform_first = eof_plot.get(
                    "transform_first", map_projection_name == "north_pacific"
                )
                if transform_first:
                    contour_lon, contour_lat = np.meshgrid(plot_pattern.lon, plot_pattern.lat)
                    contour_data = plot_pattern.values
                else:
                    contour_lon, contour_lat = plot_pattern.lon, plot_pattern.lat
                    contour_data = plot_pattern
                contour_transform_kwargs = {"transform": data_crs}
                if transform_first:
                    contour_transform_kwargs["transform_first"] = True

                image = ax.contourf(
                    contour_lon,
                    contour_lat,
                    contour_data,
                    levels=levels,
                    cmap="RdBu_r",
                    extend="both",
                    **contour_transform_kwargs,
                )
                last_image = image

                if eof_plot["draw_contour_lines"]:
                    ax.contour(
                        contour_lon,
                        contour_lat,
                        contour_data,
                        levels=eof_plot["contour_line_levels"],
                        colors=eof_plot["contour_line_color"],
                        linewidths=eof_plot["contour_linewidth"],
                        alpha=eof_plot["contour_line_alpha"],
                        **contour_transform_kwargs,
                    )

                if significant is not None:
                    plot_significant = mov.add_cyclic_longitude_for_plot(significant)
                    stipple = plot_significant.isel(
                        lat=slice(None, None, eof_plot["stipple_stride"]),
                        lon=slice(None, None, eof_plot["stipple_stride"]),
                    )
                    stipple_lon, stipple_lat = np.meshgrid(stipple.lon, stipple.lat)

                    ax.scatter(
                        stipple_lon[stipple.values],
                        stipple_lat[stipple.values],
                        s=eof_plot["stipple_size"],
                        color=eof_plot["stipple_color"],
                        alpha=eof_plot["stipple_alpha"],
                        marker=".",
                        linewidths=0,
                        zorder=eof_plot["stipple_zorder"],
                        transform=data_crs,
                    )

                if map_projection is not None:
                    mov.set_extent(
                        ax,
                        map_projection_name,
                        map_extent,
                        data_crs,
                    )
                    mov.add_map_features(
                        ax,
                        map_projection_name,
                        eof_plot,
                    )

                    if map_projection_name in {"north_pacific", "atlantic"}:
                        ax.set_frame_on(True)
                        for spine in ax.spines.values():
                            spine.set_visible(True)
                            spine.set_linewidth(0.5)

                    mov.configure_gridlines(
                        ax,
                        mode=selected_mode,
                        projection_name=map_projection_name,
                        row=row,
                        col=col,
                        section_last_rows=section_last_rows,
                        extent=map_extent,
                        data_projection=data_crs,
                        settings=eof_plot,
                        fontsize=map_label_fontsize,
                    )
                else:
                    ax.set_xlim(*lon_limits)
                    ax.set_xticks(lon_ticks)

                panel_title_display = title
                if eof_plot.get("panel_title_two_lines", False) and " (" in title:
                    panel_title_display = title.replace(" (", "\n(", 1)
                panel_title_x_by_col = eof_plot.get("panel_title_x_by_col", {})
                ax.set_title(
                    f"({panel_label}) {panel_title_display}",
                    loc="center",
                    x=panel_title_x_by_col.get(col, eof_plot.get("panel_title_x", 0.5)),
                    y=eof_plot.get("panel_title_y", 1.0),
                    ha="center",
                    fontsize=panel_title_fontsize,
                    pad=eof_plot.get("panel_title_pad", 3),
                    linespacing=eof_plot.get("panel_title_linespacing", 1.0),
                )

                if metrics_text is not None:
                    is_polar_panel = map_projection_name in {"north_polar", "south_polar"}
                    metric_x = eof_plot.get("polar_metric_box_x", 0.5) if is_polar_panel else eof_plot["metric_box_x"]
                    metric_y = eof_plot.get("polar_metric_box_y", -0.135) if is_polar_panel else eof_plot["metric_box_y"]
                    metric_ha = eof_plot.get("polar_metric_box_ha", "center") if is_polar_panel else "left"
                    metric_va = eof_plot.get("polar_metric_box_va", "top") if is_polar_panel else "bottom"
                    metric_display = metrics_text
                    if (
                        eof_plot.get("metric_box_two_lines", False)
                        or (
                            is_polar_panel
                            and eof_plot.get("polar_metric_two_lines", False)
                        )
                    ):
                        metric_display = metrics_text.replace("; ", "\n")
                    ax.text(
                        metric_x,
                        metric_y,
                        metric_display,
                        transform=ax.transAxes,
                        ha=metric_ha,
                        va=metric_va,
                        fontsize=metric_box_fontsize,
                        zorder=eof_plot["metric_box_zorder"],
                        clip_on=False,
                        bbox={
                            "boxstyle": f"round,pad={eof_plot['metric_box_pad']}",
                            "facecolor": "white",
                            "edgecolor": "0.35",
                            "linewidth": eof_plot["metric_box_linewidth"],
                            "alpha": eof_plot["metric_box_alpha"],
                        },
                    )

                if row == nrows - 1:
                    ax.set_xlabel(
                        "Longitude",
                        fontsize=axis_label_fontsize,
                    )

                ax.tick_params(labelsize=tick_label_fontsize)

                if map_projection is None:
                    ax.grid(alpha=eof_plot["grid_alpha"])

                if col == 0 and map_projection is None:
                    ax.set_ylabel(
                        "Latitude",
                        fontsize=axis_label_fontsize,
                    )

        if last_image is not None:
            colorbar = fig.colorbar(
                last_image,
                ax=axes.ravel().tolist(),
                ticks=levels[::2],
                shrink=eof_plot.get("colorbar_shrink", 0.85),
                pad=eof_plot.get("colorbar_pad", 0.06),
                fraction=eof_plot.get("colorbar_fraction", 0.024),
            )
            colorbar.set_label(
                f"Year {target_year} {source_field} pattern amplitude ({field_units})",
                fontsize=colorbar_label_fontsize,
            )
            colorbar.ax.tick_params(labelsize=colorbar_tick_fontsize)
            colorbar.ax.set_yticklabels([f"{level:g}" for level in levels[::2]])

        figpath = FIGURE_OUTDIR / mov.figure_filename("mov", selected_mode, "eof_patterns", f"year{target_year}")

        mov.save_figure(
            fig, figpath,
            mode=selected_mode,
            metric=f"eof_patterns_year{target_year}",
            title=f"{selected_mode} EOF Patterns (Year {target_year})",
            caption=(
                f"Year {target_year} seasons: {season_label}, {reference_product} reference"
            ),
            dpi=figure_dpi,
            reference=reference_product,
        )
        print(figpath)
        plt.show()
        plt.close(fig)

    return {'build_pattern_cases': build_pattern_cases, 'colorbar_label_fontsize': colorbar_label_fontsize, 'colorbar_tick_fontsize': colorbar_tick_fontsize, 'levels': levels, 'month_names': month_names, 'pattern_cases': pattern_cases, 'pattern_model_order': pattern_model_order}


def plot_global_teleconnections(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Global teleconnection maps and their summary metrics.

    Code moved unchanged from notebook 4a; ``ctx`` holds the notebook settings
    and data it reads (FIGURE_OUTDIR, FIGURE_SETUP, eof_reference_year0, eof_reference_year1, field_units, figure_dpi, fontz, hindcast_init_year0, hindcast_init_year1, init_months, model_display_names, model_index_files, model_product_tags, modes_variability_root, mov_teleconnections, obs_index_file, reference_product, selected_mode, source_field, table_outdir, write_summary_tables).
    """
    FIGURE_OUTDIR = ctx['FIGURE_OUTDIR']
    FIGURE_SETUP = ctx['FIGURE_SETUP']
    eof_reference_year0 = ctx['eof_reference_year0']
    eof_reference_year1 = ctx['eof_reference_year1']
    field_units = ctx['field_units']
    figure_dpi = ctx['figure_dpi']
    fontz = ctx['fontz']
    hindcast_init_year0 = ctx['hindcast_init_year0']
    hindcast_init_year1 = ctx['hindcast_init_year1']
    init_months = ctx['init_months']
    model_display_names = ctx['model_display_names']
    model_index_files = ctx['model_index_files']
    model_product_tags = ctx['model_product_tags']
    modes_variability_root = ctx['modes_variability_root']
    mov_teleconnections = ctx['mov_teleconnections']
    obs_index_file = ctx['obs_index_file']
    reference_product = ctx['reference_product']
    selected_mode = ctx['selected_mode']
    source_field = ctx['source_field']
    table_outdir = ctx['table_outdir']
    write_summary_tables = ctx['write_summary_tables']
    build_pattern_cases = ctx['build_pattern_cases']
    colorbar_label_fontsize = ctx['colorbar_label_fontsize']
    colorbar_tick_fontsize = ctx['colorbar_tick_fontsize']
    levels = ctx['levels']
    month_names = ctx['month_names']
    pattern_cases = ctx['pattern_cases']
    pattern_model_order = ctx['pattern_model_order']

    def global_teleconnection_path(product, index_path):
        modes_root = modes_variability_root(index_path)
        return (
            modes_root / "regression_patterns"
            / mov_teleconnections.output_filename(product)
        )


    def global_teleconnection_file_is_valid(path):
        if not path.exists():
            return False
        try:
            with xr.open_dataset(path) as cached:
                if teleconnection_variable not in cached:
                    return False
                return bool(cached[teleconnection_variable].notnull().any().compute().item())
        except Exception:
            return False

    def normalize_global_longitude(data_array):
        """Return global lon coordinates on a sorted -180..180 grid without duplicate boundaries."""
        lon_values = np.asarray(data_array.lon.values, dtype=float)
        if lon_values.size < 2:
            return data_array
        normalized_lon = ((lon_values + 180) % 360) - 180
        order = np.argsort(normalized_lon)
        sorted_lon = normalized_lon[order]
        unique_lon, unique_order_indices = np.unique(
            sorted_lon, return_index=True
        )
        keep = order[unique_order_indices]
        return (
            data_array.isel(lon=keep)
            .assign_coords(lon=unique_lon)
            .sortby("lon")
        )

    # -----------------------------
    # Plot global teleconnection regression patterns
    # -----------------------------
    teleconnection_variable = "mode_global_regression_pattern"
    teleconnection_significance_variable = "mode_global_regression_significant"

    reference_teleconnection_path = global_teleconnection_path(
        f"{selected_mode}:reference", obs_index_file
    )
    all_model_teleconnection_paths = {
        model: {
            init_month: global_teleconnection_path(
                f"{selected_mode}:{model_product_tags[model]}_init{init_month:02d}",
                model_index_files[model][init_month],
            )
            for init_month in init_months
        }
        for model in pattern_model_order
    }
    teleconnection_model_order = tuple(
        model
        for model in pattern_model_order
        if all(global_teleconnection_file_is_valid(path) for path in all_model_teleconnection_paths[model].values())
    )
    skipped_teleconnection_models = [
        model for model in pattern_model_order if model not in teleconnection_model_order
    ]
    for model in skipped_teleconnection_models:
        print(f"Skipping {model} global teleconnections; products are missing or invalid:")
        for path in all_model_teleconnection_paths[model].values():
            if not global_teleconnection_file_is_valid(path):
                print(" ", path)

    model_teleconnection_paths = {
        model: all_model_teleconnection_paths[model]
        for model in teleconnection_model_order
    }
    teleconnection_column_titles = [f"{reference_product} reference"] + [
        model_display_names[model] for model in teleconnection_model_order
    ]

    if not global_teleconnection_file_is_valid(reference_teleconnection_path):
        print("Global reference teleconnection file is missing or invalid:", reference_teleconnection_path)
    elif not teleconnection_model_order:
        print("No valid model teleconnection products are available. Rerun the input ensure cell with ensure_global_teleconnections=True.")
    else:
        reference_teleconnection_ds = xr.open_dataset(reference_teleconnection_path).load()
        model_teleconnection_datasets = {
            model: {
                init_month: xr.open_dataset(path).load()
                for init_month, path in by_init.items()
            }
            for model, by_init in model_teleconnection_paths.items()
        }

        teleconnection_units = str(
            reference_teleconnection_ds[teleconnection_variable].attrs.get(
                "units", field_units
            )
        ).strip() or field_units
        lat_min = float(reference_teleconnection_ds.lat.min())
        lat_max = float(reference_teleconnection_ds.lat.max())
        if lat_min > -80 or lat_max < 80:
            raise ValueError(
                f"{reference_teleconnection_path.name} is not global: latitude "
                f"coverage is {lat_min:g} to {lat_max:g}."
            )

        teleconnection_plot = FIGURE_SETUP["teleconnections"]

        pacific_modes = {"PDO", "NPO", "NPGO", "PNA", "PSA1", "PSA2"}
        global_projection_name = (
            "pacific_global" if selected_mode in pacific_modes else "atlantic_global"
        )
        map_projection, map_projection_name = mov.make_projection(
            selected_mode,
            projection_by_mode={selected_mode: global_projection_name},
            use_cartopy=teleconnection_plot.get("use_cartopy", True),
        )
        data_crs = mov.data_crs() if map_projection is not None else None
        map_extent = [-180, 180, -90, 90]
        subplot_kw = {"projection": map_projection} if map_projection is not None else {}

        teleconnection_year_title_fontsize = (
            0.90 * fontz * teleconnection_plot.get("year_section_title_scale", 0.90)
        )
        teleconnection_column_header_fontsize = (
            0.88 * fontz * teleconnection_plot.get("column_header_scale", 0.85)
        )
        teleconnection_panel_title_fontsize = (
            0.90 * fontz * teleconnection_plot.get("panel_title_scale", 0.60)
        )
        teleconnection_map_label_fontsize = (
            0.82 * fontz * teleconnection_plot.get("map_label_scale", 0.55)
        )
        teleconnection_metric_box_fontsize = (
            0.88 * fontz * teleconnection_plot.get("metric_box_font_scale", 0.62)
        )

        pattern_cases_global = build_pattern_cases(include_all_initializations=True)
        cases_by_initialization = {
            init_month: [
                case for case in pattern_cases_global
                if case["init_month"] == init_month
            ]
            for init_month in init_months
        }
        cases_by_initialization = {
            init_month: cases for init_month, cases in cases_by_initialization.items()
            if cases
        }

        if not cases_by_initialization:
            raise ValueError("No global teleconnection pattern panels were selected.")

        def format_panel_label(idx):
            if idx < 26:
                return chr(ord("a") + idx)
            first = chr(ord("a") + (idx // 26) - 1)
            second = chr(ord("a") + (idx % 26))
            return f"{first}{second}"

        ncols = len(teleconnection_column_titles)
        fig_width = max(
            teleconnection_plot["figsize_width"],
            teleconnection_plot.get("figsize_column_width", 3.25) * ncols
            + teleconnection_plot.get("figsize_colorbar_width", 1.6),
        )

        for init_month, section_cases in cases_by_initialization.items():
            nrows = len(section_cases)
            fig_height = max(
                12.0,
                teleconnection_plot["figsize_row_height"] * nrows + 1.2
            )

            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=(fig_width, fig_height),
                subplot_kw=subplot_kw,
            )
            if nrows == 1 and ncols == 1:
                axes = np.array([[axes]])
            elif nrows == 1:
                axes = np.expand_dims(axes, axis=0)
            elif ncols == 1:
                axes = np.expand_dims(axes, axis=1)

            fig.subplots_adjust(
                left=teleconnection_plot.get("subplot_left", 0.045),
                right=teleconnection_plot.get("subplot_right", 0.925),
                bottom=teleconnection_plot.get("subplot_bottom", 0.035),
                top=teleconnection_plot.get("subplot_top", 0.92),
                wspace=teleconnection_plot.get("subplot_wspace", 0.10),
                hspace=teleconnection_plot.get("subplot_hspace", 0.22),
            )

            fig.suptitle(
                f"{month_names[init_month]} initialization: Global {selected_mode} "
                f"{source_field} teleconnection patterns",
                fontsize=teleconnection_year_title_fontsize,
                fontweight="bold",
                y=teleconnection_plot.get("year_title_y", 0.965),
                linespacing=teleconnection_plot.get("year_title_linespacing", 1.05),
            )

            for col, title in enumerate(teleconnection_column_titles):
                axes[0, col].text(
                    0.5,
                    1.0 + teleconnection_plot.get("column_header_y_shift", 0.14),
                    title,
                    transform=axes[0, col].transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=teleconnection_column_header_fontsize,
                    fontweight="bold",
                )

            section_last_rows = {nrows - 1}
            images = []

            for row, case in enumerate(section_cases):
                lead = case["lead"]
                display_lead = case["display_lead"]
                target_month = case["target_month"]
                target_season = case["target_season"]
                target_year = case["target_year"]

                reference_pattern = normalize_global_longitude(
                    reference_teleconnection_ds[teleconnection_variable].sel(
                        target_month=target_month
                    )
                )
                reference_significant = None
                if teleconnection_significance_variable in reference_teleconnection_ds:
                    reference_significant = normalize_global_longitude(
                        reference_teleconnection_ds[
                            teleconnection_significance_variable
                        ]
                        .sel(target_month=target_month)
                        .astype(bool)
                    )

                panels = [
                    (
                        reference_pattern,
                        (
                            f"Y{target_year} {target_season} reference"
                        ),
                        None,
                        reference_significant,
                    )
                ]

                for model in teleconnection_model_order:
                    dataset = model_teleconnection_datasets[model][init_month]
                    model_leads = set(
                        map(int, dataset[teleconnection_variable].L.values)
                    )
                    if lead not in model_leads:
                        panels.append((None, f"{model} lead not available", None, None))
                        continue

                    model_pattern = normalize_global_longitude(
                        dataset[teleconnection_variable].sel(L=lead)
                    )
                    model_significant = None
                    if teleconnection_significance_variable in dataset:
                        model_significant = normalize_global_longitude(
                            dataset[teleconnection_significance_variable]
                            .sel(L=lead)
                            .astype(bool)
                        )

                    rmse, pcc = mov.spatial_pattern_metrics(
                        model_pattern, reference_pattern
                    )
                    panels.append(
                        (
                            model_pattern,
                            (
                                f"Y{target_year} {target_season}, L{display_lead} "
                                f"({month_names[init_month]} init)"
                            ),
                            (
                                f"RMSE = {rmse:.{teleconnection_plot['rmse_decimals']}f}\n"
                                f"PCC = {pcc:.{teleconnection_plot['pcc_decimals']}f}"
                            ),
                            model_significant,
                        )
                    )

                for col, (pattern, title, metrics_text, significant) in enumerate(panels):
                    ax = axes[row, col]
                    panel_label = format_panel_label(row * ncols + col)

                    panel_title_x_by_col = teleconnection_plot.get("panel_title_x_by_col", {})
                    title_kwargs = {
                        "loc": teleconnection_plot.get("panel_title_loc", "left"),
                        "fontsize": teleconnection_panel_title_fontsize,
                    }
                    if "panel_title_x" in teleconnection_plot or col in panel_title_x_by_col:
                        title_kwargs["x"] = panel_title_x_by_col.get(col, teleconnection_plot.get("panel_title_x"))
                    if "panel_title_y" in teleconnection_plot:
                        title_kwargs["y"] = teleconnection_plot["panel_title_y"]
                    if "panel_title_ha" in teleconnection_plot:
                        title_kwargs["ha"] = teleconnection_plot["panel_title_ha"]
                    if "panel_title_pad" in teleconnection_plot:
                        title_kwargs["pad"] = teleconnection_plot["panel_title_pad"]
                    if "panel_title_linespacing" in teleconnection_plot:
                        title_kwargs["linespacing"] = teleconnection_plot["panel_title_linespacing"]

                    if pattern is None:
                        ax.set_axis_off()
                        ax.set_title(
                            f"({panel_label}) {title}",
                            **title_kwargs
                        )
                        continue

                    plot_pattern = mov.add_cyclic_longitude_for_plot(pattern)
                    transform_first = teleconnection_plot.get("transform_first", False)
                    if transform_first:
                        contour_lon, contour_lat = np.meshgrid(
                            plot_pattern.lon, plot_pattern.lat
                        )
                        contour_data = plot_pattern.values
                    else:
                        contour_lon, contour_lat = plot_pattern.lon, plot_pattern.lat
                        contour_data = plot_pattern
                    contour_transform_kwargs = {"transform": data_crs}
                    if transform_first:
                        contour_transform_kwargs["transform_first"] = True

                    image = ax.contourf(
                        contour_lon,
                        contour_lat,
                        contour_data,
                        levels=levels,
                        cmap="RdBu_r",
                        extend="both",
                        **contour_transform_kwargs,
                    )
                    images.append(image)

                    if teleconnection_plot["draw_contour_lines"]:
                        ax.contour(
                            contour_lon,
                            contour_lat,
                            contour_data,
                            levels=teleconnection_plot["contour_line_levels"],
                            colors=teleconnection_plot["contour_line_color"],
                            linewidths=teleconnection_plot["contour_linewidth"],
                            alpha=teleconnection_plot["contour_line_alpha"],
                            **contour_transform_kwargs,
                        )

                    if significant is not None:
                        plot_significant = mov.add_cyclic_longitude_for_plot(significant)
                        stipple = plot_significant.isel(
                            lat=slice(None, None, teleconnection_plot["stipple_stride"]),
                            lon=slice(None, None, teleconnection_plot["stipple_stride"]),
                        )
                        stipple_lon, stipple_lat = np.meshgrid(stipple.lon, stipple.lat)
                        ax.scatter(
                            stipple_lon[stipple.values],
                            stipple_lat[stipple.values],
                            s=teleconnection_plot["stipple_size"],
                            color=teleconnection_plot["stipple_color"],
                            alpha=teleconnection_plot["stipple_alpha"],
                            marker=".",
                            linewidths=0,
                            zorder=teleconnection_plot["stipple_zorder"],
                            transform=data_crs,
                        )

                    if map_projection is not None:
                        mov.set_extent(ax, map_projection_name, map_extent, data_crs)
                        mov.add_map_features(ax, map_projection_name, teleconnection_plot)
                        mov.configure_gridlines(
                            ax,
                            mode=selected_mode,
                            projection_name=map_projection_name,
                            row=row,
                            col=col,
                            section_last_rows=section_last_rows,
                            extent=map_extent,
                            data_projection=data_crs,
                            settings=teleconnection_plot,
                            fontsize=teleconnection_map_label_fontsize,
                        )
                    else:
                        ax.set_xlim(float(plot_pattern.lon.min()), float(plot_pattern.lon.max()))
                        ax.set_ylim(float(plot_pattern.lat.min()), float(plot_pattern.lat.max()))
                        ax.grid(True, alpha=teleconnection_plot["grid_alpha"])

                    ax.set_title(
                        f"({panel_label}) {title}",
                        **title_kwargs
                    )
                    if metrics_text:
                        metric_display = metrics_text
                        if teleconnection_plot.get("metric_box_two_lines", True):
                            metric_display = metric_display.replace(", ", "\n").replace("; ", "\n")
                        ax.text(
                            teleconnection_plot.get("metric_box_x", 0.03),
                            teleconnection_plot.get("metric_box_y", 0.05),
                            metric_display,
                            transform=ax.transAxes,
                            fontsize=teleconnection_metric_box_fontsize,
                            ha=teleconnection_plot.get("metric_box_ha", "left"),
                            va=teleconnection_plot.get("metric_box_va", "bottom"),
                            bbox=dict(
                                facecolor="white",
                                alpha=teleconnection_plot.get("metric_box_alpha", 0.85),
                                edgecolor="0.6",
                                linewidth=teleconnection_plot.get("metric_box_linewidth", 0.5),
                                boxstyle=f"round,pad={teleconnection_plot.get('metric_box_pad', 0.18)}",
                            ),
                            clip_on=False,
                            zorder=teleconnection_plot.get("metric_box_zorder", 4),
                        )

            if images:
                colorbar = fig.colorbar(
                    images[-1],
                    ax=axes.ravel().tolist(),
                    orientation="vertical",
                    shrink=teleconnection_plot.get("colorbar_shrink", 0.78),
                    pad=teleconnection_plot.get("colorbar_pad", 0.02),
                    fraction=teleconnection_plot.get("colorbar_fraction", 0.022),
                )
                colorbar.set_label(teleconnection_units, fontsize=colorbar_label_fontsize)
                colorbar.ax.tick_params(labelsize=colorbar_tick_fontsize)

            figpath = FIGURE_OUTDIR / mov.figure_filename(
                "mov", selected_mode, "global_teleconnection_patterns", f"init{init_month:02d}"
            )
            mov.save_figure(
                fig,
                figpath,
                mode=selected_mode,
                metric=f"global_teleconnection_patterns_init{init_month:02d}",
                title=f"Global {selected_mode} {source_field} Teleconnection Patterns ({month_names[init_month]} Init)",
                caption=(
                    f"Full-map {source_field} regression patterns onto {selected_mode} PCs, "
                    f"{month_names[init_month]} init, "
                    f"hindcast initializations {hindcast_init_year0}-{hindcast_init_year1}, "
                    f"EOF reference {eof_reference_year0}-{eof_reference_year1}, "
                    f"{reference_product} reference"
                ),
                dpi=figure_dpi,
                reference=reference_product,
            )
            print(figpath)
            plt.show()
            plt.close(fig)

    # -----------------------------
    # Summarize global teleconnection pattern metrics
    # -----------------------------
    teleconnection_summary_rows = []

    if "reference_teleconnection_ds" not in globals() or "model_teleconnection_datasets" not in globals():
        print("Global teleconnection datasets are not loaded; run the global teleconnection diagnostics cell first.")
    elif "pattern_cases" not in globals() or not pattern_cases:
        print("No pattern cases are available for teleconnection summary metrics.")
    else:
        def teleconnection_spatial_std_ratio(model_pattern, reference_pattern):
            model_pattern, reference_pattern = xr.align(
                model_pattern, reference_pattern, join="inner"
            )
            common_dims = [
                dim for dim in model_pattern.dims
                if dim in reference_pattern.dims and dim in {"lat", "latitude", "lon", "longitude"}
            ]
            if not common_dims:
                return np.nan
            valid = np.isfinite(model_pattern) & np.isfinite(reference_pattern)
            model_valid = model_pattern.where(valid)
            reference_valid = reference_pattern.where(valid)
            reference_std = float(reference_valid.std(dim=common_dims, skipna=True))
            if not np.isfinite(reference_std) or reference_std == 0:
                return np.nan
            return float(model_valid.std(dim=common_dims, skipna=True) / reference_std)

        for case in globals().get("pattern_cases_global", pattern_cases):
            init_month = case["init_month"]
            lead = case["lead"]
            target_month = case["target_month"]
            target_year = case["target_year"]
            target_season = case["target_season"]
            display_lead = case["display_lead"]

            reference_pattern = normalize_global_longitude(
                reference_teleconnection_ds[teleconnection_variable].sel(
                    target_month=target_month
                )
            )

            for model in teleconnection_model_order:
                dataset = model_teleconnection_datasets.get(model, {}).get(init_month)
                available_leads = (
                    set(map(int, dataset[teleconnection_variable].L.values))
                    if dataset is not None and teleconnection_variable in dataset
                    else set()
                )
                if lead not in available_leads:
                    teleconnection_summary_rows.append(
                        {
                            "mode": selected_mode,
                            "model": model,
                            "init_month": init_month,
                            "lead": lead,
                            "display_lead": display_lead,
                            "target_year": target_year,
                            "target_month": target_month,
                            "target_season": target_season,
                            "status": "missing global teleconnection pattern",
                        }
                    )
                    continue

                model_pattern = normalize_global_longitude(
                    dataset[teleconnection_variable].sel(L=lead)
                )
                rmse, pcc = mov.spatial_pattern_metrics(model_pattern, reference_pattern)
                amplitude_ratio = teleconnection_spatial_std_ratio(
                    model_pattern, reference_pattern
                )

                significant_fraction = np.nan
                if teleconnection_significance_variable in dataset:
                    significant_fraction = float(
                        dataset[teleconnection_significance_variable]
                        .sel(L=lead)
                        .astype(bool)
                        .mean(skipna=True)
                    )

                teleconnection_summary_rows.append(
                    {
                        "mode": selected_mode,
                        "model": model,
                        "model_label": model_display_names.get(model, model),
                        "init_month": init_month,
                        "lead": lead,
                        "display_lead": display_lead,
                        "target_year": target_year,
                        "target_month": target_month,
                        "target_season": target_season,
                        "rmse": rmse,
                        "pattern_correlation": pcc,
                        "amplitude_ratio": amplitude_ratio,
                        "significant_area_fraction": significant_fraction,
                        "reference_file": str(reference_teleconnection_path),
                        "model_file": str(model_teleconnection_paths[model][init_month]),
                        "status": "ok",
                    }
                )

    teleconnection_summary_df = pd.DataFrame(teleconnection_summary_rows)

    if teleconnection_summary_df.empty:
        display(teleconnection_summary_df)
    else:
        metric_columns = [
            "mode", "model", "init_month", "display_lead", "target_year",
            "target_season", "rmse", "pattern_correlation", "amplitude_ratio",
            "significant_area_fraction", "status",
        ]
        display(
            teleconnection_summary_df[metric_columns]
            .sort_values(["target_year", "target_season", "model", "init_month"])
            .reset_index(drop=True)
        )

        if write_summary_tables:
            table_outdir.mkdir(parents=True, exist_ok=True)
            metrics_stem = f"{selected_mode.lower()}_global_teleconnection_summary_metrics"
            metrics_csv = table_outdir / f"{metrics_stem}.csv"
            metrics_txt = table_outdir / f"{metrics_stem}.txt"
            teleconnection_summary_df.to_csv(metrics_csv, index=False, float_format="%.4f")
            metrics_txt.write_text(
                teleconnection_summary_df.to_string(
                    index=False, float_format=lambda value: f"{value:.4f}"
                )
            )
            print(metrics_csv)
            print(metrics_txt)

    return {}


__all__ = ["CONTEXT_NAMES", 'plot_pc_time_series', 'write_skill_summary', 'plot_eof_patterns', 'plot_global_teleconnections']


def figure_context(namespace: Mapping[str, Any]) -> dict[str, Any]:
    """The notebook names the figure functions read (missing ones raise)."""
    missing = [name for name in CONTEXT_NAMES if name not in namespace]
    if missing:
        raise KeyError(f"Notebook state lacks {missing} needed by the figure functions")
    return {name: namespace[name] for name in CONTEXT_NAMES}
