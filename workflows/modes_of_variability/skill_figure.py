"""Lead-season skill figure for the modes of variability (4a).

Same layout as the ELI and SST-index skill figures (5a, 3a): one row per start
month (and analysis method), ACC and nRMSE side by side, ``lead:season`` tick
labels, open ACC markers filled where p < significance, NMME as a line plus
the min-max band of the individual models, and a one-row legend below.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

_MONTH_LETTERS = "JFMAMJJASOND"


def season_label(centre_month: int) -> str:
    """Three-letter season centred on ``centre_month`` (1 -> DJF, 7 -> JJA)."""
    return "".join(_MONTH_LETTERS[(int(centre_month) - 2 + i) % 12] for i in range(3))


def lead_season_ticklabels(target_months: Sequence[int]) -> list[str]:
    """``1:JJA``-style labels: lead season number and the season it verifies."""
    return [f"{position}:{season_label(month)}" for position, month in enumerate(target_months, start=1)]


def _values(ds, name: str, size: int) -> np.ndarray:
    values = np.asarray(ds[name].values, dtype=float) if name in ds else np.full(size, np.nan)
    return np.pad(values, (0, max(0, size - values.size)), constant_values=np.nan)[:size]


def _monthly_ylim(ylim, datasets, metric, size):
    """Widen the seasonal axis range to fit monthly skill (lead 1 is often
    beyond it), on the same 0.1 grid; ACC never above 1."""
    values = np.concatenate([
        _values(ds, name, size) for ds in datasets
        for name in (metric, f"{metric}_min", f"{metric}_max") if name in ds
    ] or [np.array([np.nan])])
    if not np.isfinite(values).any():
        return ylim
    low = min(ylim[0], np.floor((np.nanmin(values) - 0.02) * 10) / 10)
    high = max(ylim[1], np.ceil((np.nanmax(values) + 0.02) * 10) / 10)
    return low, (min(high, 1.0) if metric == "corr" else high)


def plot_mode_skill_figure(
    rows: Sequence[Mapping[str, Any]],
    *,
    models: Sequence[str],
    display_names: Mapping[str, str],
    metric_specs: Sequence[tuple[str, str, tuple[float, float] | None]],
    settings: Mapping[str, Any],
    title: str,
    significance_level: float = 0.1,
    nmme_label: str | None = None,
    nmme_range_label: str | None = None,
    monthly_rows: Sequence[Mapping[str, Any]] = (),
):
    """Draw the skill figure and return it.

    Each row is ``{"label": str, "scores": {model: Dataset}, "target_months":
    [centre month per lead season], "nmme": Dataset | None}``; datasets hold
    ``corr``/``pval``/``rmse`` along ``L`` in lead-season order, and the NMME
    dataset also ``corr_min``/``corr_max``/``rmse_min``/``rmse_max`` (NaN
    beyond the leads NMME covers). ``metric_specs`` is ``[(corr, label,
    ylim), (rmse, label, ylim)]``.

    ``monthly_rows`` are drawn below, as in the ELI/Niño3.4 figures' "ALL init
    average" row: ``{"label", "scores", "leads": [1, 2, ...], "nmme"}`` with
    skill along monthly leads. Their ACC markers stay open: an averaged p value
    is not a significance test.
    """
    fontz = settings["font_size"]
    title_fontz = fontz * settings["title_font_scale"]
    tick_fontz = fontz * settings["tick_font_scale"]
    legend_fontz = fontz * settings["legend_font_scale"]
    line_width = settings["line_width"]
    marker_size = fontz * settings["marker_size_scale"]
    colors, linestyles, markers = settings["model_colors"], settings["model_linestyles"], settings["model_markers"]
    references = {"corr": settings["acc_reference"], "rmse": settings["nrmse_reference"]}
    headers = {"corr": settings["acc_header"], "rmse": settings["nrmse_header"]}
    ylabels = {"corr": settings["acc_ylabel"], "rmse": settings["nrmse_ylabel"]}

    def style(model):
        return dict(color=colors.get(model, "tab:gray"), linestyle=linestyles.get(model, "-"),
                    linewidth=line_width)

    # Rows are drawn in the order given; a row with "monthly": True is a monthly
    # ALL-init row, so each method can be its own block (seasonal rows, then
    # its monthly row). ``monthly_rows`` are appended after ``rows``.
    all_rows = [(row, bool(row.get("monthly"))) for row in rows] + [(row, True) for row in monthly_rows]
    nrow, ncol = len(all_rows), len(metric_specs)
    legend_inches = 0.3  # one-row legend below the x-axis label
    top_inches = settings["top_inches"] + 0.25 * title.count("\n")  # room for each extra title line
    fig_height = (nrow * settings["row_height"] + top_inches
                  + settings["bottom_inches"] + legend_inches)
    fig, axes = plt.subplots(nrow, ncol, figsize=(settings["fig_width"], fig_height), squeeze=False)
    any_nmme = False

    for row_index, (row, monthly) in enumerate(all_rows):
        npos = len(row["leads"] if monthly else row["target_months"])
        position = np.asarray(row["leads"], dtype=float) if monthly else np.arange(1, npos + 1)
        nmme = row.get("nmme")
        for col, (metric, _, ylim) in enumerate(metric_specs):
            ax = axes[row_index, col]
            panel = chr(ord("a") + row_index * ncol + col)
            ax.set_title(f"({panel}) {row['label']}", loc="left", fontsize=title_fontz)
            if row_index == 0:
                ax.set_title(headers[metric], loc="center", fontsize=title_fontz)

            sources = [(model, row["scores"][model]) for model in models if model in row["scores"]]
            base_ylim = ylim  # the mode's configured range decides the reference line
            if monthly and ylim is not None:
                ylim = _monthly_ylim(ylim, [row["scores"][model] for model, _ in sources]
                                     + ([nmme] if nmme is not None else []), metric, npos)
            if nmme is not None:
                any_nmme = True
                low, high = _values(nmme, f"{metric}_min", npos), _values(nmme, f"{metric}_max", npos)
                ax.fill_between(position, low, high, where=np.isfinite(low) & np.isfinite(high),
                                color=colors["NMME"], alpha=settings["nmme_spread_alpha"], linewidth=0,
                                zorder=1)
                sources.append(("NMME", nmme))
            for model, ds in sources:
                line = style(model)
                values = _values(ds, metric, npos)
                marker = markers.get(model, "o")
                label = nmme_label if model == "NMME" else display_names.get(model, model)
                if metric == "corr":
                    pvalues = _values(ds, "pval", npos)
                    ax.plot(position, values, **line, marker=marker, markersize=marker_size,
                            markerfacecolor="none", label=label, zorder=3)
                    significant = np.where(
                        (not monthly) & np.isfinite(pvalues) & (pvalues < significance_level), values, np.nan)
                    ax.plot(position, significant, color=line["color"], linestyle="none", marker=marker,
                            markersize=marker_size, zorder=4)
                else:
                    ax.plot(position, values, **line, marker=marker, markersize=marker_size,
                            label=label, zorder=3)

            reference = references[metric]
            if metric == "corr" and base_ylim is not None and base_ylim[1] <= reference:
                reference = 0.0  # e.g. NAO/EA/SCA: the 0.5 line would sit on the top edge
            ax.axhline(reference, color=settings["reference_color"],
                       linewidth=settings["reference_line_width"])
            if monthly:
                ax.set_xticks(np.arange(1, position.max() + 1, 2))
                ax.set_xticks(np.arange(2, position.max() + 1, 2), minor=True)
                ax.set_xlim(0.5, position.max() + 0.5)
            else:
                ax.set_xticks(position)
                ax.set_xticklabels(lead_season_ticklabels(row["target_months"]))
                ax.set_xlim(0.5, npos + 0.5)
            if ylim is not None:
                ax.set_ylim(*ylim)
            if metric == "corr":
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
                ax.yaxis.set_minor_locator(MultipleLocator(0.1))
            else:
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(axis="both", labelsize=tick_fontz)
            ax.grid(settings["show_grid"], which="both", color="0.82", linewidth=0.6)
            ax.set_ylabel(ylabels[metric], fontsize=tick_fontz)
            if row_index == nrow - 1:
                xlabel = settings["monthly_xlabel"] if monthly else settings["xlabel"]
                ax.set_xlabel(xlabel, fontsize=tick_fontz)

    # nRMSE lines carry filled markers, so their handles show line and marker.
    handles, labels = axes[0, ncol - 1].get_legend_handles_labels()
    for ax in axes[1:, ncol - 1]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    order = [display_names.get(model, model) for model in models] + ([nmme_label] if any_nmme else [])
    legend = {label: handle for handle, label in zip(handles, labels)}
    labels = [label for label in order if label in legend]
    handles = [legend[label] for label in labels]
    if any_nmme and nmme_range_label:
        handles.append(mpatches.Patch(facecolor=colors["NMME"], alpha=settings["nmme_spread_alpha"], linewidth=0))
        labels.append(nmme_range_label)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.08 / fig_height),
               ncol=len(labels), fontsize=legend_fontz, frameon=False, handlelength=2.2,
               columnspacing=1.6)
    fig.suptitle(title, fontsize=fontz * 1.15, fontweight="bold", y=1.0 - 0.12 / fig_height)
    # tight_layout keeps the x-axis labels inside the rect; reserve only the legend row below it.
    fig.tight_layout(rect=[0.02, (legend_inches + 0.1) / fig_height, 0.99,
                           1.0 - top_inches / fig_height])
    return fig
