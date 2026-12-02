"""Layout checks for the modes-of-variability skill figure (5a)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import xarray as xr

from workflows.modes_of_variability import figure_config
from workflows.modes_of_variability.skill_figure import (
    lead_season_ticklabels,
    plot_mode_skill_figure,
    season_label,
)

MODELS = ("E3SM-FOSIRL", "E3SM-Reanalysis", "SMYLE")
NAMES = {"E3SM-FOSIRL": "E3SMv3-FOSIRL", "E3SM-Reanalysis": "E3SMv3-Reanalysis", "SMYLE": "CESM-SMYLE"}
LEADS = np.arange(3, 22, 3)


def _scores(n=7, seed=0):
    rng = np.random.default_rng(seed)
    return xr.Dataset(
        {"corr": ("L", rng.uniform(0, 0.8, n)), "pval": ("L", rng.uniform(0, 0.3, n)),
         "rmse": ("L", rng.uniform(0.75, 1.05, n))},
        coords={"L": LEADS[:n]},
    )


def _nmme():
    ds = _scores(3, seed=1).astype(float)
    for metric in ("corr", "rmse"):
        ds[f"{metric}_min"] = ds[metric] - 0.1
        ds[f"{metric}_max"] = ds[metric] + 0.1
    return ds.reindex(L=LEADS)


def test_season_labels_follow_centre_month():
    assert [season_label(m) for m in (1, 4, 7, 10)] == ["DJF", "MAM", "JJA", "SON"]
    assert lead_season_ticklabels([7, 10, 1]) == ["1:JJA", "2:SON", "3:DJF"]


def test_mode_skill_figure_matches_eli_layout():
    rows = [
        {"label": "MAY init", "scores": {m: _scores() for m in MODELS}, "nmme": _nmme(),
         "target_months": [7, 10, 1, 4, 7, 10, 1]},
        {"label": "NOV init", "scores": {m: _scores() for m in MODELS}, "nmme": _nmme(),
         "target_months": [1, 4, 7, 10, 1, 4, 7]},
    ]
    settings = figure_config.build_figure_setup("PSA1")["skill"]
    fig = plot_mode_skill_figure(
        rows, models=MODELS, display_names=NAMES, metric_specs=figure_config.metric_specs("PSA1"),
        settings=settings, title="t", nmme_label="NMME", nmme_range_label="NMME range",
    )
    axes = np.asarray(fig.axes).reshape(2, 2)
    # Rows are start months, columns ACC / nRMSE, all seven lead seasons.
    assert axes[0, 0].get_title(loc="left") == "(a) MAY init"
    assert axes[1, 1].get_title(loc="left") == "(d) NOV init"
    assert [axes[0, 0].get_title(), axes[0, 1].get_title()] == ["ACC", "nRMSE"]
    assert [t.get_text() for t in axes[0, 0].get_xticklabels()][-1] == "7:DJF"
    # One legend row below the panels, in the 4a order and colours.
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == [
        "E3SMv3-FOSIRL", "E3SMv3-Reanalysis", "CESM-SMYLE", "NMME", "NMME range",
    ]
    assert legend._ncols == 5
    colors = settings["model_colors"]
    assert (colors["E3SM-FOSIRL"], colors["E3SM-Reanalysis"], colors["SMYLE"], colors["NMME"]) == (
        "black", "tab:blue", "tab:orange", "tab:red")


def test_acc_reference_is_zero_for_every_mode():
    # ACC 0 / nRMSE 1 mark no skill relative to climatology; significance is the filled markers.
    rows = [{"label": "MAY init", "scores": {m: _scores() for m in MODELS},
             "target_months": [7, 10, 1, 4, 7, 10, 1]}]
    settings = figure_config.build_figure_setup("NAO")["skill"]
    for mode, expected in (("NAO", 0.0), ("PSA1", 0.0), ("PDO", 0.0)):
        fig = plot_mode_skill_figure(
            rows, models=MODELS, display_names=NAMES, metric_specs=figure_config.metric_specs(mode),
            settings=settings, title="t",
        )
        acc_axis = fig.axes[0]
        assert [line.get_ydata()[0] for line in acc_axis.lines if len(line.get_xdata()) == 2] == [expected]


def test_monthly_row_uses_the_same_acc_reference_as_seasonal_rows():
    rows = [{"label": "MAY init", "scores": {m: _scores() for m in MODELS}, "target_months": [7, 10, 1, 4, 7, 10, 1]}]
    monthly = xr.Dataset({"corr": ("L", np.linspace(0.6, 0.0, 24)), "rmse": ("L", np.full(24, 1.0))},
                         coords={"L": np.arange(1, 25)})
    fig = plot_mode_skill_figure(
        rows, models=MODELS, display_names=NAMES, metric_specs=figure_config.metric_specs("NAO"),
        settings=figure_config.build_figure_setup("NAO")["skill"], title="t",
        monthly_rows=[{"label": "m", "scores": {m: monthly for m in MODELS}, "leads": list(range(1, 25))}],
    )
    seasonal_acc, monthly_acc = fig.axes[0], fig.axes[2]
    refs = [[line.get_ydata()[0] for line in ax.lines if len(line.get_xdata()) == 2] for ax in (seasonal_acc, monthly_acc)]
    assert refs == [[0.0], [0.0]]   # 0 in every ACC panel, seasonal and monthly


def test_monthly_rows_can_close_each_method_block():
    monthly = xr.Dataset({"corr": ("L", np.linspace(0.5, 0.0, 24)), "rmse": ("L", np.full(24, 1.0))},
                         coords={"L": np.arange(1, 25)})
    rows = []
    for method in ("Station-based", "Projected EOF"):
        rows += [{"label": f"{method}, {m}", "scores": {k: _scores() for k in MODELS},
                  "target_months": [7, 10, 1, 4, 7, 10, 1]} for m in ("MAY init", "NOV init")]
        rows.append({"label": f"{method}, monthly", "scores": {k: monthly for k in MODELS},
                     "leads": list(range(1, 25)), "monthly": True})
    fig = plot_mode_skill_figure(rows, models=MODELS, display_names=NAMES,
                                 metric_specs=figure_config.metric_specs("NAO"),
                                 settings=figure_config.build_figure_setup("NAO")["skill"], title="t")
    left = np.asarray(fig.axes).reshape(6, 2)[:, 0]
    assert [ax.get_title(loc="left") for ax in left] == [
        "(a) Station-based, MAY init", "(c) Station-based, NOV init", "(e) Station-based, monthly",
        "(g) Projected EOF, MAY init", "(i) Projected EOF, NOV init", "(k) Projected EOF, monthly"]
    assert [t.get_text() for t in left[2].get_xticklabels()][0] == "1"    # monthly leads
    assert [t.get_text() for t in left[3].get_xticklabels()][0] == "1:JJA"  # seasonal again
