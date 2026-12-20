"""Regional probabilistic figures (2b notebooks) from existing 1d score caches."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr

from esp_lab.case_coverage import case_init_years
from workflows.leadtime_skill import probabilistic_figures as figures
from workflows.leadtime_skill import probabilistic_skill as skill
from workflows.leadtime_skill.regional_acc import natural_earth_land_mask


def run_regional_probabilistic_skill(
    *,
    realm: str,
    field: str,
    field_label: str,
    reference_label: str,
    grid: str,
    systems: Mapping[str, str],
    system_coverage: Mapping[str, Mapping[int, Sequence[int] | None] | None],
    member_subsets: Mapping[str, tuple[int, int]],
    diag_root: str | Path,
    figure_dir: str | Path,
    save_figure: Callable[..., None],
    years: tuple[int, int],
    init_months: Sequence[int],
    climatology_years: tuple[int, int],
    detrend: bool,
    min_years: int,
    regions: Mapping[str, Mapping[str, object]],
    paired_difference_region: str,
    difference_control: str,
    n_boot: int,
    figure_settings: Mapping[str, float],
    lat_min_abs: float | None = None,
    obs_product: str | None = None,
    prepare_scores: Callable[[xr.Dataset], xr.Dataset] | None = None,
    figure_suffix: str = "",
    show: bool = True,
) -> list[Path]:
    """Plot area-pooled curves and paired differences without recomputing scores.

    The notebook selects the exact 1d cache settings, regions and plot layout.
    Systems without start-year coverage for a given month are skipped.
    ``prepare_scores``, when given, is applied to every loaded score dataset
    before pooling (e.g. the sea-ice polar cap and weak-variability mask of 1d_ice),
    so the regional curves and paired differences use the cells the 1d maps show.
    """
    difference_spec = regions[paired_difference_region]
    if difference_control not in systems or difference_control in member_subsets:
        raise ValueError(f"Paired difference control must be a full-ensemble system: {difference_control!r}")

    scores = {}
    for label, tag in systems.items():
        for month in init_months:
            case_years = case_init_years(system_coverage.get(label), month, years)
            if case_years == []:
                continue
            scores[label, month] = skill.load_probabilistic_skill(
                diag_root, tag, realm, field, month, years=years, climatology_years=climatology_years,
                grid=grid, detrend=detrend, min_years=min_years, init_years=case_years,
                lat_min_abs=lat_min_abs, member_subsets=member_subsets.get(label), obs_product=obs_product,
            )
            if prepare_scores is not None:
                scores[label, month] = prepare_scores(scores[label, month])
    scored_years = sorted({
        int(year) for ds in scores.values()
        for year in ds["Y"].values[ds["rps"].notnull().any([d for d in ds["rps"].dims if d != "Y"]).values]
    })
    if not scored_years:
        raise ValueError(f"No valid scored start years for {realm}/{field} in the selected 1d caches.")

    period = f"{years[0]}–{years[1]}"
    if (scored_years[0], scored_years[-1]) != years:
        period += f", verified {scored_years[0]}–{scored_years[-1]}"
    detrend_label = "linear-detrend" if detrend else "no-detrend"
    context = (
        f"Starts {period}; climatology {climatology_years[0]}–{climatology_years[1]}; "
        f"{detrend_label}; reference {reference_label}. Terciles are leave-one-year-out against "
        "each system's own hindcast climate; RPSS and CRPSS are fair (ensemble-size corrected)."
    )
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def save(fig, filename, *, metric, title, caption):
        path = figure_dir / filename
        save_figure(fig, path, mode="", metric=metric, title=title,
                    caption=f"{caption} {context}", dpi=figure_settings["dpi"])
        print("Saved figure:", path)
        written.append(path)
        if show:
            plt.show()
        else:
            plt.close(fig)

    land_mask = None
    if any(spec.get("mask") in {"land", "ocean"} for spec in regions.values()):
        land_mask = natural_earth_land_mask(next(iter(scores.values())))

    curves = {}
    for month in init_months:
        subset = {key: ds for key, ds in scores.items() if key[1] == month}
        if not subset:
            continue
        common_cells = skill.common_valid(subset)
        for key, ds in subset.items():
            curves[key] = skill.regional_scores(ds, regions, keep=common_cells, land_mask=land_mask)

    for region, spec in regions.items():
        title = f"{field} ({field_label}) — {spec['label']}\nForecasts started {period}"
        fig = figures.plot_regional_scores(curves, region=region, title=title, settings=figure_settings)
        save(
            fig, f"fig_regional_prob_{realm}_{field.lower()}_{region}.png",
            metric="regional_prob_skill",
            title=f"{field} ({field_label}): {spec['label']} probabilistic skill vs lead",
            caption="Area-pooled RPSS, CRPSS, ROCSS and spread/RMSE over the cells every system scores "
                    "(cos-latitude weights).",
        )

    # Paired differences use fair scores only, so exclude member-matched benchmark subsets.
    labels = figures.ordered_systems(label for label, _ in scores if label not in member_subsets)
    e3sm_labels = [label for label in labels if label != "CESM-SMYLE"]
    pairs = [(label, difference_control) for label in e3sm_labels if label != difference_control]
    if "CESM-SMYLE" in labels:
        pairs += [(label, "CESM-SMYLE") for label in e3sm_labels]
    differences = skill.paired_differences(scores, pairs, difference_spec, n_boot=n_boot, land_mask=land_mask)
    if not differences:
        print("Skipping paired differences: no configured pair has a common start month.")
        return written

    ticks = {month: figures.lead_season_ticks(
        next(ds for (_, m), ds in scores.items() if m == month), month)
        for month in {m for _, _, m in differences}}
    title = f"{field} ({field_label}) — {difference_spec['label']}: paired differences\nForecasts started {period}"
    fig = figures.plot_paired_differences(differences, ticks, title=title, settings=figure_settings)
    save(
        fig, f"fig_{realm}_prob_{field.lower()}{figure_suffix}_paired_difference_{paired_difference_region}.png",
        metric="leadtime_prob_paired_difference",
        title=title,
        caption=f"Median difference A − B of area-pooled scores with its 95% range over {n_boot} "
                "paired start-year resamples (same years for both systems, common cells).",
    )
    return written
