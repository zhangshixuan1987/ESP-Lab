"""Monthly-lead skill of mode indices for the "ALL init average" skill row (5a).

The seasonal rows of the 5a skill figures score 3-month means at lead seasons;
this module scores monthly-mean indices at every monthly lead with the same
skill function (``stats.compute_skill_seasonal``) and the same common-target-
year rule, then averages over start months as the ELI / Niño3.4 figures do.
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import xarray as xr

from esp_lab import stats
from workflows.modes_of_variability import cross_source

SKILL_METRICS = ("corr", "pval", "rmse")


def common_leads(indices: Mapping[str, xr.DataArray], max_lead: int) -> list[int]:
    """Monthly leads every source has, capped at ``max_lead``."""
    shared = set.intersection(*(set(map(int, index.L.values)) for index in indices.values()))
    return sorted(lead for lead in shared if lead <= int(max_lead))


def lead_skill(
    index: xr.DataArray,
    time: xr.DataArray,
    observation: xr.DataArray,
    cohorts: Mapping[int, Sequence[int]],
    *,
    climatology: tuple[int, int],
    detrend: bool,
) -> xr.Dataset:
    """Skill of one (Y, L, M) index at each of its leads on the given target years."""
    return stats.compute_skill_seasonal(
        index, time, observation, *climatology,
        nleadavg=1, nleads=index.sizes["L"], resamp=0, detrend=detrend,
        is_anomaly=True, target_years_by_lead={int(k): list(v) for k, v in cohorts.items()},
    ).load()


def monthly_lead_skill(
    indices: Mapping[str, xr.DataArray],
    times: Mapping[str, xr.DataArray],
    observation: xr.DataArray,
    *,
    leads: Sequence[int],
    climatology: tuple[int, int],
    detrend: bool,
    require_all_members: bool,
    cohorts: Mapping[int, Sequence[int]] | None = None,
) -> tuple[dict[str, xr.Dataset], dict[int, list[int]]]:
    """Score every source at ``leads`` on the target years they all share.

    Returns ``({source: skill}, cohorts)``; pass ``cohorts`` to score on target
    years chosen elsewhere (e.g. shared with NMME).
    """
    leads = [int(lead) for lead in leads]
    selected = {name: index.sel(L=leads) for name, index in indices.items()}
    selected_time = {name: times[name].sel(L=leads) for name in indices}
    if cohorts is None:
        cohorts = stats.common_valid_target_years_seasonal(
            selected, selected_time, observation, leads, require_all_members=require_all_members,
        )
    skill = {
        name: lead_skill(selected[name], selected_time[name], observation, cohorts,
                         climatology=climatology, detrend=detrend)
        for name in selected
    }
    return skill, {int(k): list(v) for k, v in cohorts.items()}


def all_init_average(skill_by_init: Mapping[int, Mapping[str, xr.Dataset]]) -> dict[str, xr.Dataset]:
    """Average each source's skill over start months, lead by lead.

    The p value is not averaged (an averaged p value is not a significance
    test), so the averaged row carries only ``corr`` and ``rmse``.
    """
    months = list(skill_by_init)
    sources = set.intersection(*(set(skill_by_init[month]) for month in months))
    averaged = {}
    for source in sources:
        stacked = xr.concat(
            [skill_by_init[month][source][["corr", "rmse"]] for month in months],
            dim=xr.DataArray(months, dims="startmonth", name="startmonth"), join="outer",
        )
        averaged[source] = stacked.mean("startmonth", skipna=False)
    return averaged


def nmme_score_function(
    time: xr.DataArray,
    observation: xr.DataArray,
    cohorts: Mapping[int, Sequence[int]],
    *,
    climatology: tuple[int, int],
    detrend: bool,
) -> Callable[[xr.DataArray], xr.Dataset]:
    """Skill function for ``cross_source.nmme_skill``: a model is scored at the
    leads it has (3+ start years) and is NaN beyond them."""
    def score(index: xr.DataArray) -> xr.Dataset:
        all_leads = [int(lead) for lead in index.L.values]
        leads = [lead for lead in all_leads
                 if int(index.sel(L=lead).notnull().any("M").sum()) >= 3]
        if not leads:
            return xr.Dataset(
                {metric: ("L", np.full(len(all_leads), np.nan)) for metric in SKILL_METRICS},
                coords={"L": all_leads},
            )
        result = lead_skill(index.sel(L=leads), time.sel(L=leads), observation,
                            {lead: cohorts[lead] for lead in leads},
                            climatology=climatology, detrend=detrend)
        return result.reindex(L=all_leads)
    return score


def nmme_all_init_average(nmme_by_init: Mapping[int, xr.Dataset]) -> xr.Dataset:
    """Start-month average of NMME skill: the multi-model line is averaged, and
    the band spans the individual models' start-month-averaged skill (needs
    ``nmme_skill(..., keep_units=True)``)."""
    months = list(nmme_by_init)
    dim = xr.DataArray(months, dims="startmonth", name="startmonth")
    stacked = xr.concat([nmme_by_init[month] for month in months], dim=dim, join="outer")
    unit = "model" if "corr_by_model" in stacked else "member"
    result = stacked[["corr", "rmse"]].mean("startmonth", skipna=False)
    for metric in ("corr", "rmse"):
        per_unit = stacked[f"{metric}_by_{unit}"].mean("startmonth", skipna=False)
        result[f"{metric}_min"] = per_unit.min(unit, skipna=True)
        result[f"{metric}_max"] = per_unit.max(unit, skipna=True)
    return result


def nmme_monthly_index_and_time(
    dataset: xr.Dataset, variable: str = "mode_index"
) -> tuple[xr.DataArray, xr.DataArray]:
    """Monthly NMME index (``variable``) and valid time with integer start years."""
    years = cross_source._initialization_years(dataset, "NMME")
    dataset = dataset.assign_coords(Y=years)
    return dataset[variable], dataset["valid_time"]


__all__ = [
    "all_init_average",
    "common_leads",
    "lead_skill",
    "monthly_lead_skill",
    "nmme_all_init_average",
    "nmme_monthly_index_and_time",
    "nmme_score_function",
]
