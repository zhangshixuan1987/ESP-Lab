"""One line style per forecast system, shared by every ESP-Lab figure.

Keys are the display labels used in legends. E3SMv3-4DEnVarOcn/Lnd are not in
production yet but keep reserved colours so they look the same when turned on.
"""

from __future__ import annotations

FORECAST_SYSTEM_STYLES: dict[str, dict[str, str]] = {
    "E3SMv3-FOSIRL": {"color": "black", "linestyle": "-", "marker": "o"},
    "E3SMv3-Reanalysis": {"color": "tab:blue", "linestyle": "-", "marker": "o"},
    "CESM-SMYLE": {"color": "tab:orange", "linestyle": "--", "marker": "o"},
    # CESM-SMYLE rescored on random subsets with the E3SM ensemble size (1d probabilistic skill).
    "CESM-SMYLE (10 mem)": {"color": "tab:orange", "linestyle": ":", "marker": "s"},
    "NMME": {"color": "tab:red", "linestyle": "--", "marker": "o"},
    "E3SMv3-4DEnVarOcn": {"color": "tab:purple", "linestyle": "-", "marker": "o"},
    "E3SMv3-4DEnVarLnd": {"color": "tab:green", "linestyle": "-", "marker": "o"},
}

# Legend order used by the skill figures: E3SM systems, then the benchmarks.
FORECAST_SYSTEM_ORDER = tuple(FORECAST_SYSTEM_STYLES)


def system_style(label: str) -> dict[str, str]:
    """Style for ``label``; unknown systems get a grey solid line.

    Any other CESM-SMYLE member-subset label (e.g. "CESM-SMYLE (8 mem)") takes the
    "CESM-SMYLE (10 mem)" style.
    """
    if label not in FORECAST_SYSTEM_STYLES and label.startswith("CESM-SMYLE ("):
        label = "CESM-SMYLE (10 mem)"
    return dict(FORECAST_SYSTEM_STYLES.get(label, {"color": "tab:gray", "linestyle": "-", "marker": "o"}))


__all__ = ["FORECAST_SYSTEM_ORDER", "FORECAST_SYSTEM_STYLES", "system_style"]
