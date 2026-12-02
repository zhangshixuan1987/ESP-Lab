import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import xarray as xr

from workflows.diagnostics import telecon_summary_figure as figures

NAMES = {"E3SM-FOSIRL": "E3SMv3-FOSIRL", "E3SM-Reanalysis": "E3SMv3-Reanalysis"}


def _metrics(low_corr=-0.13):
    rng = np.random.default_rng(0)
    shape = (1, 2, 2, 7)
    data = {
        "pattern_correlation": rng.uniform(low_corr, 0.3, shape),
        "centered_rmse": rng.uniform(0.2, 0.3, shape),
        "amplitude_ratio": rng.uniform(1.0, 1.7, shape),
        "sign_agreement_fraction": rng.uniform(0.45, 0.6, shape),
    }
    dims = ("variable", "system", "init_month", "L")
    return xr.Dataset({k: (dims, v) for k, v in data.items()},
                      coords={"variable": ["TS"], "system": list(NAMES), "init_month": [5, 11],
                              "L": [3, 6, 9, 12, 15, 18, 21]})


def _kwargs():
    return dict(variable="TS", index_display="NAM", systems=list(NAMES), display_names=NAMES,
                init_months=[5, 11], initialization_years=(1980, 2018))


def test_summary_uses_skill_figure_layout():
    fig = figures.plot_fidelity_summary(_metrics(), **_kwargs())
    axes = np.asarray(fig.axes).reshape(2, 4)
    assert axes[0, 0].get_title(loc="left") == "(a) MAY init"
    assert axes[1, 0].get_title(loc="left") == "(e) NOV init"
    assert [t.get_text() for t in axes[0, 0].get_xticklabels()][:3] == ["1:JJA", "2:SON", "3:DJF"]
    assert [t.get_text() for t in axes[1, 0].get_xticklabels()][0] == "1:DJF"
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == list(NAMES.values())
    colors = [line.get_color() for line in axes[0, 0].lines if line.get_label() in NAMES.values()]
    assert colors == ["black", "tab:blue"]
    assert "Forecasts started 1980–2018" in fig._suptitle.get_text()


def test_taylor_extent_fits_the_data():
    theta, r_max, ticks = figures._taylor_extent(np.array([0.2, 0.5]), np.array([1.2]))
    assert theta == 90.0 and r_max == 1.5 and ticks.min() == 0.0
    theta, r_max, ticks = figures._taylor_extent(np.array([-0.13, 0.3]), np.array([1.74]))
    assert 95 < theta < 105                     # just past -0.13, not a half circle
    assert r_max == 2.0 and ticks.min() == -0.2
    fig = figures.plot_taylor_diagram(_metrics(), **_kwargs())
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["(a) MAY init", "(b) NOV init"]
    numbers = {t.get_text() for t in fig.axes[0].texts}
    assert {str(k) for k in range(1, 8)} <= numbers   # every point carries its lead season


def test_telecon_notebooks_use_the_shared_figures():
    root = Path(__file__).resolve().parents[1] / "jupyter"
    for name in ("3b_sst_telecon", "4c_eli_telecon", "5b_atm_mov_telecon", "5b_ocn_mov_telecon"):
        source = "\n".join("".join(c["source"]) for c in json.loads((root / f"{name}.ipynb").read_text())["cells"])
        assert "telecon_figures.plot_fidelity_summary(" in source, name
        assert "telecon_figures.plot_taylor_diagram(" in source, name
        assert "METHOD_STYLES" not in source, name


def test_lead_labels_do_not_overlap_when_points_cluster():
    import numpy as np

    from workflows.diagnostics.telecon_summary_figure import _repel_label_offsets

    # Six markers within 3 points of each other, two of them identical.
    points = np.array([[100, 100], [100, 100], [102, 101], [101, 103], [103, 102], [99, 102]], float)
    labels = points + _repel_label_offsets(points)
    gaps = [np.hypot(*(labels[i] - labels[j])) for i in range(6) for j in range(i + 1, 6)]
    assert min(gaps) > 7.0                                  # no two numbers on top of each other
    assert np.hypot(*(labels - points).T).max() < 40.0      # each stays near its marker
    assert np.array_equal(_repel_label_offsets(points), _repel_label_offsets(points))  # deterministic
