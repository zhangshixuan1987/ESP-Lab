"""Tests for centralized modes-of-variability figure configuration."""

import ast
import builtins
from pathlib import Path

import numpy as np
import xarray as xr

from workflows.modes_of_variability import figure_config
from workflows.modes_of_variability.skill_figure import (
    lead_season_ticklabels,
    plot_mode_skill_figure,
    season_label,
)

EXPECTED_MODES = {
    "NAM", "NAO", "SAM", "PNA", "NPO", "PDO", "NPGO", "EA", "SCA",
    "AMO", "PSA1", "PSA2",
}


def test_every_supported_plot_mode_has_one_profile():
    assert set(figure_config.MODE_FIGURE_PROFILES) == EXPECTED_MODES


def test_resolved_settings_do_not_mutate_shared_presets():
    first = figure_config.get_eof_pattern_settings("PNA")
    first["preferred_init_by_season"]["DJF"] = 5
    first["levels"][0] = 999

    second = figure_config.get_eof_pattern_settings("PNA")
    assert second["preferred_init_by_season"]["DJF"] == 11
    assert second["levels"][0] == -3.0


def test_pressure_and_temperature_profiles_use_expected_contours():
    np.testing.assert_allclose(
        figure_config.get_eof_pattern_settings("PNA")["levels"],
        np.arange(-3.0, 3.01, 0.5),
    )
    np.testing.assert_allclose(
        figure_config.get_eof_pattern_settings("PDO")["levels"],
        np.arange(-1.0, 1.01, 0.2),
    )


def test_global_teleconnection_overrides_are_shared():
    for mode in EXPECTED_MODES:
        settings = figure_config.get_teleconnection_settings(mode)
        assert settings["figsize_width"] == 16.0
        assert settings["longitude_ticks"].tolist() == [-180, -120, -60, 0, 60, 120, 180]


def test_atlantic_eof_layouts_are_wide_and_npo_profile_stays_unchanged():
    npo = figure_config.get_eof_pattern_settings("NPO")

    for mode in ("NAO", "EA", "SCA"):
        settings = figure_config.get_eof_pattern_settings(mode)
        assert settings["figsize_width"] == 15.5
        assert settings["figsize_row_height"] == 2.0
        assert settings["subplot_wspace"] == 0.08
        assert settings["subplot_hspace"] == 0.18

    amo = figure_config.get_eof_pattern_settings("AMO")
    assert amo["figsize_width"] == 11.0
    assert amo["figsize_row_height"] == 2.0
    assert amo["subplot_wspace"] == 0.08
    assert amo["subplot_hspace"] == 0.18
    assert amo["column_header_scale"] == 0.60
    assert amo["transform_first"] is True
    assert "transform_first" not in figure_config.get_eof_pattern_settings("NAO")
    assert figure_config.get_teleconnection_settings("AMO")["transform_first"] is True
    assert "transform_first" not in figure_config.get_teleconnection_settings("NAO")

    assert npo["figsize_width"] == 15.5
    assert npo["figsize_row_height"] == 2.0
    assert npo["subplot_wspace"] == 0.08
    assert npo["subplot_hspace"] == 0.22
    assert npo["panel_title_two_lines"] is False


def test_pdo_eof_layout_is_wide_and_compact():
    settings = figure_config.get_eof_pattern_settings("PDO")

    assert settings["figsize_width"] == 15.5
    assert settings["figsize_row_height"] == 2.0
    assert settings["subplot_wspace"] == 0.08
    assert settings["subplot_hspace"] == 0.22
    assert settings["panel_title_scale"] == 0.44
    assert settings["column_header_scale"] == 0.60


def test_psa1_and_psa2_restore_per_panel_coordinate_labels():
    psa1 = figure_config.get_eof_pattern_settings("PSA1")
    psa2 = figure_config.get_eof_pattern_settings("PSA2")
    sam = figure_config.get_eof_pattern_settings("SAM")

    for mode in ("PSA1", "PSA2"):
        overrides = figure_config.MODE_FIGURE_PROFILES[mode]["eof_overrides"]
        assert overrides == {
            "polar_longitude_labels_each_panel": True,
            "polar_latitude_labels_each_panel": True,
        }

    for settings in (psa1, psa2):
        assert "polar_column_width" not in settings
        assert "polar_colorbar_width" not in settings
        assert settings["figsize_row_height"] == 3.8
        assert settings["subplot_top"] == 0.88
        assert settings["subplot_wspace"] == 0.50
        assert settings["subplot_hspace"] == 0.15
        assert settings["polar_metric_box_x"] == 0.90
        assert settings["polar_metric_box_y"] == 0.020
        assert settings["map_label_scale"] == 0.70
        assert settings["polar_longitude_label_radius"] == 0.625
        assert settings["polar_longitude_labels_each_panel"] is True
        assert settings["polar_latitude_labels_each_panel"] is True
        assert settings["column_header_y_shift"] == 0.16

    assert sam["subplot_wspace"] == 0.70
    assert sam["subplot_hspace"] == 0.22
    assert sam["polar_longitude_labels_each_panel"] is True
    assert sam["polar_latitude_labels_each_panel"] is True


def test_npgo_eof_layout_matches_compact_north_pacific_sst_geometry():
    settings = figure_config.get_eof_pattern_settings("NPGO")

    assert settings["figsize_width"] == 15.5
    assert settings["figsize_row_height"] == 2.0
    assert settings["subplot_wspace"] == 0.08
    assert settings["subplot_hspace"] == 0.22


def test_complete_setup_preserves_public_notebook_sections():
    setup = figure_config.build_figure_setup("PNA", include_nmme=True)
    assert set(setup) == {"common", "eof_patterns", "teleconnections", "skill", "pc_time_series"}
    # Time-series and skill figures give each system the same colour.
    skill, pc = setup["skill"], setup["pc_time_series"]
    for model, style in pc["model_styles"].items():
        assert style["color"] == skill["model_colors"][model]
    assert figure_config.metric_specs("PNA")[1][2] == (0.6, 1.3)


def test_amv_box_index_is_box_minus_near_global_mean():
    import numpy as np
    import xarray as xr

    from workflows.modes_of_variability.analysis import ALTERNATE_INDICES, amv_box_index

    lat = np.arange(-90.0, 90.1, 5.0)
    lon = np.arange(0.0, 360.0, 5.0)
    field = xr.DataArray(np.zeros((2, lat.size, lon.size)), dims=("time", "lat", "lon"),
                         coords={"time": [0, 1], "lat": lat, "lon": lon})
    in_box = (field.lat >= 0) & (field.lat <= 60) & (field.lon >= 280)
    field = field + 1.0                          # uniform warming: removed by the 60S-60N mean
    field = field.where(~in_box.broadcast_like(field), field + 0.5)
    mask = xr.ones_like(field.isel(time=0), dtype=bool)
    index = amv_box_index(field, mask)
    box_fraction = float(np.cos(np.deg2rad(field.lat)).where(in_box & (abs(field.lat) <= 60)).sum()
                         / np.cos(np.deg2rad(field.lat)).where((abs(field.lat) <= 60) & (field.lon >= 0)).sum())
    np.testing.assert_allclose(index.values, 0.5 * (1 - box_fraction), rtol=1e-6)
    assert index.attrs["units"] == "K"
    # Land (masked) cells never enter: a huge value on masked cells changes nothing.
    land = (field.lat == 30) & (field.lon == 300)
    masked = field.where(~land.broadcast_like(field), 1e6)
    np.testing.assert_allclose(amv_box_index(masked, mask & ~land).values,
                               amv_box_index(field, mask & ~land).values)
    assert ALTERNATE_INDICES["AMO"]["variable"] == "amo_box"
    assert ALTERNATE_INDICES["NAO"] == {"method": "station", "variable": "nao_station", "title": "Station-based"}


def test_seasonal_skill_index_scores_three_month_means_for_monthly_products():
    import numpy as np
    import xarray as xr

    from workflows.modes_of_variability.analysis import (
        seasonal_reference_index,
        seasonal_skill_index,
    )

    leads = np.arange(1, 25)
    target = (5 + leads - 1 - 1) % 12 + 1                       # May start: L=1 is May
    values = np.broadcast_to(leads.astype(float)[None, :, None], (2, 24, 3)).copy()
    monthly = xr.Dataset(
        {"mode_index": (("Y", "L", "M"), values), "target_month": ("L", target),
         "valid_time": (("Y", "L"), np.zeros((2, 24)))},
        coords={"Y": [1980, 1981], "L": leads},
    )
    index, time = seasonal_skill_index(monthly)
    assert list(index.L.values) == [3, 6, 9, 12, 15, 18, 21]       # JJA, SON, DJF, ...; L=24 lacks month 25
    np.testing.assert_allclose(index.isel(Y=0, M=0).values, [3, 6, 9, 12, 15, 18, 21])  # mean of L-1..L+1
    assert time.sizes["L"] == 7
    nmme_like = monthly.isel(L=slice(0, 12))                          # NMME: 12 monthly leads
    assert list(seasonal_skill_index(nmme_like)[0].L.values) == [3, 6, 9]

    seasonal = monthly.isel(L=slice(2, None, 3))                     # pressure-mode products: L=3,6,...
    index, _ = seasonal_skill_index(seasonal)
    np.testing.assert_array_equal(index.values, seasonal["mode_index"].values)  # unchanged

    ref = xr.Dataset({"mode_index": ("time", np.arange(12.0))}, attrs={"frequency": "monthly"})
    np.testing.assert_allclose(seasonal_reference_index(ref).values[1:-1], np.arange(1.0, 11.0))
    ref.attrs["frequency"] = "seasonal"
    np.testing.assert_array_equal(seasonal_reference_index(ref).values, np.arange(12.0))


def test_station_nao_scales_each_nmme_model_by_its_own_spread():
    import xarray as xr

    from workflows.modes_of_variability.analysis import StationNaoDefinition, station_nao_model

    definition = StationNaoDefinition()
    rng = np.random.default_rng(0)
    lat, lon = np.array([35.0, 40.0, 60.0, 65.0]), np.array([335.0, 340.0, 350.0, 355.0])

    def field(labels, scales):
        data = rng.standard_normal((30, 2, len(labels), lat.size, lon.size)) * np.asarray(scales)[None, None, :, None, None]
        return xr.DataArray(data, dims=("Y", "L", "M", "lat", "lon"),
                            coords={"Y": np.arange(30), "L": [1, 2], "M": labels, "lat": lat, "lon": lon})

    # NMME: a model with 10x the variance must not dominate the pooled scale.
    labels = ["A:M1", "A:M2", "B:M1", "B:M2"]
    index = station_nao_model(field(labels, [1, 1, 10, 10]), definition)
    spread = {model: float(index.sel(M=[m for m in labels if m.startswith(model)]).std(("Y", "M")).mean())
              for model in "AB"}
    np.testing.assert_allclose(spread["A"], spread["B"], rtol=0.15)
    # Single-model products (E3SM/SMYLE "EN00" labels) keep the pooled scale.
    data = field(["EN00", "EN01"], [1, 1])
    south = data.sel(lon=definition.south_lon % 360, lat=definition.south_lat, method="nearest")
    north = data.sel(lon=definition.north_lon % 360, lat=definition.north_lat, method="nearest")
    expected = south / south.std(("Y", "M")) - north / north.std(("Y", "M"))
    np.testing.assert_allclose(station_nao_model(data, definition).values, expected.values)


def test_nmme_amo_and_nao_index_signatures_cover_the_second_index():
    import argparse

    from scripts import run_process_modes_of_variability as processor

    assert processor.wants_amv_box("nmme", {"mode": "AMO"})
    assert not processor.wants_amv_box("nmme", {"mode": "PDO"})
    args = argparse.Namespace(
        clim_start=1981, clim_end=2010, target_dlat=5, target_dlon=5, regrid_method="conservative",
        no_periodic=False, start_year=1980, end_year=2018, monthly_nlead=24, nmme_root=".",
        nmme_models=["A"], nmme_field="auto", nmme_sst_land_mask=True, nmme_fixed_dir=".",
        eof_scaling=True, remove_domain_mean=False, eof_bootstrap_iterations=0,
        eof_bootstrap_seed=0, eof_bootstrap_confidence=0.9, obs_start_year=1950, obs_end_year=2020)
    base = {"field": "SST", "frequency": "monthly", "eof_number": 1, "domain_mode": "AMO"}
    amo = processor.configuration_signature("nmme", {**base, "mode": "AMO"}, args, include_mode=True)
    nao = processor.configuration_signature(
        "nmme", {**base, "field": "PSL", "frequency": "seasonal", "mode": "NAO"}, args, include_mode=True)
    assert "amv_box_definition" in amo and "station_nao_scaling" in nao
    # The field cache signature is unchanged, so only the index is rebuilt.
    assert "amv_box" not in processor.configuration_signature("nmme", {**base, "mode": "AMO"}, args, include_mode=False)


# ------------------------------------------------------------------------
# Layout checks for the modes-of-variability skill figure (5a)
# ------------------------------------------------------------------------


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


# ------------------------------------------------------------------------
# The 5a figure functions read every outside name from ``ctx`` (no hidden notebook globals)
# ------------------------------------------------------------------------
MODULE = Path(__file__).resolve().parents[1] / "workflows" / "modes_of_variability" / "mov_figures.py"
MODULE_NAMES = {"np", "pd", "plt", "xr", "warnings", "mov", "display", "mlines", "ctx", "Mapping", "Any",
                "CONTEXT_NAMES"}


def test_figure_functions_bind_every_outside_name():
    tree = ast.parse(MODULE.read_text())
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "figure_context"):
        assigned, loaded = set(), set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Name):
                (assigned if isinstance(node.ctx, (ast.Store, ast.Del)) else loaded).add(node.id)
            elif isinstance(node, ast.FunctionDef) and node is not fn:
                assigned.add(node.name)
            elif isinstance(node, ast.arg):
                assigned.add(node.arg)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    assigned.add((alias.asname or alias.name).split(".")[0])
        unbound = loaded - assigned - set(dir(builtins)) - MODULE_NAMES
        assert not unbound, f"{fn.name} reads names it never binds: {sorted(unbound)}"
