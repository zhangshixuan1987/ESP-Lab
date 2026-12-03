import json
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.base import is_dask_collection

from esp_lab import eli_diagnostics
from esp_lab.utils.resource_utils import ResourceTracker

ELI_NOTEBOOK = Path(__file__).parents[1] / "jupyter" / "4a_eli_skill_ts.ipynb"
ELI_DIAGNOSTICS_NOTEBOOK = (
    Path(__file__).parents[1] / "jupyter" / "4b_eli_diagnostics.ipynb"
)


def test_eli_notebook_resolves_index_in_model_filename_templates():
    notebook = json.loads(ELI_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    # Model files start with their source folder name (cache tag / CESM-SMYLE).
    assert 'f"{{prefix}}_init{{init_month:02d}}_{INDEX}' in source
    assert 'f"CESM-SMYLE_init{{init_month:02d}}_{INDEX}' in source
    assert 'e3sm_template.replace("{prefix}", entry["cache_tag"])' in source
    assert "E3SMLE{" not in source and "BSMYLE{" not in source
    assert 'derivation_mode = "auto"' in source
    assert '"cache_mode": derivation_mode' in source
    # Missing inputs are built by the helper shared with 4b.
    assert "eli_tools.ensure_eli_inputs(" in source
    assert 'obs_files={"ELI": [OBS_ELI_SEASONAL_FILE]}' in source


def test_eli_notebook_uses_explicit_compact_figure_layouts():
    notebook = json.loads(ELI_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    # Skill figure: fixed height per row, so two- and four-start figures match.
    assert '"row_height": 2.5' in source
    assert 'fig_height = nrow * plot_cfg["row_height"]' in source
    assert '"fig_height": 12.5' not in source
    # Time-series figure keeps its fixed size.
    assert '"fig_width": 16.0' in source
    assert '"fig_height": 8.5' in source
    assert 'fig = plt.figure(figsize=(fig_width, fig_height))' in source
    assert 'row_height_scale' not in source
    assert source.count('fig.suptitle(') == 2
    assert 'AnchoredOffsetbox(' in source
    assert 'child=HPacker(children=metric_columns' in source
    assert 'annotation_start_y' not in source
    assert 'seasonal_skill, seasonal_common_target_years' in source
    assert 'retain_complete_seasonal_leads(' in source
    assert 'scores.L if month is None else scores.L - plot_cfg["seasonal_lead_offset"]' in source
    assert 'season_labels_by_month' in source
    assert 'Seasonal skill by initialization and overall monthly skill' in source
    assert '"plot_months": [11, 5]' in source
    assert '"target_leads": {11: [3, 15], 5: [9, 21]}' in source
    assert 'reference_times = eli_seas_time[reference_model][month].sel(L=lead)' in source
    assert 'values = eli_seas_dd[model][month].sel(L=lead)' in source
    assert 'score = seasonal_skill[model][month].sel(L=lead)' in source
    assert 'nmme_eli_seas_timeseries[month]["values"].sel(L=lead)' in source
    assert 'label="HadISST2"' in source
    assert 'NMME_STYLE = {"label": "NMME"' in source
    assert '"title": f"{INDEX} Seasonal Skill Scores | Forecasts started {START_YEAR}–{END_YEAR}"' in source
    assert "Forecasts started {nmme_year0}–{nmme_year1} (years shared with NMME)" in source
    assert '"title": f"{INDEX} DJF Anomaly Time Series"' in source
    assert '"legend_ncol": 4' in source
    assert 'def _reorder_legend_row_major(' in source
    assert '"legend_facecolor": "#fcfcfc"' in source
    assert '"legend_edgecolor": "#d0d0d0"' in source
    assert '"annotation_loc": "lower left"' in source
    assert '"annotation_bbox": (0.015, 0.035)' in source
    assert 'loc=plot_cfg["annotation_loc"]' in source


def test_eli_diagnostics_cache_controls_are_explicit():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    assert 'derivation_mode = "auto"' in source
    assert 'ELI_CACHE_MODE = derivation_mode' in source
    assert "eli_tools.ensure_eli_inputs(" in source
    assert 'obs_files={"Nino3.4": [NINO34_OBS_FILE]}' in source
    assert '"Nino3.4": required_nino34_model_files[model]' in source
    # NMME comes only from the cross-source method; the old all-available
    # NMME benchmark section was removed.
    assert "NMME_ELI_TIMESERIES_FILES" not in source


def test_eli_diagnostics_defines_figure_filename_before_first_plot():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    definition = 'def figure_filename(*parts, ext="png"):'
    first_use = 'figpath = FIGURE_OUTDIR / figure_filename('
    assert source.count(definition) == 1
    assert source.index(definition) < source.index(first_use)


def test_eli_nino34_seasonal_observations_avoid_short_dask_chunks():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    assert (
        'nino34_raw = open_tracked_dataset(NINO34_OBS_FILE, chunks=None)["sst"].load()'
        in source
    )
    assert '.rolling(time=window, center=True, min_periods=window)' in source


def test_eli_nino34_figures_do_not_draw_top_explanatory_note():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    assert '"anomaly_note"' not in source
    assert '"anomaly_note_y"' not in source
    assert '"anomaly_note_font_scale"' not in source
    assert '"figure_title_y": 0.985' in source


def test_eli_nino34_figures_use_one_bottom_figure_legend():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    assert '"legend_loc": "lower center"' in source
    assert '"legend_bbox": (0.5, 0.015)' in source
    assert '"legend_ncol": 3' in source
    assert 'legend_handles = [\n        line_eli,\n        line_nino34,' in source
    assert 'fig.legend(\n        handles=legend_handles,' in source
    assert 'ax_eli.legend(' not in source
    assert '"layout_rect": [0.035, 0.065, 0.965, 0.94]' in source


def test_drift_reference_lines_distinguish_eli_and_nino34_sources():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    assert '"eli_obs_color": "tab:green"' in source
    assert '"eli_obs_linestyle": "--"' in source
    assert '"nino34_obs_color": "tab:red"' in source
    assert '"nino34_obs_linestyle": ":"' in source
    assert 'color=diagnostic["obs_color"]' in source
    assert 'linestyle=diagnostic["obs_linestyle"]' in source
    assert 'color=plot_cfg["obs_color"]' not in source


def test_drift_figure_uses_two_row_bottom_legend_without_header_rules():
    notebook = json.loads(ELI_DIAGNOSTICS_NOTEBOOK.read_text())
    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )

    assert '"subplot_adjust": {"top": 0.85, "bottom": 0.19' in source
    assert '"legend_bbox": (0.50, 0.012)' in source
    assert '"legend_ncol": 4' in source
    assert 'legend_nrow = (len(legend_elements) + legend_ncol - 1) // legend_ncol' in source
    assert 'bbox_to_anchor=plot_cfg["legend_bbox"]' in source
    assert 'col_line = plt.Line2D(' not in source
    assert 'fig.add_artist(col_line)' not in source


def _hindcast(years, missing=None):
    leads = [1, 2]
    values = np.arange(len(years) * 2 * 2, dtype=float).reshape(len(years), 2, 2)
    data = xr.DataArray(
        values,
        dims=("Y", "L", "M"),
        coords={"Y": years, "L": leads, "M": [0, 1]},
    )
    if missing is not None:
        data.loc[missing] = np.nan
    time = xr.DataArray(
        [[cftime.DatetimeNoLeap(year, lead, 15) for lead in leads] for year in years],
        dims=("Y", "L"),
        coords={"Y": years, "L": leads},
    )
    return data, time


def test_initialization_years_supports_numeric_and_tagged_coordinates():
    np.testing.assert_array_equal(eli_diagnostics.initialization_years([1980, 1981]), [1980, 1981])
    np.testing.assert_array_equal(
        eli_diagnostics.initialization_years(["1980050100", "1981050100"]), [1980, 1981]
    )


def test_observation_alignment_supports_numpy_and_cftime_dates():
    observation = xr.DataArray(
        [1.0, 2.0],
        dims="time",
        coords={"time": pd.to_datetime(["2000-01-01", "2000-02-01"])},
    )

    result = eli_diagnostics.observations_for_times(
        observation,
        [cftime.DatetimeNoLeap(2000, 2, 15), cftime.DatetimeNoLeap(2000, 1, 15)],
    )

    np.testing.assert_array_equal(result, [2.0, 1.0])


def test_common_target_years_are_intersected_per_lead():
    first, first_time = _hindcast([2000, 2001, 2002, 2003])
    second, second_time = _hindcast(
        [2000, 2001, 2002, 2003], missing={"Y": 2001, "L": 1}
    )
    observation = xr.DataArray(
        np.arange(8, dtype=float),
        dims="time",
        coords={
            "time": [
                cftime.DatetimeNoLeap(year, month, 15)
                for year in [2000, 2001, 2002, 2003]
                for month in [1, 2]
            ]
        },
    )

    cohorts = eli_diagnostics.common_target_years_by_lead(
        {"first": {5: first}, "second": {5: second}},
        {"first": {5: first_time}, "second": {5: second_time}},
        observation,
        5,
    )

    assert cohorts == {1: [2000, 2002, 2003], 2: [2000, 2001, 2002, 2003]}


def test_model_hindcasts_can_remain_dask_backed(tmp_path):
    values, valid_time = _hindcast([2000, 2001, 2002, 2003])
    path = tmp_path / "model_05_2_2.nc"
    xr.Dataset({"eli": values, "time": valid_time}).to_netcdf(path)
    spec = eli_diagnostics.ELIModelSpec(
        key="model",
        label="Model",
        root=tmp_path,
        filename_template="model_{init_month:02d}_{nens}_{nlead}.nc",
        ensemble_size=2,
        color="black",
        marker="o",
    )
    tracker = ResourceTracker()

    data, times, _ = eli_diagnostics.load_model_hindcasts(
        {"model": spec},
        [5],
        nlead=2,
        start_year=2000,
        end_year=2003,
        chunks={"Y": -1, "L": 1, "M": -1},
        resource_tracker=tracker,
    )

    assert is_dask_collection(data["model"][5].data)
    assert not is_dask_collection(times["model"][5].data)
    np.testing.assert_array_equal(data["model"][5].compute(), values)
    tracker.close()


def _eli_input_kwargs(tmp_path, **overrides):
    obs = tmp_path / "observations" / "sst_index" / "timeseries"
    kwargs = dict(
        mode="auto",
        diag_root=tmp_path,
        obs_files={"ELI": [obs / "HadISST2_sst_ELI_seas.nc"]},
        model_files={
            "CESM-SMYLE": {"ELI": [tmp_path / "CESM-SMYLE" / "smyle_eli.nc"]},
            "JRA55_FOSIRL": {"ELI": [tmp_path / "JRA55_FOSIRL" / "fosirl_eli.nc"]},
        },
        ensemble_sizes={"CESM-SMYLE": 20, "JRA55_FOSIRL": 10},
        init_months=[5, 11],
        year_start=1980,
        year_end=2018,
        nlead=24,
        climatology_years=(1981, 2010),
    )
    kwargs.update(overrides)
    return kwargs


def _all_paths(kwargs):
    yield from (p for files in kwargs["obs_files"].values() for p in files)
    for by_index in kwargs["model_files"].values():
        yield from (p for files in by_index.values() for p in files)


def test_ensure_eli_inputs_builds_only_missing_sources(tmp_path):
    kwargs = _eli_input_kwargs(tmp_path)
    smyle_file = kwargs["model_files"]["CESM-SMYLE"]["ELI"][0]
    smyle_file.parent.mkdir(parents=True)
    smyle_file.touch()
    calls = []

    def runner(command, check):
        calls.append(command)
        for path in _all_paths(kwargs):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    commands = eli_diagnostics.ensure_eli_inputs(runner=runner, **kwargs)

    assert calls == commands and len(commands) == 2
    obs_cmd, native_cmd = commands
    assert obs_cmd[1] == str(eli_diagnostics.SST_INDEX_SCRIPT)
    assert obs_cmd[obs_cmd.index("--sources") + 1] == "obs"
    assert obs_cmd[obs_cmd.index("--obs-outdir") + 1] == str(
        kwargs["obs_files"]["ELI"][0].parent
    )
    assert native_cmd[1] == str(eli_diagnostics.NATIVE_ELI_SCRIPT)
    assert native_cmd[native_cmd.index("--cases") + 1] == "JRA55_FOSIRL"
    assert "--force" not in obs_cmd + native_cmd


def test_ensure_eli_inputs_rebuilds_outdated_sst_preparation(tmp_path):
    from esp_lab.utils.sst_utils import SST_PREPROCESSING_VERSION

    kwargs = _eli_input_kwargs(tmp_path)
    for path in _all_paths(kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(attrs={"sst_preprocessing_version": SST_PREPROCESSING_VERSION - 1}).to_netcdf(path)
    smyle_file = kwargs["model_files"]["CESM-SMYLE"]["ELI"][0]
    xr.Dataset(attrs={"sst_preprocessing_version": SST_PREPROCESSING_VERSION}).to_netcdf(smyle_file)

    commands = eli_diagnostics.ensure_eli_inputs(runner=lambda *a, **k: None, **kwargs)

    # The outdated HadISST2 file is rebuilt; the current CESM-SMYLE file and the
    # native E3SM ELI (ocean-only MPAS SST, no land mask) are kept.
    assert len(commands) == 1
    assert commands[0][commands[0].index("--sources") + 1] == "obs"


def test_ensure_eli_inputs_smyle_and_nino34_commands(tmp_path):
    kwargs = _eli_input_kwargs(
        tmp_path,
        mode="rebuild",
        obs_files={"Nino3.4": [tmp_path / "obs" / "HadISST2_sst_Nino3.4SST_mon.nc"]},
        model_files={
            "CESM-SMYLE": {"ELI": [tmp_path / "s_eli.nc"], "Nino3.4": [tmp_path / "s_n34.nc"]},
            "JRA55_FOSIRL": {"ELI": [tmp_path / "f_eli.nc"], "Nino3.4": [tmp_path / "f_n34.nc"]},
        },
    )
    for path in _all_paths(kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    commands = eli_diagnostics.ensure_eli_inputs(runner=lambda *a, **k: None, **kwargs)

    by_source = {
        cmd[cmd.index("--sources") + 1] if "--sources" in cmd else "native": cmd
        for cmd in commands
    }
    assert set(by_source) == {"obs", "smyle", "e3sm", "native"}
    assert all("--force" in cmd for cmd in commands)
    smyle = by_source["smyle"]
    assert smyle[smyle.index("--regions") + 1: smyle.index("--regions") + 3] == ["ELI", "Nino3.4"]
    assert smyle[smyle.index("--smyle-benchmark-dir") + 1] == str(eli_diagnostics.SMYLE_BENCHMARK_DIR)
    assert smyle[smyle.index("--smyle-outdir") + 1] == str(tmp_path / "CESM-SMYLE")
    e3sm = by_source["e3sm"]
    # Native ELI goes to the native processor; the regridded run only does Niño3.4.
    assert e3sm[e3sm.index("--regions") + 1: e3sm.index("--outdir")] == ["Nino3.4"]
    assert e3sm[e3sm.index("--e3sm-field") + 1] == "TS"
    assert e3sm[e3sm.index("--e3sm-case-prefix") + 1] == eli_diagnostics.E3SM_CASE_PREFIXES["JRA55_FOSIRL"]


def test_ensure_eli_inputs_require_mode_never_builds(tmp_path):
    kwargs = _eli_input_kwargs(tmp_path, mode="require")

    def runner(*args, **kwargs):
        raise AssertionError("require mode must not run a processor")

    with pytest.raises(FileNotFoundError, match="HadISST2_sst_ELI_seas.nc"):
        eli_diagnostics.ensure_eli_inputs(runner=runner, **kwargs)


# ------------------------------------------------------------------------
# eli notebook resources
# ------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parents[1]


def _source(name):
    notebook = json.loads((REPO_ROOT / "jupyter" / name).read_text())
    return "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])


def test_eli_notebooks_use_explicit_bounded_dask_settings():
    for name in (
        "4a_eli_skill_ts.ipynb",
        "4b_eli_diagnostics.ipynb",
        "4c_eli_telecon.ipynb",
    ):
        source = _source(name)
        assert '"workers": 4' in source
        assert '"cores": 1' in source
        assert '"memory_limit": "4GB"' in source
        assert 'os.environ.get("CLUSTER_TYPE", "local")' in source
        assert '"workers": 12' not in source
        assert "restart_notebook_cluster(" in source
        assert "close_notebook_resources(globals())" in source


def test_teleconnection_notebook_skips_cluster_for_exact_cache_hit():
    source = _source("4c_eli_telecon.ipynb")

    assert "telecon.teleconnection_cache_path(CONFIG, inventory)" in source
    assert 'CONFIG["cache"]["mode"] != "require"' in source
    assert 'CONFIG["cache"]["mode"] == "rebuild"' in source
    assert "not expected_cache.is_file()" in source
    assert "if needs_distributed_compute else (None, None)" in source
    assert "metrics_ds.load()" in source
    assert source.index("metrics_ds.load()") < source.index(
        'print("Closed teleconnection Dask resources after cache preparation.")'
    )
