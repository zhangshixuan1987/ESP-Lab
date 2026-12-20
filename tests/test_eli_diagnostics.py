import json
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.base import is_dask_collection

from esp_lab import eli_diagnostics
from esp_lab.diagnostics.native_eli import (
    build_eli_mesh_subsets,
    build_native_eli_datasets,
    eli_from_sst_on_union,
    load_mpas_mesh_geometry,
    native_eli_output_is_current,
    process_native_eli_case,
    read_surface_sst_on_cells,
    weighted_mean_skipna_1d,
)
from esp_lab.utils.resource_utils import ResourceTracker
from scripts.run_process_native_eli import KNOWN_CASES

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
    assert 'label="HadISST1.1"' in source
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
        obs_files={"ELI": [obs / "HadISST1.1_sst_ELI_seas.nc"]},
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
        eli_grid="native",
        e3sm_field="TS",
        e3sm_case_prefixes={
            "JRA55_FOSIRL": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_JRA55_FOSIRL",
            "Reanalysis": "WCYCL20TR_ne30pg2_r05_IcoswISC30E3r5_BruteForce",
        },
        smyle_benchmark_dir=tmp_path / "smyle_benchmark",
        raw_model_root=None,
        workers=4,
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

    # The outdated HadISST1.1 file is rebuilt; the current CESM-SMYLE file and the
    # native E3SM ELI (ocean-only MPAS SST, no land mask) are kept.
    assert len(commands) == 1
    assert commands[0][commands[0].index("--sources") + 1] == "obs"


def test_ensure_eli_inputs_rebuilds_indices_built_with_another_climatology(tmp_path):
    from esp_lab.utils.sst_utils import SST_PREPROCESSING_VERSION

    kwargs = _eli_input_kwargs(tmp_path)
    current = {"sst_preprocessing_version": SST_PREPROCESSING_VERSION}
    for path in _all_paths(kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(attrs=current).to_netcdf(path)  # no recorded climatology: the default
    assert eli_diagnostics.ensure_eli_inputs(runner=lambda *a, **k: None, **kwargs) == []

    commands = eli_diagnostics.ensure_eli_inputs(
        runner=lambda *a, **k: None, **{**kwargs, "climatology_years": (1991, 2020)}
    )
    assert commands and commands[0][commands[0].index("--sources") + 1] == "obs"


def test_ensure_eli_inputs_smyle_and_nino34_commands(tmp_path):
    kwargs = _eli_input_kwargs(
        tmp_path,
        mode="rebuild",
        obs_files={"Nino3.4": [tmp_path / "obs" / "HadISST1.1_sst_Nino3.4SST_mon.nc"]},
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
    assert smyle[smyle.index("--smyle-benchmark-dir") + 1] == str(kwargs["smyle_benchmark_dir"])
    assert smyle[smyle.index("--smyle-outdir") + 1] == str(tmp_path / "CESM-SMYLE")
    e3sm = by_source["e3sm"]
    # Native ELI goes to the native processor; the regridded run only does Niño3.4.
    assert e3sm[e3sm.index("--regions") + 1: e3sm.index("--outdir")] == ["Nino3.4"]
    assert e3sm[e3sm.index("--e3sm-field") + 1] == "TS"
    assert e3sm[e3sm.index("--e3sm-case-prefix") + 1] == kwargs["e3sm_case_prefixes"]["JRA55_FOSIRL"]


def test_ensure_eli_inputs_require_mode_never_builds(tmp_path):
    kwargs = _eli_input_kwargs(tmp_path, mode="require")

    def runner(*args, **kwargs):
        raise AssertionError("require mode must not run a processor")

    with pytest.raises(FileNotFoundError, match="HadISST1.1_sst_ELI_seas.nc"):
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


def test_teleconnection_notebook_skips_cluster_when_saved_results_are_current():
    source = _source("4c_eli_telecon.ipynb")

    assert "telecon.stale_teleconnection_systems(CONFIG, inventory)" in source
    assert 'CONFIG["cache"]["mode"] != "require"' in source
    assert "bool(systems_to_compute)" in source
    assert "if needs_distributed_compute else (None, None)" in source
    assert "metrics_ds.load()" in source
    assert source.index("metrics_ds.load()") < source.index(
        'print("Closed teleconnection Dask resources after cache preparation.")'
    )


# ------------------------------------------------------------------------
# Unit tests for native MPAS-Ocean ELI calculation and workflows
# ------------------------------------------------------------------------
def test_4denvarocn_cli_preset_does_not_override_requested_end_year():
    assert "year_end" not in KNOWN_CASES["4DEnVarOcn"]


def _create_mock_mesh_file(path: Path, ncells: int = 100) -> Path:
    """Create a minimal mock MPAS mesh NetCDF file."""
    # Place some cells in equatorial Pacific (lat ~ 0, lon ~ 180 = pi rad)
    # and some in extra-tropical regions
    lat = np.linspace(-10.0, 10.0, ncells) * np.pi / 180.0
    lon = np.linspace(110.0, 300.0, ncells) * np.pi / 180.0
    area = np.full(ncells, 1.0e8, dtype=np.float64)

    ds = xr.Dataset(
        {
            "latCell": ("nCells", lat),
            "lonCell": ("nCells", lon),
            "areaCell": ("nCells", area),
        }
    )
    ds.to_netcdf(path)
    return path


def test_load_mpas_mesh_geometry(tmp_path):
    mesh_path = _create_mock_mesh_file(tmp_path / "mock_mesh.nc", ncells=20)
    lat, lon, area = load_mpas_mesh_geometry(mesh_path)

    assert lat.shape == (20,)
    assert lon.shape == (20,)
    assert area.shape == (20,)
    assert np.all(area > 0)
    assert np.all(lon >= 0) and np.all(lon < 360)


def test_build_eli_mesh_subsets(tmp_path):
    mesh_path = _create_mock_mesh_file(tmp_path / "mock_mesh.nc", ncells=50)
    lat, lon, area = load_mpas_mesh_geometry(mesh_path)

    (
        idx_union,
        eq_on_union,
        tropics_on_union,
        lon_eq,
        area_eq,
        area_tr,
    ) = build_eli_mesh_subsets(lat, lon, area)

    assert len(idx_union) > 0
    assert len(lon_eq) > 0
    assert len(area_eq) == len(lon_eq)
    assert len(area_tr) > 0
    assert np.all(lon_eq >= 120.0) and np.all(lon_eq <= 290.0)


def test_weighted_mean_skipna_1d():
    vals = np.array([20.0, 30.0, np.nan, 40.0])
    weights = np.array([1.0, 2.0, 5.0, 1.0])
    # Mean: (20*1 + 30*2 + 40*1) / (1 + 2 + 1) = (20 + 60 + 40) / 4 = 120 / 4 = 30.0
    result = weighted_mean_skipna_1d(vals, weights)
    assert np.isclose(result, 30.0)

    # All NaN returns NaN
    assert np.isnan(weighted_mean_skipna_1d(np.array([np.nan, np.nan]), np.array([1.0, 2.0])))


def test_eli_from_sst_on_union():
    # Construct a small union of 4 cells:
    # Cell 0: in tropics & in eq Pacific
    # Cell 1: in tropics & in eq Pacific
    # Cell 2: in tropics outside eq Pacific
    # Cell 3: in tropics outside eq Pacific
    eq_on_union = np.array([True, True, False, False])
    tropics_on_union = np.array([True, True, True, True])
    lon_eq = np.array([150.0, 200.0], dtype=np.float32)
    area_eq = np.array([1.0, 1.0], dtype=np.float64)
    area_tr = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    # Tc = mean(sst_tr) = (25 + 30 + 20 + 25) / 4 = 25.0
    # In eq region: cell 0 has 25.0 (not > Tc), cell 1 has 30.0 (> Tc)
    # So warm cell is cell 1 only! Centroid = lon_eq[1] = 200.0
    sst = np.array([25.0, 30.0, 20.0, 25.0], dtype=np.float32)
    eli = eli_from_sst_on_union(sst, eq_on_union, tropics_on_union, lon_eq, area_eq, area_tr)
    assert np.isclose(eli, 200.0)


def test_read_surface_sst_on_cells(tmp_path):
    sst_file = tmp_path / "sample.mpaso.nc"
    ncells = 10
    # Create 3D dataset (Time, nVertLevels, nCells) in degC
    time = [0]
    levels = [0, 1, 2]
    sst_vals = np.full((1, 3, ncells), 27.0, dtype=np.float32)
    sst_vals[0, 0, 3] = -999.0  # unphysical value to be masked

    ds = xr.Dataset(
        {
            "timeMonthly_avg_activeTracers_temperature": (
                ("Time", "nVertLevels", "nCells"),
                sst_vals,
                {"units": "degC"},
            )
        }
    )
    ds.to_netcdf(sst_file)

    idx_union = np.array([0, 1, 2, 3])
    result = read_surface_sst_on_cells(sst_file, idx_union)
    assert result.shape == (4,)
    assert np.isclose(result[0], 27.0, atol=0.01)
    assert np.isnan(result[3])  # Unphysical value masked to NaN


def test_build_native_eli_datasets():
    lead_years = [1980, 1981]
    members = ["EN00", "EN01"]
    nlead = 6
    seasonal_leads = np.array([1, 4])  # 0-indexed center indices
    eli_mon = np.ones((2, nlead, 2), dtype=np.float32) * 180.0
    eli_seas = np.ones((2, len(seasonal_leads), 2), dtype=np.float32) * 180.0

    attrs = {"case_prefix": "TEST_CASE", "test_attr": 42}
    ds_mon, ds_seas = build_native_eli_datasets(
        eli_mon,
        eli_seas,
        lead_years=lead_years,
        init_month=5,
        members=members,
        nlead=nlead,
        seasonal_lead_indices=seasonal_leads,
        attrs_common=attrs,
    )

    assert ds_mon["eli"].shape == (2, 6, 2)
    assert ds_mon.attrs["frequency"] == "monthly"
    assert ds_mon.attrs["test_attr"] == 42
    assert "time" in ds_mon
    assert "member_id" in ds_mon
    assert ds_seas["eli"].shape == (2, 2, 2)
    assert ds_seas.attrs["frequency"] == "seasonal"


def test_native_eli_output_is_current(tmp_path):
    path = tmp_path / "test_eli.nc"
    ds = xr.Dataset({"eli": xr.DataArray([180.0], dims="Y")})
    ds.attrs = {"case_prefix": "CASE_A", "run_nens": 10}
    ds.to_netcdf(path)

    assert native_eli_output_is_current(path, {"case_prefix": "CASE_A", "run_nens": 10})
    assert not native_eli_output_is_current(path, {"case_prefix": "CASE_B", "run_nens": 10})
    assert not native_eli_output_is_current(tmp_path / "non_existent.nc", {"case_prefix": "CASE_A"})


def test_process_native_eli_case_end_to_end(tmp_path):
    # Setup mock mesh
    mesh_path = _create_mock_mesh_file(tmp_path / "mesh.nc", ncells=20)

    # Setup mock raw simulation dir
    sim_dir = tmp_path / "simulations"
    case_prefix = "CASE_MOCK"
    year = 1980
    init_month = 5
    case_name = f"{case_prefix}_{year}{init_month:02d}0100"
    member_dir = sim_dir / case_name / "EN00" / "archive" / "ocn" / "hist"
    member_dir.mkdir(parents=True, exist_ok=True)

    # Create 3 monthly history files
    for month in range(1, 4):
        fpath = member_dir / f"{case_name}.EN00.mpaso.hist.am.timeSeriesStatsMonthly.1980-{month:02d}-01.nc"
        sst = np.full((1, 1, 20), 28.0 + month, dtype=np.float32)
        ds = xr.Dataset(
            {
                "timeMonthly_avg_activeTracers_temperature": (
                    ("Time", "nVertLevels", "nCells"),
                    sst,
                )
            }
        )
        ds.to_netcdf(fpath)

    outdir = tmp_path / "out" / "sst_index" / "timeseries"

    written = process_native_eli_case(
        case_prefix=case_prefix,
        data_dir=sim_dir,
        outdir=outdir,
        mesh_path=mesh_path,
        init_months=[5],
        year_start=1980,
        year_end=1980,
        nlead=3,
        nens=1,
        workers=1,
        force=True,
    )

    assert len(written) == 2
    mon_file, seas_file = written
    assert mon_file.is_file()
    assert seas_file.is_file()

    with xr.open_dataset(mon_file) as ds:
        assert ds["eli"].shape == (1, 3, 1)
        assert ds.attrs["frequency"] == "monthly"
        assert ds.attrs["source_grid"] == "native MPAS-Ocean"


def test_process_native_eli_case_refuses_to_write_when_no_case_directories(tmp_path):
    # A wrong case prefix or data directory finds no cases; the rebuild must fail
    # instead of replacing a good cache with an all-missing file.
    mesh_path = _create_mock_mesh_file(tmp_path / "mesh.nc", ncells=20)
    (tmp_path / "simulations").mkdir()
    outdir = tmp_path / "out" / "sst_index" / "timeseries"

    with pytest.raises(RuntimeError, match="No case directories found"):
        process_native_eli_case(
            case_prefix="CASE_WRONG_PREFIX",
            data_dir=tmp_path / "simulations",
            outdir=outdir,
            mesh_path=mesh_path,
            init_months=[5],
            year_start=1980,
            year_end=1981,
            nlead=3,
            nens=1,
            workers=1,
            force=True,
        )
    assert not any(outdir.glob("*.nc")) if outdir.exists() else True


def test_sparse_start_months_load_own_years_and_skip_uncovered_months(tmp_path):
    # File holds more years than listed; the listed years are selected.
    for month in (2, 5):
        values, valid_time = _hindcast([2000, 2001, 2002, 2003])
        xr.Dataset({"eli": values, "time": valid_time}).to_netcdf(tmp_path / f"m_{month:02d}.nc")
    common = dict(root=tmp_path, filename_template="m_{init_month:02d}.nc", ensemble_size=2,
                  color="black", marker="o", year_start=2000, year_end=2003)
    specs = {
        "sparse": eli_diagnostics.ELIModelSpec(key="sparse", label="S", **common,
                                               init_years_by_month={2: [2000, 2002, 2003], 5: None}),
        "may_only": eli_diagnostics.ELIModelSpec(key="may_only", label="M", **common,
                                                 init_years_by_month={5: None}),
    }

    data, times, _ = eli_diagnostics.load_model_hindcasts(specs, [2, 5], nlead=2, start_year=2000, end_year=2003)

    assert data["sparse"][2].Y.values.tolist() == [2000, 2002, 2003]
    assert sorted(data["may_only"]) == [5]
    observation = xr.DataArray(
        np.arange(8, dtype=float),
        dims="time",
        coords={"time": [cftime.DatetimeNoLeap(y, m, 15) for y in range(2000, 2004) for m in (1, 2)]},
    )
    skill, cohorts = eli_diagnostics.compute_multimodel_skill(data, times, observation, [2, 5])
    assert sorted(skill["sparse"]) == [2, 5] and sorted(skill["may_only"]) == [5]
    assert cohorts[2][1] == [2000, 2002, 2003]

    listed = {**specs["sparse"].init_years_by_month, 2: [2000, 2004]}
    with pytest.raises(ValueError, match=r"missing initialization years \[2004\]"):
        eli_diagnostics.load_model_hindcasts(
            {"sparse": eli_diagnostics.ELIModelSpec(key="sparse", label="S", **common, init_years_by_month=listed)},
            [2], nlead=2, start_year=2000, end_year=2004,
        )


def test_ensure_eli_inputs_passes_sparse_years_and_forces_files_with_other_years(tmp_path):
    reanalysis = tmp_path / "Reanalysis" / "Reanalysis_init02_ELI_y1980-2015.nc"
    kwargs = _eli_input_kwargs(
        tmp_path, init_months=[2, 5], eli_grid="regridded",
        model_files={"Reanalysis": {"ELI": [reanalysis]}, "JRA55_FOSIRL": {"ELI": []}},
        ensemble_sizes={"Reanalysis": 10, "JRA55_FOSIRL": 10},
        init_years={"Reanalysis": {2: [1980, 1982, 2015], 5: None}, "JRA55_FOSIRL": {5: None}},
    )
    for path in _all_paths(kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        xr.Dataset(coords={"Y": [f"{y}020100" for y in (1980, 1985, 2015)]}).to_netcdf(path)  # stale years

    commands = eli_diagnostics.ensure_eli_inputs(runner=lambda command, check: None, **kwargs)

    (command,) = commands
    assert command[command.index("--e3sm-cache-tag") + 1] == "Reanalysis"
    months = command[command.index("--init-months") + 1:command.index("--year-start")]
    assert months == ["2", "5"]
    assert command[command.index("--init-years-by-month") + 1] == "2=1980,1982,2015"
    assert "--force" in command


def test_process_native_eli_case_requires_every_listed_start_year(tmp_path):
    mesh_path = _create_mock_mesh_file(tmp_path / "mesh.nc", ncells=20)
    (tmp_path / "simulations" / "CASE_MOCK_1980020100").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="CASE_MOCK_1985020100"):
        process_native_eli_case(
            case_prefix="CASE_MOCK", data_dir=tmp_path / "simulations",
            outdir=tmp_path / "out", mesh_path=mesh_path, init_months=[2],
            init_years={2: [1980, 1985]}, nlead=3, nens=1, workers=1, force=True,
        )
