import ast
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cftime
import numpy as np
import pytest
import xarray as xr

from esp_lab import data_access_nmme
from esp_lab.utils import sst_utils


def _sst(values, units):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=("lat", "lon"),
        coords={"lat": [-1.0, 1.0], "lon": [120.0, 122.0]},
        attrs={"units": units},
        name="TS",
    )


def test_normalize_sst_respects_celsius_units():
    data = _sst([[20.0, 21.0], [22.0, 23.0]], "degC")
    actual = sst_utils.normalize_sst_to_degc(data)
    xr.testing.assert_allclose(actual, data)
    assert actual.attrs["units"] == "degC"


def test_normalize_sst_converts_kelvin_units():
    data = _sst([[293.15, 294.15], [295.15, 296.15]], "K")
    actual = sst_utils.normalize_sst_to_degc(data)
    np.testing.assert_allclose(actual, [[20.0, 21.0], [22.0, 23.0]])
    assert actual.attrs["units"] == "degC"


def test_normalize_sst_infers_missing_units():
    data = _sst([[293.15, 294.15], [295.15, 296.15]], "")
    actual = sst_utils.normalize_sst_to_degc(data)
    np.testing.assert_allclose(actual, [[20.0, 21.0], [22.0, 23.0]])
    assert actual.attrs["sst_unit_inference"].startswith("sample_mean=")


def test_normalize_sst_infers_missing_units_on_chunked_data():
    data = _sst([[293.15, 294.15], [295.15, 296.15]], "").chunk(
        {"lat": 1, "lon": 1}
    )
    actual = sst_utils.normalize_sst_to_degc(data)
    np.testing.assert_allclose(actual.compute(), [[20.0, 21.0], [22.0, 23.0]])


def test_prepare_sst_masks_nonphysical_values_and_land(tmp_path, monkeypatch):
    data = _sst([[293.15, 999.0], [295.15, 296.15]], "K")

    def fake_land_mask(data, *, lon_name, lat_name):
        return xr.DataArray(
            [[0, 0], [1, 0]],
            dims=(lat_name, lon_name),
            coords={lat_name: data[lat_name], lon_name: data[lon_name]},
            name="sftlf",
        ).astype("int8")

    monkeypatch.setattr(sst_utils, "_natural_earth_land_mask", fake_land_mask)
    path = tmp_path / "fixed" / "sftlf.test.nc"
    actual, land = sst_utils.prepare_sst(
        data,
        land_mask_path=path,
        source="test-source",
    )

    assert path.exists()
    assert bool(land.sel(lat=1.0, lon=120.0))
    assert np.isnan(actual.sel(lat=-1.0, lon=122.0))  # nonphysical
    assert np.isnan(actual.sel(lat=1.0, lon=120.0))  # land
    assert float(actual.sel(lat=-1.0, lon=120.0)) == 20.0


def test_cached_land_mask_is_rebuilt_for_a_different_grid(tmp_path, monkeypatch):
    calls = []

    def fake_land_mask(data, *, lon_name, lat_name):
        calls.append(tuple(float(v) for v in data[lon_name].values))
        return xr.zeros_like(
            data.isel({dim: 0 for dim in data.dims if dim not in {lat_name, lon_name}}),
            dtype="int8",
        ).rename("sftlf")

    monkeypatch.setattr(sst_utils, "_natural_earth_land_mask", fake_land_mask)
    path = tmp_path / "sftlf.test.nc"
    first = _sst([[20.0, 21.0], [22.0, 23.0]], "degC")
    second = first.assign_coords(lon=[121.0, 123.0])

    sst_utils.load_or_create_land_mask(first, path, source="test")
    sst_utils.load_or_create_land_mask(first, path, source="test")
    sst_utils.load_or_create_land_mask(second, path, source="test")

    assert calls == [(120.0, 122.0), (121.0, 123.0)]


# ------------------------------------------------------------------------
# Natural Earth SST land masks keep Western Hemisphere land on both grids
# ------------------------------------------------------------------------


LAT = np.arange(-87.5, 90, 5.0)
GRIDS = {"0..360": np.arange(2.5, 360, 5.0), "-180..180": np.arange(-177.5, 180, 5.0)}


def _lon(grid_lon, east_lon):
    """Express a longitude given in degrees east (0..360) on ``grid_lon``."""
    return east_lon if grid_lon.max() > 180 else (east_lon + 180) % 360 - 180


def _check(land, grid_lon):
    assert bool(land.sel(lat=37.5, lon=_lon(grid_lon, 262.5)))       # Kansas
    assert bool(land.sel(lat=-12.5, lon=_lon(grid_lon, 307.5)))      # Brazil
    assert bool(land.sel(lat=12.5, lon=_lon(grid_lon, 17.5)))        # Sahel
    assert not bool(land.sel(lat=2.5, lon=_lon(grid_lon, 202.5)))    # Pacific
    assert not bool(land.sel(lat=17.5, lon=_lon(grid_lon, 317.5)))   # Atlantic MDR


@pytest.mark.parametrize("name", GRIDS)
def test_sst_land_mask_covers_the_americas(name):
    pytest.importorskip("regionmask")
    lon = GRIDS[name]
    data = xr.DataArray(np.zeros((LAT.size, lon.size)), dims=("lat", "lon"),
                        coords={"lat": LAT, "lon": lon})
    land = sst_utils._natural_earth_land_mask(data, lon_name="lon", lat_name="lat").astype(bool)
    _check(land, lon)


@pytest.mark.parametrize("name", GRIDS)
def test_nmme_ocean_mask_covers_the_americas(name):
    pytest.importorskip("regionmask")
    lon = GRIDS[name]
    data = xr.DataArray(np.zeros((LAT.size, lon.size)), dims=("lat", "lon"),
                        coords={"lat": LAT, "lon": lon})
    land = ~data_access_nmme._natural_earth_ocean_mask(data, "lon", "lat")
    _check(land, lon)


# ------------------------------------------------------------------------
# sst index processing cli
# ------------------------------------------------------------------------
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_process_sst_index.py"
SPEC = importlib.util.spec_from_file_location("run_process_sst_index", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_observed_iod_is_west_anomaly_minus_east_anomaly():
    time = xr.date_range(
        "1980-01-01",
        "2011-12-01",
        freq="MS",
        calendar="noleap",
        use_cftime=True,
    )
    month = np.asarray(time.month)
    year = np.asarray(time.year)

    # Give the two regions different means and seasonal cycles so subtracting
    # absolute SSTs would be detectably different from the expected DMI.
    west = xr.DataArray(
        28.0 + 2.0 * np.sin(2.0 * np.pi * month / 12.0) + 0.1 * (year - 1980),
        dims="time",
        coords={"time": time},
    )
    east = xr.DataArray(
        24.0 + np.cos(2.0 * np.pi * month / 12.0) + 0.04 * (year - 1980),
        dims="time",
        coords={"time": time},
    )

    result = MODULE.derive_indices(
        {"IOD_West": west, "IOD_East": east},
        west["time"],
        1981,
        2010,
        is_model=False,
    )["IOD"]
    expected = MODULE.compute_obs_anom(west, 1981, 2010) - MODULE.compute_obs_anom(
        east,
        1981,
        2010,
    )

    xr.testing.assert_allclose(result, expected)
    clim = result.sel(time=slice("1981-01-01", "2010-12-31"))
    monthly_climatology = clim.groupby("time.month").mean("time")
    assert float(np.abs(monthly_climatology).max()) < 1.0e-12
    assert result.attrs["index_name"] == "DMI"
    assert result.attrs["climatology_start_year"] == 1981
    assert result.attrs["climatology_end_year"] == 2010


def test_derived_model_indices_preserve_missing_final_season():
    years = np.arange(1981, 2011)
    leads = np.arange(1, 9)
    time = xr.DataArray(
        np.asarray(
            [
                [cftime.DatetimeNoLeap(int(year), 1 + 3 * (lead - 1), 15)
                 if 1 + 3 * (lead - 1) <= 12
                 else cftime.DatetimeNoLeap(
                     int(year) + (3 * (lead - 1)) // 12,
                     1 + (3 * (lead - 1)) % 12,
                     15,
                 )
                 for lead in leads]
                for year in years
            ],
            dtype=object,
        ),
        dims=("Y", "L"),
        coords={"Y": years, "L": leads},
    )
    shape = (years.size, leads.size, 2)
    base = np.arange(np.prod(shape), dtype=float).reshape(shape) / 100.0
    base[:, -1, :] = np.nan

    def series(offset):
        return xr.DataArray(
            base + offset,
            dims=("Y", "L", "M"),
            coords={"Y": years, "L": leads, "M": [1, 2]},
        )

    result = MODULE.derive_indices(
        {
            "Nino3.4": series(0.0),
            "Nino12": series(0.5),
            "Nino4": series(-0.5),
            "TropicalMean": series(0.25),
        },
        time,
        1981,
        2010,
        is_model=True,
    )

    for name in ("ONI", "TNI", "RONI"):
        assert result[name].isel(L=-1).isnull().all()
        assert result[name].isel(L=-2).notnull().all()


def test_output_cache_tracks_sst_preprocessing_and_land_mask(tmp_path):
    path = tmp_path / "index.nc"
    dataset = xr.Dataset({"sst": xr.DataArray([1.0], dims="time")})
    MODULE._safe_to_netcdf(dataset, path, sst_land_mask=True, climatology=(1981, 2010))

    assert MODULE._output_is_current(path, SimpleNamespace(sst_land_mask=True, climy0=1981, climy1=2010))
    assert not MODULE._output_is_current(path, SimpleNamespace(sst_land_mask=False, climy0=1981, climy1=2010))


def test_output_cache_tracks_climatology_years(tmp_path):
    path = tmp_path / "index.nc"
    dataset = xr.Dataset({"sst": xr.DataArray([1.0], dims="time")})
    MODULE._safe_to_netcdf(dataset, path, sst_land_mask=True, climatology=(1991, 2020))
    args = SimpleNamespace(sst_land_mask=True, climy0=1991, climy1=2020)
    assert MODULE._output_is_current(path, args)
    assert not MODULE._output_is_current(path, SimpleNamespace(**{**vars(args), "climy0": 1981, "climy1": 2010}))

    # Files written before the climatology was recorded used the default period.
    with xr.open_dataset(path) as stored:
        legacy = stored.load()
    for key in ("climatology_year_start", "climatology_year_end"):
        del legacy.attrs[key]
    legacy.to_netcdf(path)
    assert MODULE._output_is_current(path, SimpleNamespace(**{**vars(args), "climy0": 1981, "climy1": 2010}))
    assert not MODULE._output_is_current(path, args)


def test_output_cache_rejects_all_missing_roni(tmp_path):
    path = tmp_path / "HadISST1.1_sst_RONISST_mon.nc"
    dataset = xr.Dataset(
        {
            "sst": xr.DataArray(
                [[np.nan, np.nan]], dims=("Y", "L")
            ),
            "time": xr.DataArray([[1, 2]], dims=("Y", "L")),
        }
    )
    MODULE._safe_to_netcdf(dataset, path, sst_land_mask=True)

    assert not MODULE._output_is_current(
        path, SimpleNamespace(sst_land_mask=True)
    )


def test_smyle_fixed_mask_is_model_level(tmp_path):
    timeseries, mask = MODULE._smyle_output_paths(tmp_path / "CESM-SMYLE")

    assert timeseries == tmp_path / "CESM-SMYLE" / "sst_index" / "timeseries"
    assert mask == tmp_path / "CESM-SMYLE" / "fixed" / "sftlf.CESM-SMYLE.nc"


def test_output_cache_rejects_invalid_regional_content(tmp_path):
    for name, data in [('nan', [np.nan]), ('inf', [np.inf])]:
        path = tmp_path / f'{name}_AtlMDR.nc'
        MODULE._safe_to_netcdf(
            xr.Dataset({'sst': ('time', data)}), path, sst_land_mask=True
        )
        assert not MODULE._output_is_current(path, SimpleNamespace(sst_land_mask=True))
    path = tmp_path / 'missing_AtlMDR.nc'
    MODULE._safe_to_netcdf(xr.Dataset({'other': ('time', [1.0])}), path, sst_land_mask=True)
    assert not MODULE._output_is_current(path, SimpleNamespace(sst_land_mask=True))


def test_smyle_ensures_only_missing_benchmark_frequency(tmp_path, monkeypatch):
    from unittest.mock import Mock

    root = tmp_path / 'benchmarks'
    root.mkdir()
    (root / 'mon.nc').touch()
    def resolve(field, month, directory, **kwargs):
        assert Path(directory) == root
        path = root / f"{kwargs['freq']}.nc"
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    def process(**kwargs):
        for freq in kwargs['freqs']:
            (root / f'{freq}.nc').touch()
        return 'ok'
    builder = SimpleNamespace(existing_benchmark_issues=Mock(return_value=[]), process_one=Mock(side_effect=process))
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None))
    monkeypatch.setattr(MODULE.importlib.util, 'spec_from_file_location', lambda *a: spec)
    monkeypatch.setattr(MODULE.importlib.util, 'module_from_spec', lambda s: builder)
    monkeypatch.setattr(MODULE.smyle_access, 'benchmark_path', resolve)
    args = SimpleNamespace(smyle_benchmark_dir=root, year_start=1981, year_end=2011,
                           smyle_nens=20, init_months=[5], nlead=24, force=False,
                           smyle_data_dir=tmp_path / 'raw')
    assert MODULE.ensure_smyle_benchmarks(args) == root
    assert builder.process_one.call_args.kwargs['freqs'] == ['seas']
    assert builder.process_one.call_args.kwargs['data_dir'] == str(tmp_path / 'raw')
    MODULE.ensure_smyle_benchmarks(args)
    assert builder.process_one.call_count == 1


def _e3sm_field_args(tmp_path, field="auto"):
    return SimpleNamespace(
        e3sm_field=field,
        e3sm_nens=2,
        init_months=[5],
        year_start=1980,
        year_end=1981,
        e3sm_data_dir=str(tmp_path),
        e3sm_case_prefix="case",
    )


def test_e3sm_field_resolution_prefers_complete_sst(tmp_path, monkeypatch):
    expected = {"1980050100", "1981050100"}

    def available(**kwargs):
        assert kwargs["field"] in {"SST", "TS"}
        return {tag: f"/{kwargs['field']}_{tag}.nc" for tag in expected}

    monkeypatch.setattr(MODULE.data_access, "file_dict", available)
    assert MODULE.resolve_e3sm_field(_e3sm_field_args(tmp_path)) == "SST"


def test_e3sm_field_resolution_falls_back_to_ts(tmp_path, monkeypatch):
    expected = {"1980050100", "1981050100"}

    def available(**kwargs):
        tags = {"1980050100"} if kwargs["field"] == "SST" else expected
        return {tag: f"/{kwargs['field']}_{tag}.nc" for tag in tags}

    monkeypatch.setattr(MODULE.data_access, "file_dict", available)
    assert MODULE.resolve_e3sm_field(_e3sm_field_args(tmp_path)) == "TS"


def test_e3sm_explicit_sst_does_not_silently_fall_back(tmp_path, monkeypatch):
    def available(**kwargs):
        return {} if kwargs["field"] == "SST" else {"1980050100": "/TS.nc"}

    monkeypatch.setattr(MODULE.data_access, "file_dict", available)
    with np.testing.assert_raises(FileNotFoundError):
        MODULE.resolve_e3sm_field(_e3sm_field_args(tmp_path, field="SST"))


def test_e3sm_field_resolution_checks_only_listed_init_years(tmp_path, monkeypatch):
    listed = {"1980020100", "1985020100", "1980050100", "1981050100"}

    def available(**kwargs):
        return {tag: f"/{kwargs['field']}_{tag}.nc" for tag in listed}

    monkeypatch.setattr(MODULE.data_access, "file_dict", available)
    args = _e3sm_field_args(tmp_path)
    args.init_months = [2, 5]
    args.year_end = 1985
    args.e3sm_init_years = {2: [1980, 1985], 5: [1980, 1981]}
    assert MODULE._e3sm_init_years(args) == {2: [1980, 1985], 5: [1980, 1981]}
    assert MODULE.resolve_e3sm_field(args) == "SST"
    del args.e3sm_init_years
    assert MODULE._e3sm_init_years(args)[5] == list(range(1980, 1986))


# ------------------------------------------------------------------------
# Behavioral checks for standalone SST notebook orchestration
# ------------------------------------------------------------------------
NOTEBOOK = Path(__file__).resolve().parents[1] / 'jupyter/3a_sst_skill_ts.ipynb'


def source(index):
    cell = json.loads(NOTEBOOK.read_text())['cells'][index]
    return ''.join(line for line in cell['source'] if not line.startswith('%'))


def cell_with(marker):
    """Source of the one code cell containing ``marker`` (robust to cell moves)."""
    cells = json.loads(NOTEBOOK.read_text())['cells']
    matches = [i for i, cell in enumerate(cells) if marker in ''.join(cell['source'])]
    assert len(matches) == 1, (marker, matches)
    return source(matches[0])


SKILL_PLOT = "# 2. Monthly ALL-init average panels"
TIMESERIES_PLOT = "ax_panel.fill_between(case_datatime_plot,"


def test_seasonal_plot_coordinates_match_display_lead_ticks():
    plotting = cell_with(SKILL_PLOT).split(
        "# 2. Monthly ALL-init average panels", 1
    )[0]

    assert "seasonal_lead_offset = 2" in plotting
    assert "plot_lead = tmp.L - seasonal_lead_offset" in plotting
    assert "plot_lead_smyle = tmp_smyle.L - seasonal_lead_offset" in plotting
    assert "plot_lead_nmme = tmp_nmme.L - seasonal_lead_offset" in plotting
    assert (
        "plot_lead_nmme_spread = "
        "tmp_nmme_spread.L.data - seasonal_lead_offset"
    ) in plotting
    assert "ax.plot(tmp.L," not in plotting
    assert "ax2.plot(tmp.L," not in plotting


def test_main_skill_figure_has_one_observed_reference():
    """PSL is a reference choice, not extra dotted lines on the main figure."""
    plotting = cell_with(SKILL_PLOT)
    assert "vs PSL\")" not in plotting
    settings = cell_with('SST_INDEX_REFERENCE = "HadISST1.1"')
    assert '"PSL"      - NOAA PSL published index files' in settings
    assert 'reference=SST_INDEX_REFERENCE' in cell_with("Skill computation (all cases) against the selected observed reference")


def test_monthly_plot_starts_at_native_lead_one():
    plotting = cell_with(SKILL_PLOT).split(
        "# 2. Monthly ALL-init average panels", 1
    )[1]

    assert "monthly_xticks = np.arange(12) * 2 + 1" in cell_with(SKILL_PLOT)
    assert "monthly_xticks_minor = np.arange(2, 25, 2)" in cell_with(SKILL_PLOT)
    assert "monthly_xlim = [0.5, 24.5]" in cell_with(SKILL_PLOT)
    assert ".L - 1" not in plotting
    assert "ax.plot(tmp.L, tmp.corr" in plotting
    assert "ax2.plot(tmp.L, tmp.rmse" in plotting
    assert "ax.fill_between(tmp_nmme_spread.L.data," in plotting


def test_timeseries_axes_and_lines_use_matching_coordinates():
    plotting = cell_with(TIMESERIES_PLOT)

    assert "a.set_yticks(major_yticks)" in plotting
    assert "a.set_yticks(minor_yticks, minor=True)" in plotting
    assert "a.set_yticks(minor_yticks, minor=False)" not in plotting
    assert "a.plot(obs_djf.time.dt.year, obs_djf" in plotting
    assert "a.plot(psl_djf.time.dt.year, psl_djf" in plotting
    for prefix in ("case", "smyle"):
        assert f"ax_panel.plot({prefix}_datatime_plot," in plotting
        assert f"ax_panel.fill_between({prefix}_datatime_plot," in plotting
    # NMME is scored on its own years, not drawn on the DJF time series.
    assert "nmme_seas" not in plotting


@pytest.mark.parametrize('mode,exists,calls,fails', [
    ('auto', True, 0, False), ('auto', False, 1, False),
    ('require', False, 0, True), ('rebuild', True, 1, False),
])
def test_input_modes(tmp_path, mode, exists, calls, fails):
    paths = {f: tmp_path / f'{f}.nc' for f in ['mon', 'seas']}
    if exists:
        for path in paths.values():
            path.touch()
    def process(args):
        for path in paths.values():
            path.touch()
    processor = SimpleNamespace(process_obs=Mock(side_effect=process))
    ns = dict(requested_upstream_sources={'obs'}, E3SM_CASES={},
              _obs_sst_index_file=lambda freq: paths[freq],
              _sst_index_file_is_current=lambda path: (path.exists(), 'missing'),
              upstream_mode=mode, sst_index_processor=processor,
              _base_sst_index_args=lambda **kw: SimpleNamespace(**kw),
              file_inventory_digest=lambda paths: 'test-digest')
    body = source(5).split('required_sst_index_files = {}', 1)[1]
    body = 'required_sst_index_files = {}' + body
    if fails:
        with pytest.raises(RuntimeError, match='Required SST-index diagnostics'):
            exec(body, ns)
    else:
        exec(body, ns)
    assert processor.process_obs.call_count == calls
    if calls:
        assert processor.process_obs.call_args.args[0].force == (mode == 'rebuild')


@pytest.mark.parametrize('missing', [None, 'smyle_seas_skill_pval', 'smyle_skill_rmse', 'smyle_skill_ref_corr'])
def test_smyle_cache_rejects_missing_consumed_metrics(tmp_path, missing):
    names = {f'{prefix}_{metric}'
             for prefix in ['smyle_skill', 'smyle_seas_skill', 'smyle_skill_ref', 'smyle_seas_skill_ref']
             for metric in ['corr', 'pval', 'rmse', 'sample_count', 'target_year_start', 'target_year_end']}
    if missing:
        names.remove(missing)
    ds = xr.Dataset({name: xr.DataArray(1.) for name in names},
                    coords={'seasonal_L': [3, 6, 9, 12, 15, 18, 21], 'reference': ['HadISST1.1']},
                    attrs=dict(skill_cache_version=5, verification_start=1981, verification_end=2011,
                               climatology_start=1981, climatology_end=2010, region='AtlMDR',
                               input_inventory_identity='test', detrend=1, init_months='5,11'))
    path = tmp_path / 'skill.nc'
    ds.to_netcdf(path)
    node = next(node for node in ast.parse(cell_with("if SMYLE_SKILL_FILE.is_file()")).body
                if isinstance(node, ast.If) and 'SMYLE_SKILL_FILE.is_file()' in ast.unparse(node.test))
    ns = dict(xr=xr, SMYLE_SKILL_FILE=path, smyle_cfg={}, smyle_skill_cache_exists=False,
              SST_SKILL_CACHE_VERSION=5, skill_year0=1981, skill_year1=2011, climy0=1981, climy1=2010,
              cfg=SimpleNamespace(region_name='AtlMDR', init_months=[5, 11]),
              smyle_input_identity='test', WORKFLOW_SETTINGS={'skill': {'detrend': True}},
              psl_sst_index_reference_available=False, SST_INDEX_REFERENCE="HadISST1.1")
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'smyle_cache_cell', 'exec'), ns)
    assert ns['smyle_skill_cache_exists'] == (missing is None)


def test_case_init_month_coverage(capsys):
    """Cases keep only covered months/years; cases covering nothing are dropped."""
    settings = next(
        source(i) for i, cell in enumerate(json.loads(NOTEBOOK.read_text())['cells'])
        if cell['cell_type'] == 'code' and '# Per-case initialization coverage' in ''.join(cell['source'])
    )
    block = settings.split('# Per-case initialization coverage', 1)[1].split('\n# =====', 1)[0]
    init_months = [2, 5, 8, 11]
    ns = dict(
        years=1980, yeare=2018, init_months=init_months, E3SM_REFERENCE_CASE='full',
        init_years={m: list(range(1980, 2019)) for m in init_months},
        E3SM_CASES={
            'full': {'init_years_by_month': {5: None, 11: None}},
            'sparse': {'init_years_by_month': {2: range(1980, 2016, 5), 5: None,
                                               8: range(1980, 2016, 5), 11: None}},
            'short': {'init_years_by_month': {5: range(1980, 1996)}},
            'too-short': {'init_years_by_month': {5: range(1980, 1982)}},
            'all': {},
        },
    )
    exec('#' + block, ns)

    cases = ns['E3SM_CASES']
    assert list(cases) == ['full', 'sparse', 'short', 'all']
    assert list(cases['full']['init_years']) == [5, 11]
    assert cases['sparse']['init_years'][2] == list(range(1980, 2016, 5))
    assert cases['short']['init_years'] == {5: list(range(1980, 1996))}
    assert list(cases['all']['init_years']) == init_months
    assert 'Skipping too-short, month 05' in capsys.readouterr().out

    ns['E3SM_CASES'] = {'full': {'init_years_by_month': {5: None}}}
    with pytest.raises(ValueError, match=r'No E3SM case covers init_months \[2, 8, 11\]'):
        exec('#' + block, ns)


def test_tni_standardizes_forecasts_with_one_sigma_like_observations():
    from esp_lab.diagnostics.sst_index import compute_model_std

    rng = np.random.default_rng(0)
    years, leads = np.arange(1981, 2011), np.arange(1, 5)
    scale = np.array([1.0, 2.0, 0.5, 1.5])  # variance differs by lead (target month)
    anomaly = xr.DataArray(rng.standard_normal((30, 4, 3)) * scale[None, :, None],
                           dims=("Y", "L", "M"), coords={"Y": years, "L": leads})
    time = xr.DataArray([[cftime.DatetimeNoLeap(y, 5 + l, 15) for l in leads] for y in years],
                        dims=("Y", "L"), coords={"Y": years, "L": leads})

    standardized = compute_model_std(anomaly, time, 1981, 2010)
    np.testing.assert_allclose(float(standardized.std(("Y", "L", "M"))), 1.0, rtol=1e-6)
    # Relative amplitudes across leads are kept, as observations keep them across months.
    per_lead = standardized.std(("Y", "M"))
    assert float(per_lead.sel(L=2) / per_lead.sel(L=3)) > 3


def test_output_cache_write_leaves_other_writers_temporary_files_alone(tmp_path):
    path = tmp_path / "index.nc"
    other_writer = tmp_path / "index.nc.tmp"
    other_writer.write_bytes(b"in progress")
    dataset = xr.Dataset({"sst": xr.DataArray([1.0], dims="time")})

    MODULE._safe_to_netcdf(dataset, path, sst_land_mask=True, climatology=(1981, 2010))

    assert other_writer.read_bytes() == b"in progress"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.nc", "index.nc.tmp"]


def test_output_cache_write_failure_removes_its_temporary_file(tmp_path, monkeypatch):
    path = tmp_path / "index.nc"
    dataset = xr.Dataset({"sst": xr.DataArray([1.0], dims="time")})

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(MODULE.os, "replace", fail)
    with pytest.raises(OSError):
        MODULE._safe_to_netcdf(dataset, path, sst_land_mask=True, climatology=(1981, 2010))
    assert list(tmp_path.iterdir()) == []


def test_e3sm_data_dir_default_honors_raw_model_root_override(tmp_path, monkeypatch):
    monkeypatch.setenv("ESP_LAB_RAW_MODEL_ROOT", str(tmp_path / "archive"))
    monkeypatch.setattr(MODULE.sys, "argv", ["run_process_sst_index.py"])

    assert MODULE.parse_args().e3sm_data_dir == str(tmp_path / "archive")


def test_observation_mask_follows_the_configured_output_directory(tmp_path):
    default = MODULE.OBS_DIAG_DIR / "sst_index" / "timeseries"
    assert MODULE._obs_fixed_dir(default) == MODULE.OBS_DIAG_DIR / "fixed"

    trial = tmp_path / "observations" / "sst_index" / "timeseries"
    assert MODULE._obs_fixed_dir(trial) == tmp_path / "observations" / "fixed"
    assert MODULE._obs_fixed_dir(tmp_path / "indices") == tmp_path / "indices" / "fixed"


def test_native_eli_receives_the_explicit_start_years():
    args = SimpleNamespace(
        init_months=[2, 5], year_start=1980, year_end=2018,
        e3sm_init_years={2: [2010, 1995, 2000], 8: [2001]},
    )
    assert MODULE._explicit_init_years(args) == {2: [1995, 2000, 2010]}
    assert MODULE._explicit_init_years(SimpleNamespace(init_months=[5], e3sm_init_years=None)) == {}

    # The native ELI call passes exactly these years.
    source = Path(MODULE.__file__).read_text()
    assert "init_years=_explicit_init_years(args)," in source
