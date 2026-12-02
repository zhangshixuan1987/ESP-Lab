import copy
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from workflows.diagnostics import initial_shock_archive as archive
from workflows.diagnostics import initial_shock_error_archive as error_archive


@pytest.fixture
def archive_inputs(tmp_path, monkeypatch):
    years = [1980, 1981]
    dates = xr.date_range('1980-05-01', periods=36, freq='MS', calendar='noleap', use_cftime=True)
    obs = xr.DataArray(np.broadcast_to(np.arange(36)[:, None, None], (36, 2, 2)).astype(float),
                       dims=('time', 'lat', 'lon'),
                       coords={'time': dates, 'lat': [-30., 30.], 'lon': [0., 180.]})
    tags = [f'{y}050100' for y in years]
    model = xr.concat([obs.isel(time=slice(i*12,i*12+24)).rename(time='L').assign_coords(L=np.arange(1,25))
                       for i in range(2)], dim=xr.IndexVariable('Y',tags)) * 2 + 100
    model = model.expand_dims(M=[0,1]).rename('TREFHT').to_dataset()
    model['time'] = (('Y', 'L'), np.array([dates[:24], dates[12:]], dtype=object))
    model.to_netcdf(tmp_path/'model.nc')
    obs.rename('tas').to_dataset().to_netcdf(tmp_path/'obs.nc')
    paths = [str(tmp_path/'model.nc')]
    monkeypatch.setattr(archive.e3sm_access, 'nested_file_list_by_init', lambda **kw: ([paths], tags))
    monkeypatch.setattr(archive.e3sm_access, 'get_monthly_data', lambda **kw: xr.open_dataset(paths[0]))
    monkeypatch.setattr(archive.obs_access, 'find_obs_file', lambda **kw: str(tmp_path/'obs.nc'))
    monkeypatch.setattr(archive.obs_access, 'get_monthly_data', lambda **kw: xr.open_dataset(tmp_path/'obs.nc'))
    monkeypatch.setattr(archive, '_remap', lambda ds, field, target, settings: ds[field])
    from esp_lab.utils import regrid_utils
    grid = xr.Dataset({'area': (('lat','lon'),np.ones((2,2)))},coords={'lat':obs.lat,'lon':obs.lon})
    monkeypatch.setattr(regrid_utils, 'make_latlon_grid', lambda **kw: grid)
    settings = {'paths':{'s2d_diag_root':str(tmp_path/'out')},
                'run':{'years':years,'init_months':[5],'nlead':24},
                'e3sm':{'nens':2,'data_dir':str(tmp_path),'grid':'grid','ts_split':'2yr','chunks':{},'engine':'netcdf4'},
                'smyle':{'include':False}, 'obs':{'data_dir':str(tmp_path),'chunks':{}},
                'metric':{'start_lead':0,'window_months':24,'block_months':12},
                'cache':{'mode':'auto'}, 'regrid':{'target_dlat':1.,'target_dlon':1.}}
    variable = {'field':'TREFHT','model_variable':'TREFHT','obs_variable':'tas','obs_product':'ERA5',
                'model_scale':1.,'model_offset':0.,'obs_scale':1.,'obs_offset':0.,'units':'degC'}
    cases = {'test':{'case_prefix':'example','cache_tag':'test'}}
    return settings,cases,variable


def test_archive_compute_cache_reuse_and_configuration_change(archive_inputs):
    settings,cases,variable = archive_inputs
    plan = archive.plan_archive_run(settings,cases,variable)
    assert plan[0]['rebuild']
    results = archive.compute_archive_plan(plan,settings,variable)
    np.testing.assert_allclose(results[5].std_ratio,2)
    np.testing.assert_array_equal(results[5].Y,[1980,1981])
    assert 'block_start_time' in results[5].coords
    second = archive.plan_archive_run(settings,cases,variable)
    assert not second[0]['rebuild']
    xr.testing.assert_allclose(archive.compute_archive_plan(second,settings,variable)[5],results[5])
    settings['metric']['block_months']=3
    with pytest.raises(ValueError,match='Configuration changed'):
        archive.compute_archive_plan(second,settings,variable)
    changed = archive.plan_archive_run(settings,cases,variable)[0]
    assert changed['path'] == second[0]['path']
    assert changed['rebuild']


def test_archive_cache_uses_stable_exact_period_filename(archive_inputs):
    settings, cases, variable = archive_inputs

    task = archive.plan_archive_run(settings, cases, variable)[0]

    assert Path(task['path']).name == f"{task['source']}_init05_1980_1981.nc"


def test_cache_identity_fingerprints_functions_not_whole_files(archive_inputs, monkeypatch):
    """Unrelated edits to a source file (plots, other helpers) must not rebuild caches."""
    settings, cases, variable = archive_inputs
    project = Path(archive.__file__).resolve().parents[2]
    read_bytes = Path.read_bytes

    def reject_whole_source_hash(path):
        resolved = path.resolve()
        if resolved.suffix == '.py' and project in resolved.parents:
            raise AssertionError(f'{resolved} was hashed as a whole file')
        return read_bytes(path)

    monkeypatch.setattr(Path, 'read_bytes', reject_whole_source_hash)
    plan = archive.plan_archive_run(settings, cases, variable)
    provenance = json.loads(plan[0]['provenance_json'])
    assert set(provenance['code']) == {'archive_compute'}


def test_partial_case_coverage_uses_own_years_and_pads_comparison(archive_inputs, monkeypatch):
    settings, cases, variable = archive_inputs
    model_path = archive.e3sm_access.nested_file_list_by_init()[0][0][0]
    monkeypatch.setattr(archive.e3sm_access, 'nested_file_list_by_init',
                        lambda **kw: ([[model_path]], kw['init_tags']))
    monkeypatch.setattr(archive.e3sm_access, 'get_monthly_data',
                        lambda **kw: xr.open_dataset(model_path).sel(Y=kw['init_tags']))
    cases = {**cases,
             'partial': {'case_prefix': 'example', 'cache_tag': 'partial',
                         'init_years_by_month': {5: range(1981, 1990)}},
             'november_only': {'case_prefix': 'example', 'cache_tag': 'nov',
                               'init_years_by_month': {11: None}}}

    plan = archive.plan_archive_run(settings, cases, variable)

    assert [(t['case'], t['years']) for t in plan] == [('test', [1980, 1981]), ('partial', [1981])]
    assert Path(plan[1]['path']).name == 'partial_init05_1981_1981.nc'
    combined = archive.compute_archive_plan(plan, settings, variable)[5]
    np.testing.assert_array_equal(combined.Y, [1980, 1981])
    assert combined.std_ratio.sel(case='partial', Y=1980).isnull().all()
    np.testing.assert_allclose(combined.std_ratio.sel(case='partial', Y=1981), 2)
    errors = error_archive.compute_archive_plan(
        error_archive.plan_archive_run(settings, cases, variable), settings, variable)[5]
    assert list(errors.case.values) == ['test', 'partial']


def test_incomplete_archive_stops_before_compute(archive_inputs,monkeypatch):
    settings,cases,variable=archive_inputs
    monkeypatch.setattr(archive.e3sm_access,'nested_file_list_by_init',lambda **kw: ([],[]))
    with pytest.raises(FileNotFoundError,match='incomplete initializations'):
        archive.plan_archive_run(settings,cases,variable)


@pytest.mark.parametrize(
    ('setting_path', 'value', 'message'),
    [
        (('run', 'years'), [1981, 1980], 'ordered integer endpoint years'),
        (('run', 'init_months'), [5.0], 'integer initialization months'),
        (('run', 'nlead'), 0, 'nlead must be positive'),
        (('metric', 'start_lead'), -1, 'Metric window exceeds forecast length'),
        (('metric', 'block_months'), 0, 'at least two complete blocks'),
    ],
)
def test_invalid_plan_configuration_stops_before_archive_access(
    archive_inputs, monkeypatch, setting_path, value, message,
):
    settings, cases, variable = archive_inputs
    settings[setting_path[0]][setting_path[1]] = value
    monkeypatch.setattr(
        archive.obs_access,
        'find_obs_file',
        lambda **kwargs: pytest.fail('invalid configuration reached archive access'),
    )
    with pytest.raises(ValueError, match=message):
        archive.plan_archive_run(settings, cases, variable)


def test_sources_changing_after_plan_are_rejected(archive_inputs):
    settings,cases,variable=archive_inputs
    plan=archive.plan_archive_run(settings,cases,variable)
    path=Path(plan[0]['model_paths'][0])
    path.touch()
    with pytest.raises(RuntimeError,match='Source files changed'):
        archive.compute_archive_plan(plan,settings,variable)


def _naming(field, domain='global'):
    """The names the component notebooks' settings cell defines for plots."""
    label = archive.DOMAINS[domain]['label']
    glob_ = domain == 'global'
    return dict(DOMAIN=domain, DOMAIN_LABEL=label,
                FIGURE_TAG=field.lower() if glob_ else f'{field.lower()}_{domain}',
                TABLE_TAG=field if glob_ else f'{field}_{domain}',
                FIELD_TITLE=field if glob_ else f'{field} — {label}',
                MEAN_LABEL='global-mean' if glob_ else f'{label} ocean-mean')


def test_notebook_cells_smoke_execution(archive_inputs,tmp_path):
    settings,cases,variable=archive_inputs
    notebook=Path(__file__).parents[1]/'jupyter/6a_atm_shock_ts.ipynb'
    nb=json.loads(notebook.read_text())
    settings['paths']['figure_outdir']=str(tmp_path/'figures')
    settings['dask']={'enabled':False}
    ns={
        'WORKFLOW_SETTINGS': settings,
        'E3SM_CASES': cases,
        'variable': variable,
        'field': 'TREFHT',
        **_naming('TREFHT'),
    }
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code' and i != 3:  # replace only archive configuration
            exec(compile(''.join(cell['source']),f'notebook cell {i}','exec'),ns)
    assert list((tmp_path/'figures').glob('*_seasonal_absolute_normalized_change.png'))
    assert list((tmp_path/'figures').glob('*_seasonal_normalized_change_scatter.png'))
    assert list((tmp_path/'figures').glob('*_monthly_anomaly_member_vs_mean.png'))
    assert list((tmp_path/'figures').glob('*_summary.csv'))
    assert list((tmp_path/'figures').glob('*_seasonal_summary.csv'))


def test_require_reuses_auto_cache(archive_inputs, monkeypatch):
    settings, cases, variable = archive_inputs
    initial = archive.plan_archive_run(settings, cases, variable)
    archive.compute_archive_plan(initial, settings, variable)
    settings['cache']['mode'] = 'require'
    cached = archive.plan_archive_run(settings, cases, variable)
    assert cached[0]['path'] == initial[0]['path']
    assert not cached[0]['rebuild']
    def unexpected_load(**kwargs):
        raise AssertionError('Cache-only run opened raw model data')
    monkeypatch.setattr(archive.e3sm_access, 'get_monthly_data', unexpected_load)
    np.testing.assert_allclose(archive.compute_archive_plan(cached, settings, variable)[5].std_ratio, 2)


def test_force_compute_refreshes_same_cache(archive_inputs, monkeypatch):
    settings, cases, variable = archive_inputs
    initial = archive.plan_archive_run(settings, cases, variable)
    archive.compute_archive_plan(initial, settings, variable)
    original_loader = archive.e3sm_access.get_monthly_data
    calls = []

    def tracked_loader(**kwargs):
        calls.append(kwargs)
        return original_loader(**kwargs)

    monkeypatch.setattr(archive.e3sm_access, 'get_monthly_data', tracked_loader)
    settings['cache']['force_compute'] = True
    forced = archive.plan_archive_run(settings, cases, variable)
    assert forced[0]['rebuild']
    assert forced[0]['path'] == initial[0]['path']
    archive.compute_archive_plan(forced, settings, variable)
    assert len(calls) == 1


def test_force_compute_rejects_require_mode(archive_inputs):
    settings, cases, variable = archive_inputs
    settings['cache'].update(mode='require', force_compute=True)
    with pytest.raises(ValueError, match='force_compute'):
        archive.plan_archive_run(settings, cases, variable)


def test_rmse_mae_archive_cache_and_notebook_smoke(archive_inputs, tmp_path):
    settings, cases, variable = archive_inputs
    settings['paths']['figure_outdir'] = str(tmp_path / 'figures')
    settings['dask'] = {'enabled': False}
    settings['metric']['climatology_years'] = [1980, 1981]
    settings['metric']['monthly_error_min_samples'] = 1
    settings['metric']['seasonal_error_min_samples'] = 1
    plan = error_archive.plan_archive_run(settings, cases, variable)
    result = error_archive.compute_archive_plan(plan, settings, variable)[5]
    expected_rmse = np.sqrt((result.monthly_raw_error ** 2).mean('lead_month'))
    expected_mae = abs(result.monthly_raw_error).mean('lead_month')
    expected_nrmse = np.sqrt((result.monthly_standardized_error ** 2).mean('lead_month'))
    expected_nmae = abs(result.monthly_standardized_error).mean('lead_month')
    xr.testing.assert_allclose(result.rmse, expected_rmse)
    xr.testing.assert_allclose(result.mae, expected_mae)
    xr.testing.assert_allclose(result.normalized_rmse, expected_nrmse)
    xr.testing.assert_allclose(result.normalized_mae, expected_nmae)
    assert result.seasonal_normalized_rmse.dims == ('case', 'Y', 'lead_year', 'season')
    second = error_archive.plan_archive_run(settings, cases, variable)
    assert not second[0]['rebuild'] and not second[0]['error_rebuild']
    xr.testing.assert_allclose(error_archive.compute_archive_plan(second, settings, variable)[5], result)

    notebook = Path(__file__).parents[1] / 'jupyter/6b_atm_shock_index.ipynb'
    nb = json.loads(notebook.read_text())
    ns = {'WORKFLOW_SETTINGS': settings, 'E3SM_CASES': cases, 'variable': variable,
          'field': 'TREFHT', **_naming('TREFHT'),
          'ERROR_HEATMAP_LEVELS': np.arange(0., 2.0 + .2, .2),
          'PLOT_SEASONAL_ERROR_HEATMAPS': True}
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code' and i != 3:
            exec(compile(''.join(cell['source']), f'notebook cell {i}', 'exec'), ns)
    assert list((tmp_path / 'figures').glob('*_monthly_normalized_rmse.png'))
    assert list((tmp_path / 'figures').glob('*_seasonal_normalized_rmse.png'))
    assert list((tmp_path / 'figures').glob('*_monthly_rmse_mae_summary.csv'))
    assert list((tmp_path / 'figures').glob('*_seasonal_rmse_mae_summary.csv'))


def test_rmse_mae_force_compute_refreshes_same_cache(archive_inputs):
    settings, cases, variable = archive_inputs
    initial = error_archive.plan_archive_run(settings, cases, variable)
    error_archive.compute_archive_plan(initial, settings, variable)
    settings['cache']['force_compute'] = True
    forced = error_archive.plan_archive_run(settings, cases, variable)
    assert forced[0]['error_rebuild']
    assert forced[0]['error_path'] == initial[0]['error_path']


def test_rmse_threshold_change_reuses_6a_cache_and_rebuilds_only_6b(archive_inputs):
    settings, cases, variable = archive_inputs
    initial = error_archive.plan_archive_run(settings, cases, variable)
    error_archive.compute_archive_plan(initial, settings, variable)

    settings['metric']['monthly_error_min_samples'] = 12
    changed = error_archive.plan_archive_run(settings, cases, variable)

    assert not changed[0]['rebuild']
    assert changed[0]['path'] == initial[0]['path']
    assert changed[0]['error_rebuild']
    # Fixed name: the stale 6b cache is rebuilt in place, not written to a new file.
    assert changed[0]['error_path'] == initial[0]['error_path']


def test_domain_area_keeps_only_cells_inside_the_domain():
    lat = np.array([-70., -10., 10., 70.])
    lon = np.array([0., 90., 180., 270.])
    area = xr.DataArray(np.ones((lat.size, lon.size)), dims=('lat', 'lon'), coords={'lat': lat, 'lon': lon})
    np.testing.assert_array_equal(archive.domain_area(area, archive.DOMAINS['global']), area)
    cap = dict(archive.DOMAINS['arctic'], mask=None)   # cap only, without the land mask
    kept = archive.domain_area(area, cap)
    assert float(kept.sel(lat=70.).sum()) == 4 and float(kept.sel(lat=[-70., -10., 10.]).sum()) == 0


def test_component_and_domain_name_the_cache(archive_inputs):
    settings, cases, variable = archive_inputs
    plain = archive.plan_archive_run(settings, cases, variable)[0]['path']
    settings = dict(settings, domain='arctic', e3sm=dict(settings['e3sm'], realm='ice'))
    ice = archive.plan_archive_run(settings, cases, variable)[0]['path']
    assert '/atm/' in plain and Path(plain).stem.count('_arctic') == 0
    assert '/ice/' in ice and Path(ice).stem.endswith('_arctic')


@pytest.mark.parametrize('name', ['6a_ice_shock_ts', '6b_ice_shock_index'])
def test_sea_ice_notebooks_score_polar_cap_ice_area(name):
    source = '\n'.join(''.join(c['source']) for c in json.loads(
        (Path(__file__).parents[1] / f'jupyter/{name}.ipynb').read_text())['cells'])
    assert "field = 'SIC'" in source and "REALM = 'ice'" in source
    assert "DOMAIN = 'arctic'" in source and "'include': False" in source
    assert "model_variable='timeMonthly_avg_iceAreaCell'" in source
    assert "'domain': DOMAIN" in source and "'realm': REALM" in source


def test_common_valid_cells_matches_when_every_cell_is_valid(archive_inputs):
    """The shared-cell option is consumed by the archive and changes nothing on full coverage."""
    settings, cases, variable = archive_inputs
    plain = archive.compute_archive_plan(archive.plan_archive_run(settings, cases, variable), settings, variable)
    shared = copy.deepcopy(settings)
    shared['metric']['common_valid_cells'] = True
    shared['cache']['mode'] = 'rebuild'
    result = archive.compute_archive_plan(archive.plan_archive_run(shared, cases, variable), shared, variable)
    for month in plain:
        xr.testing.assert_allclose(result[month]['model_index'], plain[month]['model_index'])


@pytest.mark.parametrize('name', ['6a_atm_shock_ts', '6b_atm_shock_index', '6a_ice_shock_ts', '6b_ice_shock_index'])
def test_component_notebooks_define_real_title_labels(name):
    """MEAN_LABEL must be text, not a leftover placeholder."""
    source = '\n'.join(''.join(c['source']) for c in json.loads(
        (Path(__file__).parents[1] / f'jupyter/{name}.ipynb').read_text())['cells'])
    line = next(l for l in source.splitlines() if l.startswith('MEAN_LABEL ='))
    assert '{MEAN_LABEL}' not in line and "'global-mean'" in line


@pytest.mark.parametrize('name', ['6a_ocn_shock_ts', '6b_ocn_shock_index'])
def test_ocean_notebooks_score_the_global_ocean(name):
    source = '\n'.join(''.join(c['source']) for c in json.loads(
        (Path(__file__).parents[1] / f'jupyter/{name}.ipynb').read_text())['cells'])
    assert "field = 'SST'" in source and "REALM = 'ocn'" in source and "DOMAIN = 'global_ocean'" in source
    assert "'include': field in SMYLE_FIELDS" in source and "SMYLE_FIELDS = {'SST'}" in source
    assert "model_transform='mpas_ohc_to_jm2'" in source and "smyle_variable='TS'" in source
    assert "smyle_transform='ts_to_sst_freezing'" in source
    assert "'common_valid_cells': True" in source
    line = next(l for l in source.splitlines() if l.startswith('MEAN_LABEL ='))
    assert line == "MEAN_LABEL = 'global-ocean-mean'"


def test_model_transform_names_resolve():
    assert set(archive.MODEL_TRANSFORMS) == {'mpas_ohc_to_jm2', 'ts_to_sst_freezing'}
    assert all(callable(fn) for fn in archive.MODEL_TRANSFORMS.values())



def test_ts_to_sst_caps_ice_surface_temperatures_at_freezing():
    ts = xr.DataArray([230.0, 271.0, 271.35, 290.0, np.nan])
    sst = archive.MODEL_TRANSFORMS['ts_to_sst_freezing'](ts)
    np.testing.assert_allclose(sst.values[:4], [271.35, 271.35, 271.35, 290.0])
    assert np.isnan(sst.values[4])
