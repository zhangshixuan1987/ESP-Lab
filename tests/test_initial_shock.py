import copy
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from esp_lab.diagnostics.initial_shock import (
    align_observation_months,
    compute_initial_shock_index,
    plot_normalized_change,
    plot_std_ratio,
)
from esp_lab.diagnostics.initial_shock_error import (
    compute_initial_shock_error_index,
    plot_error_heatmap,
)
from workflows.diagnostics import (
    initial_shock_archive as archive,
    initial_shock_error_archive as error_archive,
)
from workflows.diagnostics.initial_shock import run_initial_shock


def fields(nmonths=60):
    obs = xr.DataArray(
        np.broadcast_to(np.repeat(np.arange(nmonths // 12), 12)[None, :, None, None], (2, nmonths, 2, 2)).copy().astype(float),
        dims=("Y", "L", "lat", "lon"),
        coords={"Y": [1981, 1986], "L": np.arange(nmonths), "lat": [-30., 30.], "lon": [0., 180.]},
        attrs={"units": "degC"},
    )
    model = xr.concat([obs * 2 + 10, obs * 2 + 20], dim=xr.IndexVariable("M", [0, 1]))
    model.attrs["units"] = "degC"
    return model, obs


def test_ncl_five_annual_samples_and_offset_invariance():
    model, obs = fields()
    result = compute_initial_shock_index(model, obs)
    np.testing.assert_allclose(result.std_ratio, 2)
    np.testing.assert_allclose(result.observation_std, np.std(np.arange(5), ddof=1))
    np.testing.assert_allclose(result.model_index[0], np.arange(5) * 2 + 15)
    assert (result.paired_sample_count == 5).all()
    np.testing.assert_allclose(
        compute_initial_shock_index(
            (model + 100).assign_attrs(units="degC"),
            obs.assign_attrs(units="degC"),
        ).std_ratio,
        2,
    )


def test_ensemble_mean_precedes_std():
    model, obs = fields()
    model.loc[dict(M=0)] = obs
    model.loc[dict(M=1)] = -obs
    assert (compute_initial_shock_index(model, obs).std_ratio == 0).all()


def test_normalized_lead_year_change_uses_observed_climatology():
    model, obs = fields(24)
    obs.loc[dict(Y=1986)] += 2
    model = xr.concat([obs * 2 + 10, obs * 2 + 20], dim=xr.IndexVariable("M", [0, 1]))
    model.attrs["units"] = obs.attrs["units"] = "degC"
    result = compute_initial_shock_index(
        model, obs, window_months=24, climatology_years=(1981, 1986),
    )
    np.testing.assert_allclose(result.observation_climatology_std, np.sqrt(2))
    assert int(result.observation_climatology_sample_count) == 2
    np.testing.assert_allclose(result.model_lead_year_change, 2)
    np.testing.assert_allclose(result.signed_normalized_change, np.sqrt(2))
    np.testing.assert_allclose(result.absolute_normalized_change, np.sqrt(2))
    np.testing.assert_allclose(result.excess_normalized_change, 1 / np.sqrt(2))
    assert result.seasonal_signed_normalized_change.dims == ("Y", "season")
    np.testing.assert_allclose(result.seasonal_observation_climatology_std, np.sqrt(2))
    np.testing.assert_allclose(result.seasonal_model_year_change, 2)
    np.testing.assert_allclose(result.seasonal_observation_year_change, 1)
    np.testing.assert_allclose(result.seasonal_signed_normalized_change, np.sqrt(2))
    np.testing.assert_allclose(result.seasonal_excess_normalized_change, 1 / np.sqrt(2))


def test_seasonal_change_pairs_matching_seasons_not_adjacent_seasons():
    seasonal_cycle = np.repeat([10.0, 20.0, 30.0, 40.0], 3)
    one_forecast = np.concatenate([seasonal_cycle, seasonal_cycle + 1])
    values = np.stack([one_forecast, one_forecast + 2])
    values = np.broadcast_to(values[:, :, None, None], (2, 24, 2, 2)).copy()
    obs = xr.DataArray(
        values, dims=("Y", "L", "lat", "lon"),
        coords={"Y": [1981, 1986], "L": np.arange(24),
                "lat": [-30.0, 30.0], "lon": [0.0, 180.0]},
        attrs={"units": "mm/day"},
    )
    starts = ["1981-05-01", "1986-05-01"]
    times = np.stack([
        np.asarray(xr.date_range(start, periods=24, freq="MS")) for start in starts
    ])
    obs = obs.assign_coords(verification_time=(("Y", "L"), times))
    model = (obs + 2).assign_attrs(units=obs.attrs["units"])

    result = compute_initial_shock_index(
        model, obs, window_months=24, climatology_years=(1981, 1986),
    )

    np.testing.assert_allclose(result.seasonal_model_year_change, 1)
    np.testing.assert_allclose(result.seasonal_observation_year_change, 1)
    np.testing.assert_allclose(result.seasonal_observation_climatology_std, np.sqrt(2))
    np.testing.assert_allclose(result.seasonal_signed_normalized_change, 1 / np.sqrt(2))
    np.testing.assert_allclose(result.seasonal_excess_normalized_change, 0, atol=1e-14)
    np.testing.assert_allclose(result.monthly_observation_climatology_std, np.sqrt(2))
    np.testing.assert_allclose(result.monthly_standardized_error, np.sqrt(2))
    np.testing.assert_allclose(
        result.monthly_model_normalized_anomaly
        - result.monthly_observation_normalized_anomaly,
        result.monthly_standardized_error,
    )
    np.testing.assert_array_equal(
        result.season_label, ["May-Jul", "Aug-Oct", "Nov-Jan", "Feb-Apr"],
    )


def test_shared_reference_monthly_climatology_applies_to_member_mean_and_observation():
    reference_time = xr.date_range("1981-01-01", periods=36, freq="MS")
    reference_values = np.array([
        stamp.month * 10.0 + (stamp.year - 1981) * 2.0 for stamp in reference_time
    ])
    reference_values = np.broadcast_to(
        reference_values[:, None, None], (36, 2, 2)
    ).copy()
    reference = xr.DataArray(
        reference_values, dims=("time", "lat", "lon"),
        coords={"time": reference_time, "lat": [-30.0, 30.0], "lon": [0.0, 180.0]},
        attrs={"units": "mm/day"},
    )
    starts = ["1990-05-01", "1991-05-01"]
    verification_time = np.stack([
        np.asarray(xr.date_range(start, periods=24, freq="MS")) for start in starts
    ])
    observation_values = np.stack([
        np.asarray(xr.DataArray(row, dims="time").dt.month) * 10.0 + 2.0
        for row in verification_time
    ])
    observation_values = np.broadcast_to(
        observation_values[:, :, None, None], (2, 24, 2, 2)
    ).copy()
    observation = xr.DataArray(
        observation_values, dims=("Y", "L", "lat", "lon"),
        coords={"Y": [1990, 1991], "L": np.arange(24),
                "lat": [-30.0, 30.0], "lon": [0.0, 180.0],
                "verification_time": (("Y", "L"), verification_time)},
        attrs={"units": "mm/day"},
    )
    model = xr.concat(
        [observation + 4.0, observation], dim=xr.IndexVariable("M", ["r1", "r2"]),
    ).assign_attrs(units="mm/day")

    result = compute_initial_shock_index(
        model, observation, reference_observation=reference,
        window_months=24, climatology_years=(1981, 1983),
    )

    np.testing.assert_allclose(result.monthly_observation_climatology_std, 2)
    np.testing.assert_allclose(
        result.monthly_observation_normalized_anomaly, 0, atol=1e-14
    )
    np.testing.assert_allclose(
        result.monthly_first_member_normalized_anomaly, 2, atol=1e-14
    )
    np.testing.assert_allclose(result.monthly_model_normalized_anomaly, 1, atol=1e-14)
    assert result.attrs["monthly_anomaly_climatology"] == (
        "shared reference observation by calendar month"
    )
    assert result.attrs["first_ensemble_member"] == "r1"


def test_missing_month_invalidates_whole_annual_block():
    model, obs = fields()
    model.loc[dict(L=2)] = np.nan
    result = compute_initial_shock_index(model, obs)
    assert result.std_ratio.isnull().all()
    assert (result.paired_sample_count == 4).all()
    assert result.model_index.sel(block=1).isnull().all()
    relaxed = compute_initial_shock_index(model, obs, min_samples=4)
    np.testing.assert_allclose(relaxed.std_ratio, 2)


def test_constant_observation_and_area_coverage():
    model, obs = fields()
    assert compute_initial_shock_index(model, xr.zeros_like(obs)).std_ratio.isnull().all()
    model.loc[dict(lat=-30)] = np.nan
    result = compute_initial_shock_index(model, obs, min_area_fraction=.75)
    np.testing.assert_allclose(result.model_area_fraction, .5)
    assert result.std_ratio.isnull().all()


def test_area_average_after_annual_average():
    model, obs = fields()
    model.loc[dict(L=0, lat=-30)] = np.nan
    result = compute_initial_shock_index(model, obs)
    assert (result.model_area_fraction.sel(block=1) == .5).all()
    np.testing.assert_allclose(result.std_ratio, 2)


@pytest.mark.parametrize('change', ['units', 'grid', 'lead', 'short'])
def test_bad_inputs_fail(change):
    model, obs = fields()
    if change == 'units': obs.attrs['units'] = 'K'
    if change == 'grid': obs = obs.assign_coords(lon=[1, 181])
    if change == 'lead': model = model.assign_coords(L=np.arange(60) * 2)
    if change == 'short': model, obs = model.isel(L=slice(24)), obs.isel(L=slice(24))
    with pytest.raises(ValueError): compute_initial_shock_index(model, obs)


def test_dask_matches_eager():
    model, obs = fields()
    eager = compute_initial_shock_index(model, obs)
    lazy = compute_initial_shock_index(model.chunk({'L': 7}), obs.chunk({'L': 9})).compute()
    xr.testing.assert_allclose(eager, lazy)


def test_calendar_alignment_and_missing_duplicate_months():
    obs = xr.DataArray(np.arange(24.), dims='time', coords={'time': xr.date_range('2000-01-01', periods=24, freq='MS', calendar='noleap', use_cftime=True)})
    time = xr.DataArray(np.array(xr.date_range('2000-02-01', periods=12, freq='MS'))[None,:], dims=('Y','L'), coords={'Y':[2000], 'L':np.arange(12)})
    np.testing.assert_array_equal(align_observation_months(obs, time), np.arange(1,13)[None,:])
    with pytest.raises(ValueError, match='Missing'): align_observation_months(obs.isel(time=slice(5,None)),time)
    with pytest.raises(ValueError, match='duplicate'): align_observation_months(xr.concat([obs,obs],dim='time'),time)


def test_cached_workflow_and_plot(tmp_path):
    model, obs = fields(24)
    times = np.array(xr.date_range('1981-01-01', periods=48, freq='MS')).reshape(2,24)
    model_ds = model.to_dataset(name='tas').assign(verification_time=(('Y','L'),times))
    model_ds.to_netcdf(tmp_path/'model.nc')
    obs_time = obs.rename(L='month').stack(time=('Y','month')).transpose('time','lat','lon').reset_index('time',drop=True).assign_coords(time=times.ravel())
    obs_time.to_dataset(name='tas').to_netcdf(tmp_path/'obs.nc')
    config={'output_root':str(tmp_path/'out'), 'cases':{'case1':{'path':str(tmp_path/'model.nc'),'variable':'tas','units':'degC'}},
            'observation':{'path':str(tmp_path/'obs.nc'),'variable':'tas','units':'degC'},
            'settings':{'window_months':24,'block_months':12},'figure_path':str(tmp_path/'plot.png')}
    result, paths = run_initial_shock(config)
    np.testing.assert_allclose(result.std_ratio, 2)
    assert (tmp_path/'plot.png').stat().st_size > 0
    stamp = paths[0].stat().st_mtime_ns
    config['cache_mode']='require'
    cached, same_paths = run_initial_shock(config)
    assert same_paths == paths and paths[0].stat().st_mtime_ns == stamp
    xr.testing.assert_allclose(cached, result)
    config['settings']['block_months']=6
    with pytest.raises(FileNotFoundError): run_initial_shock(config)
    config['cache_mode'] = 'auto'
    config['settings']['block_months'] = 12
    model_ds['verification_time'] = (('Y', 'L'), times[::-1])
    model_ds.to_netcdf(tmp_path / 'different_months.nc')
    config['cases']['case2'] = dict(config['cases']['case1'], path=str(tmp_path / 'different_months.nc'))
    with pytest.raises(ValueError, match='different verification months'):
        run_initial_shock(config)


def test_plot_distinguishes_below_equal_above_and_invalid():
    ratio = xr.DataArray(
        [[.8, 1., 1.2, np.nan]],
        dims=("Y", "case"), coords={"Y": [2000], "case": ["low", "equal", "high", "invalid"]},
    )
    result = xr.Dataset({"std_ratio": ratio})
    fig = plot_std_ratio(result)
    image = fig.axes[0].images[0]
    np.testing.assert_allclose(image.norm.boundaries, np.arange(.4, 3.01, .2))
    colors = image.cmap(image.norm(np.array([.8, 1., 1.2])))
    assert len({tuple(color) for color in colors}) == 3
    assert tuple(image.cmap.get_bad()) not in {tuple(color) for color in colors}
    assert tuple(image.cmap(image.norm(.2))) != tuple(image.cmap(image.norm(.5)))
    assert tuple(image.cmap(image.norm(3.2))) != tuple(image.cmap(image.norm(2.9)))
    assert fig.axes[0].get_legend().get_texts()[0].get_text() == "Invalid / missing"


def test_plot_can_compose_multiple_panels():
    import matplotlib.pyplot as plt

    ratio = xr.DataArray(
        [[.8], [1.2]], dims=("Y", "case"),
        coords={"Y": [2000, 2001], "case": ["experiment"]},
    )
    result = xr.Dataset({"std_ratio": ratio})
    fig, axes = plt.subplots(1, 2)
    for ax, title in zip(axes, ("May initialization", "November initialization")):
        returned = plot_std_ratio(
            result, ax=ax, add_colorbar=False, add_invalid_legend=False, title=title,
        )
        assert returned is fig
        assert ax.get_title() == title
        assert len(ax.images) == 1
        assert ax.get_legend() is None
    assert len(fig.axes) == 2
    plt.close(fig)


@pytest.mark.parametrize(
    "variable", [
        "signed_normalized_change", "absolute_normalized_change", "excess_normalized_change",
        "seasonal_signed_normalized_change", "seasonal_absolute_normalized_change",
        "seasonal_excess_normalized_change",
    ],
)
def test_normalized_change_plot(variable):
    import matplotlib.pyplot as plt

    values = xr.DataArray(
        [[-1.0], [1.5]], dims=("Y", "case"),
        coords={"Y": [2000, 2001], "case": ["experiment"]},
    )
    result = xr.Dataset({variable: values})
    fig, ax = plt.subplots()
    returned = plot_normalized_change(
        result, variable=variable, ax=ax,
        add_colorbar=False, add_invalid_legend=False,
    )
    assert returned is fig
    assert len(ax.images) == 1
    plt.close(fig)


def test_normalized_change_plot_accepts_explicit_levels():
    import matplotlib.pyplot as plt

    values = xr.DataArray(
        [[-1.0], [1.5]], dims=("Y", "case"),
        coords={"Y": [2000, 2001], "case": ["experiment"]},
    )
    result = xr.Dataset({"signed_normalized_change": values})
    levels = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    fig, ax = plt.subplots()
    plot_normalized_change(
        result, levels=levels, ax=ax,
        add_colorbar=False, add_invalid_legend=False,
    )
    np.testing.assert_array_equal(ax.images[0].norm.boundaries, levels)
    plt.close(fig)


# ------------------------------------------------------------------------
# initial shock error
# ------------------------------------------------------------------------
def indices():
    obs = xr.DataArray(
        [[0., 1.], [2., 3.]], dims=("Y", "block"),
        coords={"Y": [1980, 1981], "block": [1, 2]}, attrs={"units": "degC"},
    )
    model = obs * 2 + 100
    model.attrs["units"] = "degC"
    return xr.Dataset({"model_index": model, "observation_index": obs})


def monthly_indices():
    years = [1980, 1981]
    leads = np.arange(1, 25)
    observation = xr.DataArray(
        np.tile(np.arange(24.), (2, 1)), dims=("Y", "lead_month"),
        coords={"Y": years, "lead_month": leads}, attrs={"units": "degC"},
    )
    model = observation + 2.
    first_member = observation + 4.
    model.attrs["units"] = first_member.attrs["units"] = "degC"
    scale = xr.DataArray(
        np.full(12, 2.), dims="month_phase", coords={"month_phase": np.arange(1, 13)},
        attrs={"units": "degC"},
    )
    return xr.Dataset({
        "monthly_model_index": model,
        "monthly_first_member_index": first_member,
        "monthly_observation_index": observation,
        "monthly_observation_climatology_std": scale,
        "monthly_standardized_error": (model - observation) / 2.,
    }, coords={"calendar_month": ("lead_month", np.tile(np.arange(1, 13), 2))})


def test_monthly_shared_climatology_errors_and_seasonal_summaries():
    result = compute_initial_shock_error_index(monthly_indices())
    np.testing.assert_allclose(result.normalized_rmse, 1.)
    np.testing.assert_allclose(result.normalized_mae, 1.)
    np.testing.assert_allclose(result.first_member_normalized_rmse, 2.)
    np.testing.assert_allclose(result.first_member_normalized_mae, 2.)
    np.testing.assert_allclose(result.rmse, 2.)
    np.testing.assert_allclose(result.mae, 2.)
    np.testing.assert_allclose(result.seasonal_normalized_rmse, 1.)
    np.testing.assert_allclose(result.seasonal_normalized_mae, 1.)
    assert result.seasonal_normalized_rmse.dims == ("Y", "lead_year", "season")
    assert (result.paired_sample_count == 24).all()
    assert result.attrs["anomaly_baseline"].startswith("shared reference-observation")


def test_pairing_minimum_and_validation():
    source = monthly_indices()
    source["monthly_standardized_error"].loc[dict(Y=1980, lead_month=1)] = np.nan
    strict = compute_initial_shock_error_index(source)
    assert np.isnan(strict.normalized_rmse.sel(Y=1980))
    relaxed = compute_initial_shock_error_index(source, min_samples=23)
    assert np.isfinite(relaxed.normalized_rmse.sel(Y=1980))
    with pytest.raises(ValueError, match="min_samples"):
        compute_initial_shock_error_index(source, min_samples=25)


def test_normalized_error_heatmap_accepts_explicit_levels():
    import matplotlib.pyplot as plt

    result = compute_initial_shock_error_index(monthly_indices()).expand_dims(case=["case"])
    levels = np.arange(0., 2.01, .2)
    fig, ax = plt.subplots()
    returned = plot_error_heatmap(
        result, variable="normalized_rmse", levels=levels, ax=ax,
        add_colorbar=False, add_invalid_legend=False,
    )
    assert returned is fig
    np.testing.assert_allclose(ax.images[0].norm.boundaries, levels)
    plt.close(fig)


# ------------------------------------------------------------------------
# initial shock archive
# ------------------------------------------------------------------------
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


def test_archive_observation_window_keeps_whole_climatology(archive_inputs, monkeypatch, tmp_path):
    # A case covering only 1980-1981 must still read the full 1981-2010 climatology,
    # so its shared reference climatology matches full-coverage cases.
    settings, cases, variable = archive_inputs
    windows = []

    def record(**kw):
        windows.append({k: kw.get(k) for k in ('start_year', 'end_year')})
        return xr.open_dataset(tmp_path/'obs.nc')

    monkeypatch.setattr(archive.obs_access, 'get_monthly_data', record)
    settings['metric']['climatology_years'] = [1981, 2010]
    archive.compute_archive_plan(archive.plan_archive_run(settings, cases, variable), settings, variable)
    assert windows[-1] == {'start_year': '1980', 'end_year': '2010'}
    # Without a climatology interval the full reference record is read.
    del settings['metric']['climatology_years']
    settings['cache']['mode'] = 'rebuild'
    archive.compute_archive_plan(archive.plan_archive_run(settings, cases, variable), settings, variable)
    assert windows[-1] == {'start_year': None, 'end_year': None}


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


def test_rmse_mae_rejects_thresholds_changed_after_planning(archive_inputs):
    settings, cases, variable = archive_inputs
    plan = error_archive.plan_archive_run(settings, cases, variable)
    settings['metric']['seasonal_error_min_samples'] = 1
    with pytest.raises(ValueError, match='changed after planning'):
        error_archive.compute_archive_plan(plan, settings, variable)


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
