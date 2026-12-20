"""Archive-backed preparation and cache planning for the initial-shock notebook."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import xarray as xr

from esp_lab import data_access_e3sm as e3sm_access
from esp_lab import data_access_cesm_smyle as smyle_access
from esp_lab import data_access_obs as obs_access
from esp_lab.diagnostics.initial_shock import VERSION, align_observation_months, compute_initial_shock_index
from esp_lab.paths import diagnostic_dir
from esp_lab.utils.code_identity import code_digest
from esp_lab.utils.netcdf_utils import atomic_to_netcdf, load_netcdf

ARCHIVE_VERSION = 'initial_shock_archive_v5'

# Averaging domains: the index is the area-weighted mean over ``bounds``
# (west, east, south, north), optionally over land or ocean cells only. Cells
# outside the domain get zero weight, so the coverage rule applies inside it.
DOMAINS = {
    'global': dict(bounds=(0., 360., -90., 90.), mask=None, label='Global'),
    'global_land': dict(bounds=(0., 360., -90., 90.), mask='land', label='Global land'),
    'global_ocean': dict(bounds=(0., 360., -90., 90.), mask='ocean', label='Global ocean'),
    # Polar caps as in 1a_ice/2a_ice, ocean cells only: the mean sea-ice
    # concentration there is proportional to sea-ice area.
    'arctic': dict(bounds=(0., 360., 50., 90.), mask='ocean', label='Arctic (50–90°N)'),
    'antarctic': dict(bounds=(0., 360., -90., -50.), mask='ocean', label='Antarctic (50–90°S)'),
}


def archive_code_identity():
    """Fingerprint the code that computes these caches and everything it calls.

    Loaders, numerical shock functions and regridding are covered function by
    function, not as whole files: edits elsewhere in the data-access modules or
    to plot styling must not force an expensive archive rebuild.
    """
    from esp_lab.utils import regrid_utils as regrid

    return {'archive_compute': code_digest([
        compute_archive_plan,
        e3sm_access.build_init_tags, e3sm_access.nested_file_list_by_init,
        e3sm_access.get_monthly_data,
        smyle_access.build_init_tags, smyle_access.benchmark_path, smyle_access.load_benchmark,
        obs_access.find_obs_file, obs_access.get_monthly_data,
        obs_access.get_monthly_data_from_pattern, domain_area, _mpas_ohc_to_jm2, _ts_to_sst_freezing,
        regrid.make_latlon_grid,  # its cell areas weight every spatial mean
    ])}


def _mpas_ohc_to_jm2(data):
    from esp_lab.utils.unit_conversion import convert_mpas_ohc_to_jm2
    return convert_mpas_ohc_to_jm2(data)


def _ts_to_sst_freezing(data):
    """Surface temperature (K) as an SST stand-in, capped at the sea-ice value
    as in ``unit_conversion.convert_ts_to_sst_celsius`` (kept in kelvin here)."""
    from esp_lab.utils.unit_conversion import KELVIN_OFFSET, SEA_ICE_SST_DEGC
    freezing = KELVIN_OFFSET + SEA_ICE_SST_DEGC
    return data.where(data.isnull() | (data >= freezing), freezing)


# Named model-field conversions applied on the archive grid before regridding
# (named so the variable settings stay plain data for the cache identity).
MODEL_TRANSFORMS = {
    # MPAS-O stores cell-integrated heat content (J, kelvin); convert to J m-2.
    'mpas_ohc_to_jm2': _mpas_ohc_to_jm2,
    # CESM-SMYLE TS standing in for SST.
    'ts_to_sst_freezing': _ts_to_sst_freezing,
}


def domain_area(area, domain):
    """Cell areas inside ``domain`` (a DOMAINS entry) and zero elsewhere."""
    from workflows.leadtime_skill.regional_acc import _region_mask, natural_earth_land_mask
    keep = _region_mask(area, domain['bounds'])
    if domain.get('mask') in {'land', 'ocean'}:
        land = natural_earth_land_mask(area).astype(bool)
        keep = keep & (land if domain['mask'] == 'land' else ~land)
    return area.where(keep, 0.0)


def _observation_files(settings, variable):
    """Reference files: an explicit pattern (e.g. HadISST1.1 sic, EN4, C3S) or a product under the obs root."""
    if variable.get('obs_path_pattern'):
        import glob
        files = sorted(glob.glob(str(variable['obs_path_pattern'])))
        if not files:
            raise FileNotFoundError(f"No reference files match {variable['obs_path_pattern']}")
        return files
    return [obs_access.find_obs_file(
        obs_dir=settings['obs']['data_dir'], product=variable['obs_product'],
        field=variable['obs_variable'], filename=variable.get('obs_filename'),
    )]


def _inventory(paths):
    result = []
    for name in sorted(set(map(str, paths))):
        path = Path(name).resolve(strict=True)
        stat = path.stat()
        result.append(dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return result


def _cache_valid(path, digest):
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path) as ds:
            required = {'std_ratio', 'model_index', 'observation_index', 'paired_sample_count',
                        'model_area_fraction', 'observation_area_fraction', 'block_start_time', 'block_end_time',
                        'signed_normalized_change', 'absolute_normalized_change',
                        'observation_climatology_std', 'observation_climatology_sample_count',
                        'seasonal_model_year_change', 'seasonal_observation_year_change',
                        'seasonal_observation_climatology_std',
                        'seasonal_signed_normalized_change',
                        'seasonal_absolute_normalized_change',
                        'monthly_model_index', 'monthly_first_member_index',
                        'monthly_observation_index',
                        'monthly_observation_climatology_std',
                        'monthly_model_normalized_anomaly',
                        'monthly_first_member_normalized_anomaly',
                        'monthly_observation_normalized_anomaly',
                        'monthly_verification_time'}
            return ds.attrs.get('identity_sha256') == digest and required <= set(ds.variables)
    except (OSError, ValueError):
        return False


def _case_years(info, month, years):
    """Initialization years a case covers for ``month`` within ``years``.

    Optional ``init_years_by_month`` maps covered months to their start years
    (None = every requested year); months absent from it are not covered.
    """
    coverage = info.get('init_years_by_month')
    if coverage is None:
        return list(years)
    if month not in coverage:
        return []
    covered = coverage[month]
    return list(years) if covered is None else [y for y in years if y in set(covered)]


def plan_archive_run(settings, cases, variable):
    """Inventory every requested case/month before any expensive preparation.

    Incomplete E3SM ensembles/initializations raise rather than shrinking the
    cohort. Benchmark files are monthly, never seasonal or drift-corrected.
    Returns a serializable plan, including cache decisions and exact sources.
    """
    year_bounds = settings['run']['years']
    if (
        not isinstance(year_bounds, (list, tuple))
        or len(year_bounds) != 2
        or any(not isinstance(value, (int, np.integer)) for value in year_bounds)
        or year_bounds[0] > year_bounds[1]
    ):
        raise ValueError('run.years must contain two ordered integer endpoint years')
    years = list(range(int(year_bounds[0]), int(year_bounds[1]) + 1))
    months = list(settings['run']['init_months'])
    if (
        not months
        or any(not isinstance(month, (int, np.integer)) for month in months)
        or len(set(months)) != len(months)
        or any(month not in range(1, 13) for month in months)
    ):
        raise ValueError('Specify unique integer initialization months in 1..12')
    if not cases and not settings['smyle']['include']:
        raise ValueError('Select at least one model')
    mode = settings['cache']['mode']
    if mode not in {'auto', 'rebuild', 'require'}:
        raise ValueError('cache.mode must be auto, rebuild, or require')
    force_compute = settings['cache'].get('force_compute', False)
    if not isinstance(force_compute, bool):
        raise ValueError('cache.force_compute must be true or false')
    if force_compute and mode == 'require':
        raise ValueError("cache.force_compute cannot be used with cache.mode='require'")
    nlead = settings['run']['nlead']
    metric = settings['metric']
    start_lead = metric['start_lead']
    window_months = metric['window_months']
    block_months = metric['block_months']
    if any(not isinstance(value, (int, np.integer)) for value in (nlead, start_lead, window_months, block_months)):
        raise ValueError('run.nlead and metric window settings must be integers')
    if nlead < 1:
        raise ValueError('run.nlead must be positive')
    if start_lead < 0 or start_lead + window_months > nlead:
        raise ValueError('Metric window exceeds forecast length')
    if block_months < 1 or window_months < 2 * block_months or window_months % block_months:
        raise ValueError('Metric window must contain at least two complete blocks')
    if window_months < 24:
        raise ValueError('Metric window must include 24 months for same-season lead-year changes')
    obs_paths = _observation_files(settings, variable)
    realm = settings['e3sm'].get('realm', 'atm')
    domain_name = settings.get('domain', 'global')
    if domain_name not in DOMAINS:
        raise ValueError(f'Unknown domain {domain_name!r}; choose from {sorted(DOMAINS)}')
    domain_token = '' if domain_name == 'global' else f'_{domain_name}'
    tasks = []
    members = [f'EN{i:02d}' for i in range(settings['e3sm']['nens'])]
    for month in months:
        tags = e3sm_access.build_init_tags(years, month)
        for case, info in cases.items():
            case_years = _case_years(info, month, years)
            if not case_years:
                print(f'Skipping {case} init {month:02d}: no initializations in {years[0]}-{years[-1]}')
                continue
            case_tags = e3sm_access.build_init_tags(case_years, month)
            loader = dict(data_dir=settings['e3sm']['data_dir'], case_prefix=info['case_prefix'],
                          members=members, init_tags=case_tags, field=variable['model_variable'],
                          realm=realm, grid=settings['e3sm']['grid'], freq='monthly',
                          ts_split=settings['e3sm']['ts_split'], require_all_members=True,
                          verify_field_name=True, verify_coverage=True, nlead=nlead)
            files, valid = e3sm_access.nested_file_list_by_init(**loader)
            if valid != case_tags:
                raise FileNotFoundError(f'{case} init {month:02d}: incomplete initializations {sorted(set(case_tags)-set(valid))}')
            tasks.append(dict(case=case, source=info['cache_tag'], month=month, kind='e3sm',
                              years=case_years, loader=loader,
                              model_paths=[p for row in files for p in row]))
        if settings['smyle']['include']:
            loader = dict(field=variable['smyle_variable'], init_month=month,
                          benchmark_dir=settings['smyle']['benchmark_dir'],
                          nens=settings['smyle']['nens'], nlead=nlead, freq='mon')
            path = smyle_access.benchmark_path(**loader)
            with xr.open_dataset(path) as ds:
                missing = sorted(set(tags)-set(map(str, ds.Y.values)))
                if missing or ds.sizes.get('M') != loader['nens'] or ds.sizes.get('L') != nlead:
                    raise ValueError(f'CESM-SMYLE {month:02d}: incomplete years/members/leads; missing={missing}')
            tasks.append(dict(case='CESM-SMYLE', source='CESM-SMYLE', month=month,
                              kind='smyle', years=years, loader=loader, model_paths=[str(path)]))
    if not tasks:
        raise ValueError(f'No configured case covers init_months {months} in {years[0]}-{years[-1]}')
    code_identity = archive_code_identity()
    for task in tasks:
        task['obs_paths'] = obs_paths
        task['inventory'] = _inventory(task['model_paths'] + obs_paths)
        payload = dict(task=task.copy(), settings=settings, variable=variable,
                       algorithm=VERSION, archive_algorithm=ARCHIVE_VERSION, code=code_identity)
        task['provenance_json'] = json.dumps(payload, sort_keys=True)
        identity = dict(payload)
        identity['settings'] = {k: v for k, v in settings.items() if k not in {'cache', 'dask', 'paths'}}
        task['digest'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        task['path'] = str(diagnostic_dir(task['source'], 'initial_shock', 'metrics', realm,
                                        variable['field'], root=settings['paths']['s2d_diag_root']) /
                           f"{task['source']}_init{task['month']:02d}_{task['years'][0]}_{task['years'][-1]}"
                           f"{domain_token}.nc")
        task['cached'] = _cache_valid(Path(task['path']), task['digest'])
        task['rebuild'] = force_compute or mode == 'rebuild' or not task['cached']
    if mode == 'require' and any(t['rebuild'] for t in tasks):
        raise FileNotFoundError('Required initial-shock caches missing: ' + ', '.join(t['path'] for t in tasks if t['rebuild']))
    return tasks


def _remap(ds, field, target, settings):
    from esp_lab.utils import regrid_utils as regrid
    ready = regrid.prepare_latlon_ds(ds)
    if ready.lat.identical(target.lat) and ready.lon.identical(target.lon):
        return ready[field]
    mapper = regrid.make_regridder(ready, target, method=settings['method'], periodic=settings['periodic'])
    return mapper(ready[field])


def compute_archive_plan(plan, settings, variable):
    """Open, normalize, remap, compute and cache one case/month at a time.

    No multi-GB regridded monthly caches are created: only global block indices,
    coverage and ratios are written. Lazy source datasets are always closed.
    """
    from esp_lab.utils import regrid_utils as regrid
    target = regrid.make_latlon_grid(dlat=settings['regrid']['target_dlat'],
                                    dlon=settings['regrid']['target_dlon'])
    by_month = {}
    for task in plan:
        frozen = json.loads(task['provenance_json'])
        if frozen['settings'] != json.loads(json.dumps(settings)) or frozen['variable'] != variable:
            raise ValueError('Configuration changed after planning; rerun the inventory cell')
        if _inventory(task['model_paths'] + task['obs_paths']) != task['inventory']:
            raise RuntimeError('Source files changed after planning; rerun the inventory cell')
        path = Path(task['path'])
        force_compute = settings['cache'].get('force_compute', False)
        if not force_compute and settings['cache']['mode'] != 'rebuild' and _cache_valid(path, task['digest']):
            result = load_netcdf(path)
            print(f"Reusing {task['case']} init {task['month']:02d}: {path}")
        else:
            if settings['cache']['mode'] == 'require':
                raise FileNotFoundError(path)
            print(f"Preparing {task['case']} init {task['month']:02d}")
            with ExitStack() as stack:
                if task['kind'] == 'e3sm':
                    model_ds = stack.enter_context(e3sm_access.get_monthly_data(
                        **task['loader'], chunks=settings['e3sm']['chunks'], engine=settings['e3sm']['engine']))
                    name = variable['model_variable']
                    scale, offset = variable['model_scale'], variable['model_offset']
                    if variable.get('model_transform'):
                        transform = MODEL_TRANSFORMS[variable['model_transform']]
                        model_ds = model_ds.assign({name: transform(model_ds[name])})
                else:
                    opened = stack.enter_context(smyle_access.load_benchmark(**task['loader'], chunks=settings['smyle']['chunks']))
                    tags = smyle_access.build_init_tags(task['years'], task['month'])
                    model_ds = opened.sel(Y=tags)
                    name = variable['smyle_variable']
                    scale, offset = variable['smyle_scale'], variable['smyle_offset']
                    if variable.get('smyle_transform'):
                        transform = MODEL_TRANSFORMS[variable['smyle_transform']]
                        model_ds = model_ds.assign({name: transform(model_ds[name])})
                # Verification years plus the whole climatology: cropping to a partial case's
                # start years would shorten its shared reference climatology. Without a
                # climatology interval the full reference record defines it.
                obs_window = dict(chunks=settings['obs']['chunks'])
                climatology_years = settings['metric'].get('climatology_years')
                if climatology_years is not None:
                    obs_window.update(
                        start_year=str(min(task['years'][0], int(climatology_years[0]))),
                        end_year=str(max(task['years'][-1] + (settings['run']['nlead'] + 11)//12 + 1,
                                         int(climatology_years[1]))),
                    )
                if variable.get('obs_path_pattern'):
                    obs_ds = stack.enter_context(obs_access.get_monthly_data_from_pattern(
                        str(variable['obs_path_pattern']), variable['obs_variable'], **obs_window))
                else:
                    obs_ds = stack.enter_context(obs_access.get_monthly_data(
                        obs_dir=settings['obs']['data_dir'], product=variable['obs_product'],
                        field=variable['field'], field_map={variable['field']: variable['obs_variable']},
                        filename=Path(task['obs_paths'][0]).name, **obs_window))
                expected_members = settings['e3sm']['nens'] if task['kind'] == 'e3sm' else settings['smyle']['nens']
                if model_ds.sizes.get('M') != expected_members or model_ds.sizes.get('L') != settings['run']['nlead']:
                    raise ValueError('Loaded member/lead count differs from requested configuration')
                tags = e3sm_access.build_init_tags(task['years'], task['month'])
                if list(map(str, model_ds.Y.values)) != tags:
                    raise ValueError('Loaded initializations differ from the requested cohort')
                valid_time = model_ds.time.transpose('Y', 'L').assign_coords(Y=task['years'])
                expected = np.array(task['years'])[:, None] * 12 + task['month'] + np.arange(settings['run']['nlead'])[None, :]
                actual = np.asarray(valid_time.dt.year * 12 + valid_time.dt.month)
                if not np.array_equal(actual, expected):
                    raise ValueError('Model verification time differs from represented initialization + lead months')
                model = _remap(model_ds, name, target, settings['regrid']) * scale + offset
                model = model.assign_coords(Y=task['years'], verification_time=valid_time)
                # Both adapters return the resolved observation variable name.
                obs_name = variable['obs_variable'] if variable['obs_variable'] in obs_ds else variable['field']
                obs = _remap(obs_ds, obs_name, target, settings['regrid']) * variable['obs_scale'] + variable['obs_offset']
                model.attrs['units'] = obs.attrs['units'] = variable['units']
                aligned = align_observation_months(obs, valid_time)
                metric = dict(settings['metric'])
                area = domain_area(target.area, DOMAINS[settings.get('domain', 'global')])
                if metric.pop('common_valid_cells', False):
                    # Average model and observations over the same cells: those
                    # with data in both (e.g. sea ice, where the model and the
                    # reference land masks differ along coasts and islands).
                    model_valid = model.notnull().any([d for d in model.dims if d not in ('lat', 'lon')])
                    area = area.where((model_valid & obs.notnull().any('time')).compute(), 0.0)
                result = compute_initial_shock_index(
                                                     model, aligned,
                                                     reference_observation=obs,
                                                     area=area,
                                                     **metric).compute()
                if _inventory(task['model_paths'] + task['obs_paths']) != task['inventory']:
                    raise RuntimeError('Source files changed during computation; result not cached')
                result.attrs.update(case=task['case'], field=variable['field'], init_month=task['month'],
                                    realm=settings['e3sm'].get('realm', 'atm'),
                                    domain=settings.get('domain', 'global'),
                                    identity_sha256=task['digest'], provenance_json=task['provenance_json'])
                atomic_to_netcdf(result, path)
                print(f'Wrote {path}')
        by_month.setdefault(task['month'], []).append(result.expand_dims(case=[task['case']]))
    # Cases with partial coverage are NaN-padded on the union of initialization years.
    return {month: xr.concat(items, dim='case', join='outer', combine_attrs='drop_conflicts')
            for month, items in by_month.items()}
