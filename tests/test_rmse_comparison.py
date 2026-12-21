import json
from pathlib import Path

import numpy as np
import xarray as xr
from IPython.core.interactiveshell import InteractiveShell

from esp_lab.leadtime_skill_cache import provenance_digest
from workflows.leadtime_skill.rmse_comparison import (
    absolute_rmse_from_skill,
    build_rmse_significance_dataset,
    compact_year_tag,
    direct_rmse_cache_attrs,
    direct_rmse_cache_path,
    direct_rmse_difference,
    finite_ensemble_rmse_comparison_memorysafe,
    lead_label,
    make_obs_like_model_leads,
    make_obs_like_model_time,
    normalize_direct_rmse_leads,
    rmse_comparison_fraction,
    require_available_lead,
    safe_model_name,
    valid_area_weighted_fraction,
)


def test_compact_year_tag_uses_range_and_unique_count():
    assert compact_year_tag(range(1980, 2019)) == "1980-2018_ny39"
    assert compact_year_tag([1980, 1981, 1981, 2018]) == "1980-2018_ny3"


def test_shared_direct_rmse_metadata_helpers():
    legacy = xr.Dataset(
        {"rmse": ("L", [1.0, 2.0])},
        coords={"L": [1, 4]},
    )

    normalized = normalize_direct_rmse_leads(legacy)

    np.testing.assert_array_equal(normalized["L"], [3, 6])
    assert require_available_lead(normalized, 3) == 3
    assert lead_label(5, 3, {5: "MAY"}) == "Lead-1 JJA (May init)"
    assert safe_model_name("E3SM / FOSIRL") == "E3SM___FOSIRL"


def test_direct_rmse_difference():
    coords = {"L": [3], "lat": [0.0, 60.0], "lon": [0.0]}
    left = xr.Dataset(
        {"rmse": (("L", "lat", "lon"), [[[1.0], [3.0]]])},
        coords=coords,
    )
    right = xr.Dataset(
        {"rmse": (("L", "lat", "lon"), [[[2.0], [2.0]]])},
        coords=coords,
    )

    result = direct_rmse_difference(left, right)

    np.testing.assert_array_equal(result["rmse_diff"], [[[-1.0], [1.0]]])
    np.testing.assert_array_equal(result["rmse_ratio"], [[[0.5], [1.5]]])


def test_valid_area_fraction_excludes_missing_domain_area():
    mask = xr.DataArray(
        [[True], [False]],
        dims=("lat", "lon"),
        coords={"lat": [0.0, 60.0], "lon": [0.0]},
    )
    valid = xr.DataArray(
        [[True], [False]],
        dims=("lat", "lon"),
        coords=mask.coords,
    )

    assert valid_area_weighted_fraction(mask, valid=valid) == 1.0


def test_absolute_rmse_and_significance_preserve_missing_cells():
    skill = xr.Dataset(
        {
            "rmse": ("point", [0.5, np.nan]),
            "sig_obs": ("point", [4.0, 2.0]),
        }
    )
    absolute = absolute_rmse_from_skill(skill, units="hPa")
    probability = xr.DataArray([1.0, np.nan], dims="point")
    significance = build_rmse_significance_dataset(
        probability,
        alpha=0.1,
        left_model="E3SM",
        right_model="CESM-SMYLE",
        n_iterations=100,
        matched_ensemble_size=10,
        member_selection_checksum="abc",
    )

    np.testing.assert_allclose(absolute.values[0], 2.0)
    assert absolute.attrs["units"] == "hPa"
    assert significance["left_better"].values[0] == 1
    assert np.isnan(significance["left_better"].values[1])
    assert significance.attrs["member_selection_checksum"] == "abc"


def test_direct_rmse_cache_contract_and_name_are_provenance_aware(tmp_path):
    kwargs = dict(
        source="E3SM-FOSIRL",
        source_data_identity="inventory-sha256:model",
        case_prefix="case-prefix",
        variable="PRECT",
        init_month=11,
        verification_years=[1980, 1981],
        observation_product="GPCP",
        observation_variable="PRECT",
        observation_data_identity="inventory-sha256:obs",
        target_grid="latlon_1x1",
        regridding_method="conservative",
        ensemble_member_count=10,
        unit_conversion_version="precip_v1",
    )
    attrs = direct_rmse_cache_attrs(**kwargs)
    path = direct_rmse_cache_path(
        root=tmp_path,
        source=kwargs["source"],
        component="atm",
        variable=kwargs["variable"],
        init_month=kwargs["init_month"],
        verification_years=kwargs["verification_years"],
        expected_attrs=attrs,
    )

    assert attrs["cache_kind"] == "direct_rmse"
    assert attrs["obs_alignment_version"]
    assert path.name == "E3SM-FOSIRL_PRECT_direct_rmse_init11_years_1980-1981_ny2.nc"

    legacy_file = path.parent / (
        f"E3SM-FOSIRL_PRECT_direct_rmse_init11_years_1980-1981_ny2_"
        f"{provenance_digest(dict(attrs), length=12)}.nc"
    )
    legacy_file.touch()
    # Hashed legacy names are never picked up: the fixed name is the only path.
    fixed_path = direct_rmse_cache_path(
        root=tmp_path,
        source=kwargs["source"],
        component="atm",
        variable=kwargs["variable"],
        init_month=kwargs["init_month"],
        verification_years=kwargs["verification_years"],
        expected_attrs=attrs,
    )
    assert fixed_path == path
    legacy_file.unlink()


def test_make_obs_like_model_leads_uses_season_verification_month():
    time = np.arange(
        np.datetime64("1980-01"),
        np.datetime64("1982-01"),
        dtype="datetime64[M]",
    )
    obs = xr.DataArray(
        np.arange(time.size, dtype=float)[:, None, None],
        dims=("time", "lat", "lon"),
        coords={"time": time, "lat": [30.0], "lon": [250.0]},
    )
    template = xr.DataArray(
        np.zeros((1, 2, 1, 1, 1)),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={
            "Y": [1980],
            "L": [3, 15],
            "M": [0],
            "lat": [30.0],
            "lon": [250.0],
        },
    )

    result = make_obs_like_model_leads(
        obs_da=obs,
        template_da=template,
        init_month=5,
        years=[1980],
        leads=[3, 15],
    )

    expected = obs.sel(time=[np.datetime64("1980-07"), np.datetime64("1981-07")])
    np.testing.assert_array_equal(result.sel(Y=1980).values[:, 0, 0], expected.values[:, 0, 0])


def test_observation_alignment_preserves_missing_boundary_seasons_as_nan():
    obs_time = np.array([np.datetime64("1980-07")])
    obs = xr.DataArray(
        np.array([[[2.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": obs_time, "lat": [30.0], "lon": [250.0]},
    )
    template = xr.DataArray(
        np.zeros((2, 1, 1, 1, 1)),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={"Y": [1980, 1981], "L": [3], "M": [0], "lat": [30.0], "lon": [250.0]},
    )
    model_time = xr.DataArray(
        np.array([[np.datetime64("1980-07")], [np.datetime64("1981-07")]]),
        dims=("Y", "L"),
        coords={"Y": [1980, 1981], "L": [3]},
    )

    by_lead = make_obs_like_model_leads(obs, template, 5, [1980, 1981], [3])
    by_time = make_obs_like_model_time(obs, model_time, [1980, 1981])

    for result in (by_lead, by_time):
        assert result.sel(Y=1980, L=3).compute().item() == 2.0
        assert result.sel(Y=1981, L=3).isnull().all().compute().item()


def test_observation_alignment_treats_nat_verification_time_as_missing():
    obs = xr.DataArray(
        np.array([[[2.0]]]),
        dims=("time", "lat", "lon"),
        coords={"time": [np.datetime64("1980-07")], "lat": [30.0], "lon": [250.0]},
    )
    model_time = xr.DataArray(
        np.array([[np.datetime64("NaT", "ns")]]),
        dims=("Y", "L"),
        coords={"Y": [1980], "L": [24]},
    )

    result = make_obs_like_model_time(obs, model_time, [1980])

    assert result.sel(Y=1980, L=24).isnull().all().item()


def test_make_obs_like_model_time_supports_dask_model_time():
    import dask.array as da

    obs = xr.DataArray(
        np.array([[[3.5]]]),
        dims=("time", "lat", "lon"),
        coords={"time": [np.datetime64("1980-07")], "lat": [30.0], "lon": [250.0]},
    )
    model_time = xr.DataArray(
        da.from_array(np.array([[np.datetime64("1980-07")]]), chunks=(1, 1)),
        dims=("Y", "L"),
        coords={"Y": [1980], "L": [3]},
    )

    result = make_obs_like_model_time(obs, model_time, [1980])
    assert result.sel(Y=1980, L=3).item() == 3.5


def test_finite_ensemble_comparison_resamples_only_larger_ensemble():
    coords = {
        "Y": [1980, 1981, 1982, 1983],
        "L": [3],
        "lat": [30.0],
        "lon": [250.0],
    }
    left = xr.DataArray(
        np.full((4, 1, 2, 1, 1), 1.0),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1]},
    )
    right = xr.DataArray(
        np.full((4, 1, 4, 1, 1), 2.0),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1, 2, 3]},
    )

    result = finite_ensemble_rmse_comparison_memorysafe(
        left,
        right,
        n_iterations=20,
        seed=7,
        alpha=0.1,
    )

    assert result.attrs["larger_ensemble_side"] == "right"
    assert result.attrs["right_ensemble_size"] == 4
    assert result.attrs["matched_ensemble_size"] == 2
    assert result["rmse_diff"].item() == -1.0
    assert result["prob_left_lower_rmse"].item() == 1.0


def test_finite_ensemble_accepts_audited_member_selections():
    coords = {"Y": [1980, 1981], "L": [3], "lat": [0.0], "lon": [0.0]}
    left = xr.DataArray(
        np.ones((2, 1, 2, 1, 1)),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1]},
    )
    right = xr.DataArray(
        np.full((2, 1, 4, 1, 1), 2.0),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1, 2, 3]},
    )
    selections = np.array([[0, 1], [2, 3]], dtype=np.int32)

    first = finite_ensemble_rmse_comparison_memorysafe(
        left, right, n_iterations=2, seed=7, member_indices=selections
    )
    second = finite_ensemble_rmse_comparison_memorysafe(
        left, right, n_iterations=2, seed=999, member_indices=selections
    )

    xr.testing.assert_equal(first, second)
    assert first.attrs["member_selection_checksum"]


def test_resampling_preserves_an_all_missing_boundary_lead():
    coords = {
        "Y": [1980, 1981],
        "L": [3, 24],
        "lat": [30.0],
        "lon": [250.0],
    }
    left_values = np.ones((2, 2, 2, 1, 1), dtype=float)
    right_values = np.full((2, 2, 4, 1, 1), 2.0, dtype=float)
    left_values[:, 1] = np.nan
    right_values[:, 1] = np.nan
    left = xr.DataArray(
        left_values,
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1]},
    )
    right = xr.DataArray(
        right_values,
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1, 2, 3]},
    )

    result = finite_ensemble_rmse_comparison_memorysafe(
        left, right, n_iterations=4, seed=7, alpha=0.1
    )
    assert result["prob_left_lower_rmse"].sel(L=3).item() == 1.0
    assert result["prob_left_lower_rmse"].sel(L=24).isnull().all()
    assert result["left_better"].sel(L=24).isnull().all()
    assert result["right_better"].sel(L=24).isnull().all()


# ------------------------------------------------------------------------
# rmse notebook architecture
# ------------------------------------------------------------------------
NOTEBOOKS = (
    Path("jupyter/1b_atm_leadtime_rmse_skill_map.ipynb"),
    Path("jupyter/1b_ocn_leadtime_rmse_skill_map.ipynb"),
    Path("jupyter/1c_atm_leadtime_rmse_compare.ipynb"),
    Path("jupyter/1c_ocn_leadtime_rmse_compare.ipynb"),
)

LAND_NOTEBOOKS = (
    Path("jupyter/1b_lnd_leadtime_rmse_skill_map.ipynb"),
    Path("jupyter/1c_lnd_leadtime_rmse_compare.ipynb"),
)

# (skill-map notebook, compare notebook) pairs, one per realm.
REALM_PAIRS = (
    (Path("jupyter/1b_atm_leadtime_rmse_skill_map.ipynb"), Path("jupyter/1c_atm_leadtime_rmse_compare.ipynb")),
    (Path("jupyter/1b_ocn_leadtime_rmse_skill_map.ipynb"), Path("jupyter/1c_ocn_leadtime_rmse_compare.ipynb")),
)


def _source(path):
    notebook = json.loads(path.read_text())
    return "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )


def test_rmse_notebooks_follow_finalized_leadtime_architecture():
    for path in NOTEBOOKS:
        source = _source(path)
        for required in (
            "WORKFLOW_SETTINGS",
            "source_identity_mode",
            "file_inventory_digest",
            "source_fingerprint",
            "stable_resampling_seed",
            "generate_member_indices",
            "load_or_write_member_selection",
            "cache_status",
            "atomic_to_netcdf",
            "ResourceTracker",
            "restart_notebook_cluster",
            "close_notebook_resources(globals())",
            "figure_filename",
        ):
            assert required in source, f"{path} is missing {required}"
        assert "np.random.default_rng" not in source
        assert "except:\n" not in source
        assert "dask_workers = 4" in source
        assert 'memory_limit="4GB"' in source
        assert "dask_workers = 30" not in source
        assert "e3sm_seas = e3sm_seas.persist()" not in source
        assert "resolve_source_revision" in source
        assert "'snapshot'" in source
        assert "mode='require'" in source


def test_rmse_notebooks_delegate_metric_specific_logic():
    for normalized_path, direct_path in REALM_PAIRS:
        normalized = _source(normalized_path)
        direct = _source(direct_path)

        assert "rmse_utils.absolute_rmse_from_skill" in normalized
        assert "rmse_utils.valid_area_weighted_fraction" in normalized
        assert "rmse_compare_helper.direct_rmse_cache_attrs" in direct
        assert "rmse_compare_helper.direct_rmse_cache_path" in direct
        assert "valid_area_weighted_fraction" in direct


def test_normalized_rmse_uses_one_common_cohort_and_metric_definition():
    for normalized_path, _ in REALM_PAIRS:
        normalized = _source(normalized_path)

        assert "common_skill_years_by_month" in normalized
        assert "compact_skill_year_tag" in normalized
        assert "verification_years = common_skill_years_by_month[init_month]" in normalized
        assert "compare_detrend = WORKFLOW_SETTINGS['skill']['detrend']" in normalized
        assert (
            "compare_iteration_batch_size = "
            "WORKFLOW_SETTINGS['significance']['iteration_batch_size']"
        ) in normalized
        assert "use_prepared_skill_inputs" in normalized
        assert "prepared_rmse_observations_v1" in normalized


def test_direct_rmse_has_archive_free_raw_value_inputs():
    for _, direct_path in REALM_PAIRS:
        direct = _source(direct_path)

        assert "use_prepared_direct_inputs" in direct
        assert "prepared_direct_rmse_model_v1" in direct
        assert "prepared_direct_rmse_observations_v1" in direct
        assert "required_variables=('model', 'verification_time')" in direct
        assert "WORKFLOW_SETTINGS['paths']['e3sm_data_dir']" in direct


def _var_config_block(source):
    """Extract the VAR_CONFIG dict literal's own text, ignoring unrelated
    per-plot colorbar fallback dicts elsewhere in the notebook that legitimately
    keep listing other fields as explicit overrides while gracefully defaulting
    for fields they don't know about (e.g. CONUS_RMSE_COLORBAR_CONFIG.get(field, ...))."""
    start = source.index("VAR_CONFIG = {")
    end = source.index("\nif field not in VAR_CONFIG:", start)
    return source[start:end]


def test_ocn_rmse_notebooks_are_ocean_scoped_and_atm_notebooks_are_not():
    for path in (
        Path("jupyter/1b_ocn_leadtime_rmse_skill_map.ipynb"),
        Path("jupyter/1c_ocn_leadtime_rmse_compare.ipynb"),
    ):
        config = _var_config_block(_source(path))
        assert '"SST"' in config
        assert '"TREFHT"' not in config
        assert '"PRECT"' not in config
        assert '"PSL"' not in config

    for path in (
        Path("jupyter/1b_atm_leadtime_rmse_skill_map.ipynb"),
        Path("jupyter/1c_atm_leadtime_rmse_compare.ipynb"),
    ):
        config = _var_config_block(_source(path))
        assert '"SST"' not in config
        assert '"TREFHT"' in config


def test_rmse_notebook_code_cells_compile():
    shell = InteractiveShell.instance()
    for path in NOTEBOOKS + LAND_NOTEBOOKS:
        notebook = json.loads(path.read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            transformed = shell.input_transformer_manager.transform_cell(source)
            compile(transformed, f"{path}:cell-{index}", "exec")


def test_land_direct_rmse_scores_raw_values_and_skips_anomaly_reference(tmp_path, capsys):
    import numpy as np
    import pandas as pd
    import pytest
    import xarray as xr

    from esp_lab.paths import leadtime_acc_dir

    notebook = json.loads(LAND_NOTEBOOKS[1].read_text())
    source = next(
        ''.join(cell['source']) for cell in notebook['cells']
        if cell['cell_type'] == 'code'
        and 'Finished direct-RMSE calculation.' in ''.join(cell['source'])
    )
    source = source.removeprefix('%%time\n')
    times = pd.to_datetime(['2000-07-01', '2001-07-01'])
    # Member means are 3 and 7; observations are 1 and 3: RMSE = sqrt(10).
    model = xr.DataArray(
        np.array([[2., 4.], [6., 8.]]).reshape(2, 2, 1, 1, 1),
        dims=('Y', 'M', 'L', 'lat', 'lon'),
        coords={'Y': [2000, 2001], 'M': [0, 1], 'L': [3], 'lat': [0.], 'lon': [0.]},
    )
    observed = xr.DataArray(
        np.array([1., 3.]).reshape(2, 1, 1), dims=('time', 'lat', 'lon'),
        coords={'time': times, 'lat': [0.], 'lon': [0.]},
    )
    model_time = xr.DataArray(
        times.values[:, None], dims=('Y', 'L'), coords={'Y': [2000, 2001], 'L': [3]},
    )
    written = []
    ns = {
        'DIRECT_RMSE_UNDEFINED': True, 'SKIP_MESSAGE': 'direct RMSE is not defined',
        'GRID_TAG': '5x5', 'E3SM_CASES': {'case': {'cache_tag': 'case', 'case_prefix': 'case'}},
        'RUN': {'init_months': [5], 'ensemble_members': [0, 1], 'force_compute': False},
        'CASE_INIT_MONTHS': {'case': [5]}, 'SKILL_YEARS_MODE': 'own',
        'forecast_by_case_month': {'case': {5: model}},
        'valid_time_by_case_month': {'case': {5: model_time}},
        'model_data_identity_by_case_month': {'case': {5: 'model-v1'}},
        'reference': observed, 'REFERENCE_PRODUCT': 'absolute-reference',
        'reference_cfg': {'variable': 'swe', 'output_units': 'mm'},
        'reference_data_identity': 'obs-v1', 'REGRID': {'method': 'conservative'},
        'field': 'H2OSNO', 'S2D_DIAG_ROOT': tmp_path,
        'leadtime_acc_dir': leadtime_acc_dir,
        'cache_status': lambda *args, **kwargs: (False, 'missing'),
        'atomic_to_netcdf': lambda ds, path, **kwargs: written.append(ds),
        'netcdf_write_options': {},
    }
    # Anomaly-only reference: the cell skips cleanly instead of failing.
    exec(compile(source, '<land-direct-rmse-cell>', 'exec'), ns)
    assert 'direct RMSE is not defined' in capsys.readouterr().out
    assert not written and 'direct_rmse_by_case_month' not in ns
    ns['DIRECT_RMSE_UNDEFINED'] = False
    exec(compile(source, '<land-direct-rmse-cell>', 'exec'), ns)
    result = ns['direct_rmse_by_case_month']['case'][5]
    assert result.rmse.item() == pytest.approx(np.sqrt(10))
    assert result.bias.item() == pytest.approx(3)
    assert result.n_years.item() == 2
    assert result.L.values.tolist() == [3]
    assert len(written) == 1


def test_tied_rmse_iterations_count_as_half_a_win():
    left = xr.DataArray([1.0, 1.0, 1.0, 1.0], dims="iteration")
    right = xr.DataArray([1.0, 1.0, 2.0, np.nan], dims="iteration")

    left_lower = rmse_comparison_fraction(left, right)
    right_lower = rmse_comparison_fraction(right, left)

    assert np.isclose(left_lower.item(), (0.5 + 0.5 + 1.0) / 3)
    assert np.isclose(left_lower.item() + right_lower.item(), 1.0)


def test_identical_errors_are_not_significant():
    coords = {"Y": [1980, 1981, 1982], "L": [3], "lat": [0.0], "lon": [0.0]}
    left = xr.DataArray(
        np.ones((3, 1, 2, 1, 1)),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1]},
    )
    right = xr.DataArray(
        np.ones((3, 1, 4, 1, 1)),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1, 2, 3]},
    )

    result = finite_ensemble_rmse_comparison_memorysafe(left, right, n_iterations=10, seed=3)
    assert result["prob_left_lower_rmse"].item() == 0.5
    assert result["p_two_sided_resampling"].item() == 1.0
    assert result["left_better"].item() == 0.0
    assert result["right_better"].item() == 0.0

    significance = build_rmse_significance_dataset(
        rmse_comparison_fraction(
            xr.DataArray([1.0, 1.0], dims="iteration"),
            xr.DataArray([1.0, 1.0], dims="iteration"),
        ),
        alpha=0.1, left_model="E3SM", right_model="SMYLE",
        n_iterations=2, matched_ensemble_size=2,
    )
    assert significance["right_better"].item() == 0.0
    assert significance["p_two_sided_resampling"].item() == 1.0


def test_infinite_rmse_iterations_are_excluded():
    # Zero observed variability gives infinite normalized RMSE; such pairs carry no evidence.
    left = xr.DataArray([1.0, 1.0, np.inf], dims="iteration")
    right = xr.DataArray([2.0, 2.0, 1.0], dims="iteration")

    assert rmse_comparison_fraction(left, right).item() == 1.0
    assert np.isnan(rmse_comparison_fraction(
        xr.DataArray([np.inf], dims="iteration"), xr.DataArray([1.0], dims="iteration")).item())


def test_sampled_ensemble_mean_skips_a_missing_member_like_the_fixed_ensemble():
    coords = {"Y": [1980, 1981, 1982, 1983], "L": [3], "lat": [0.0], "lon": [0.0]}
    left = xr.DataArray(
        np.ones((4, 1, 2, 1, 1)), dims=("Y", "L", "M", "lat", "lon"),
        coords={**coords, "M": [0, 1]},
    )
    values = np.full((4, 1, 4, 1, 1), 2.0)
    values[0, 0, 2] = 5.0      # sampled member 2 in 1980
    values[0, 0, 3] = np.nan   # sampled member 3 missing in 1980
    right = xr.DataArray(values, dims=("Y", "L", "M", "lat", "lon"),
                         coords={**coords, "M": [0, 1, 2, 3]})

    result = finite_ensemble_rmse_comparison_memorysafe(
        left, right, n_iterations=1, member_indices=[[2, 3]])

    # 1980 keeps member 2 (5.0) instead of dropping the whole year.
    expected_right = np.sqrt((25.0 + 3 * 4.0) / 4)
    assert np.isclose(result["rmse_diff"].item(), 1.0 - expected_right)


def test_finite_ensemble_scores_both_systems_on_shared_finite_years():
    # Ensemble-mean errors [1, NaN, 1] vs [1, 100, 1]: the paired years agree,
    # so neither system may be preferred.
    coords = {"Y": [1980, 1981, 1982], "L": [3], "lat": [0.0], "lon": [0.0]}
    left_values = np.ones((3, 1, 2, 1, 1))
    left_values[1] = np.nan
    left = xr.DataArray(left_values, dims=("Y", "L", "M", "lat", "lon"),
                        coords={**coords, "M": [0, 1]})
    right_values = np.ones((3, 1, 4, 1, 1))
    right_values[1] = 100.0
    right = xr.DataArray(right_values, dims=("Y", "L", "M", "lat", "lon"),
                         coords={**coords, "M": [0, 1, 2, 3]})

    result = finite_ensemble_rmse_comparison_memorysafe(left, right, n_iterations=5, seed=1)

    assert result["prob_left_lower_rmse"].item() == 0.5
    assert result["rmse_diff"].item() == 0.0
    assert result["left_better"].item() == 0.0
