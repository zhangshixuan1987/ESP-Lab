import cftime
import numpy as np
import pytest
import xarray as xr

from esp_lab import probabilistic_skill as ps
from esp_lab import stats
from workflows.leadtime_skill import probabilistic_skill as workflow
from workflows.leadtime_skill.regional_prob import run_regional_probabilistic_skill


def _forecast(values):
    values = np.asarray(values, dtype="f8")
    ny, nl, nm = values.shape[:3]
    return xr.DataArray(
        values.reshape(ny, nl, nm, 1, 1), dims=ps.FORECAST_DIMS,
        coords={"Y": np.arange(1980, 1980 + ny), "L": np.arange(nl) * 3 + 3, "M": np.arange(nm),
                "lat": [0.0], "lon": [0.0]},
    )


def _observed(values):
    values = np.asarray(values, dtype="f8")
    ny, nl = values.shape
    return xr.DataArray(
        values.reshape(ny, nl, 1, 1), dims=ps.OBSERVATION_DIMS,
        coords={"Y": np.arange(1980, 1980 + ny), "L": np.arange(nl) * 3 + 3, "lat": [0.0], "lon": [0.0]},
    )


_REGIONAL_YEARS = (1980, 1985)
_REGIONAL_CLIMATOLOGY = (1981, 2010)
_REGIONAL_SYSTEMS = {"Control": "control", "Experiment": "experiment"}
_REGIONAL_FIGURE_SETTINGS = {
    "font_size": 10, "line_width": 2.5, "marker_size": 4.0, "col_width": 5.0, "row_height": 2.0,
    "top_inches": 0.45, "bottom_inches": 0.55, "legend_inches": 0.3, "dpi": 120,
}


def _write_regional_caches(root):
    """Two systems' 1d per-year score caches for May starts, one grid cell."""
    years, climatology_years, systems = _REGIONAL_YEARS, _REGIONAL_CLIMATOLOGY, _REGIONAL_SYSTEMS
    base = np.arange(6.0)[:, None]
    for label, bias in (("Control", 1.0), ("Experiment", 0.1)):
        scores = ps.compute_probabilistic_scores(
            _forecast(base[:, :, None] + [-0.5, 0.0, 0.5] + bias), _observed(base), min_years=3,
        )
        path = workflow.probabilistic_skill_path(
            root, systems[label], "atm", "TS", 5, years=years,
            climatology_years=climatology_years, grid="5x5deg", detrend=True,
        )
        path.parent.mkdir(parents=True)
        scores.assign_attrs(
            probabilistic_skill_version=workflow.PROB_SKILL_VERSION, min_years="3",
            lat_min_abs="none", member_subsets="none",
        ).to_netcdf(path)


def _run_regional(root, figure_dir, save, **kwargs):
    return run_regional_probabilistic_skill(
        realm="atm", field="TS", field_label="surface temperature", reference_label="ERA5", grid="5x5deg",
        systems=_REGIONAL_SYSTEMS, system_coverage={}, member_subsets={}, diag_root=root, figure_dir=figure_dir,
        save_figure=save, years=_REGIONAL_YEARS, init_months=(5,), climatology_years=_REGIONAL_CLIMATOLOGY,
        detrend=True, min_years=3, regions={"box": {"bounds": (0, 10, -5, 5), "mask": None, "label": "Box"}},
        paired_difference_region="box", difference_control="Control", n_boot=8,
        figure_settings=_REGIONAL_FIGURE_SETTINGS, show=False, **kwargs,
    )


def test_regional_probabilistic_figures_read_only_1d_caches(tmp_path):
    root = tmp_path / "caches"
    _write_regional_caches(root)
    saved = {}

    def save(fig, path, **metadata):
        saved[path.name] = (fig, metadata)

    written = _run_regional(root, tmp_path / "figures", save)
    assert [path.name for path in written] == [
        "fig_regional_prob_atm_ts_box.png", "fig_atm_prob_ts_paired_difference_box.png",
    ]
    curves, metadata = saved[written[0].name]
    delta, _ = saved[written[1].name]
    assert metadata["metric"] == "regional_prob_skill" and metadata["dpi"] == 120
    assert "reference ERA5" in metadata["caption"]
    assert curves.axes[0].lines[0].get_linewidth() == pytest.approx(2.5)
    assert delta.legends[0].get_texts()[0].get_text() == "Experiment − Control"


def test_regional_probabilistic_figures_apply_prepare_scores(tmp_path):
    # The hook (e.g. the 2b_ice polar-cap/weak-variability mask) runs on every loaded cache
    # before pooling: blanking every cell leaves no scored start year.
    root = tmp_path / "caches"
    _write_regional_caches(root)
    seen = []

    def blank_all(ds):
        seen.append(ds.attrs.get("probabilistic_skill_version"))
        return ps.mask_by(ds, xr.zeros_like(ds["obs_std"], dtype=bool))

    with pytest.raises(ValueError, match="No valid scored start years"):
        _run_regional(root, tmp_path / "figures", lambda *a, **k: None, prepare_scores=blank_all)
    assert seen == [workflow.PROB_SKILL_VERSION] * 2


def test_paired_differences_pair_years_and_cells():
    # Same scores for both systems, except B misses one cell in one year and has an extra
    # start year: the paired difference must be exactly zero (same samples on both sides).
    rng = np.random.default_rng(0)
    ny, nl = 8, 2
    coords = {"Y": np.arange(1980, 1980 + ny), "L": [3, 6], "lat": [-10.0, 10.0], "lon": [0.0, 10.0]}
    dims = ("Y", "L", "lat", "lon")
    A = xr.Dataset({name: (dims, rng.uniform(0.1, 1.0, (ny, nl, 2, 2)))
                    for terms in ps.AREA_SUM_TERMS.values() for name in terms}, coords=coords)
    B = A.copy(deep=True)
    for term in ("rps", "crps", "total_var"):
        B[term][2, :, 0, 0] = np.nan          # one year, one cell missing in B only
    extra = B.isel(Y=[0]).assign_coords(Y=[1979])
    B = xr.concat([extra, B], dim="Y")      # B covers one more start year
    region = {"bounds": (0, 360, -90, 90), "mask": None, "label": "All"}
    out = workflow.paired_differences({("A", 5): A, ("B", 5): B}, [("A", "B")], region, n_boot=20)
    for metric, values in out[("A", "B", 5)].items():
        np.testing.assert_allclose(values, 0.0, atol=1e-12, err_msg=metric)
    jA, jB = workflow.jointly_valid(A, B)
    assert list(jA.Y.values) == list(A.Y.values) and bool(jA["rps"][2, 0, 0, 0].isnull())


def test_load_probabilistic_skill_rejects_different_sparse_years(tmp_path):
    kwargs = dict(years=(1980, 1985), climatology_years=(1981, 2010), grid="5x5deg", detrend=True)
    path = workflow.probabilistic_skill_path(tmp_path, "test", "atm", "TS", 5, n_years=3, **kwargs)
    path.parent.mkdir(parents=True)
    xr.Dataset(attrs={
        "probabilistic_skill_version": workflow.PROB_SKILL_VERSION, "min_years": "3", "lat_min_abs": "none",
        "member_subsets": "none", "initialization_years": "1980,1983,1985",
    }).to_netcdf(path)
    with pytest.raises(ValueError, match="initialization_years"):
        workflow.load_probabilistic_skill(
            tmp_path, "test", "atm", "TS", 5, **kwargs, min_years=3, init_years=(1980, 1982, 1985),
        )
    with pytest.raises(FileNotFoundError, match="Run 1d_atm"):
        workflow.load_probabilistic_skill(tmp_path, "test", "atm", "TS", 11, **kwargs, min_years=3)


def test_fair_crps_matches_pairwise_definition_with_missing_member():
    rng = np.random.default_rng(1)
    ens = rng.normal(size=(6, 4))
    ens[2, 1] = np.nan
    obs = rng.normal(size=4)
    got = ps._fair_crps_np(ens, obs)
    for j in range(4):
        x = ens[:, j][np.isfinite(ens[:, j])]
        m = x.size
        expected = np.abs(x - obs[j]).mean() - np.abs(x[:, None] - x[None]).sum() / (2 * m * (m - 1))
        assert got[j] == pytest.approx(expected)


def test_tercile_categories_leave_out_the_scored_year():
    obs = _observed(np.arange(4.0)[:, None])
    forecast = _forecast(np.repeat(np.arange(4.0)[:, None, None], 3, axis=2))
    terc = ps.tercile_scores(forecast, obs)
    # Other-year fractions below each year: 0, 1/3, 2/3, 1.
    np.testing.assert_array_equal(terc["o_below"].values.ravel(), [1, 0, 0, 0])
    np.testing.assert_array_equal(terc["o_above"].values.ravel(), [0, 0, 0, 1])
    # Members equal to the observation give the observed category with certainty.
    np.testing.assert_array_equal(terc["p_below"].values.ravel(), [1, 0, 0, 0])
    np.testing.assert_allclose(terc["rps"].values.ravel(), 0.0)
    assert ps.skill_score(terc["rps"], terc["rps_clim"]).item() == pytest.approx(1.0)


def test_tied_values_fall_in_the_middle_tercile_and_constant_cells_are_masked():
    obs = _observed(np.zeros((6, 1)))
    forecast = _forecast(np.zeros((6, 1, 4)))
    terc = ps.tercile_scores(forecast, obs)
    assert np.all(terc["p_below"] == 0) and np.all(terc["p_above"] == 0)
    assert np.all(terc["o_below"] == 0) and np.all(terc["o_above"] == 0)
    scores = ps.compute_probabilistic_scores(forecast, obs, min_years=3)
    assert scores["rps"].isnull().all() and int(scores["n_years"].max()) == 0


def test_november_start_pairs_seasons_across_the_new_year():
    months = [(y, m) for y in range(1980, 1984) for m in (1, 4, 7, 10)]
    obs = xr.DataArray(
        [100 * y + m for y, m in months], dims="time",
        coords={"time": [cftime.DatetimeNoLeap(y, m, 15) for y, m in months]},
    )
    years = [1980, 1981]
    time = xr.DataArray(
        [[cftime.DatetimeNoLeap(y + 1, 1, 15), cftime.DatetimeNoLeap(y + 1, 4, 15)] for y in years],
        dims=("Y", "L"), coords={"Y": ["1980110100", "1981110100"], "L": [3, 6]},
    )
    aligned = ps.align_observations_to_hindcast(obs, time, is_anomaly=True)
    np.testing.assert_array_equal(aligned.values, [[198101, 198104], [198201, 198204]])
    anomaly = ps.align_observations_to_hindcast(obs, time, climatology_years=(1981, 1982))
    np.testing.assert_allclose(anomaly.values, [[-50, -50], [50, 50]])


def test_detrended_ensemble_keeps_spread_and_reproduces_compute_skill_seasonal_acc():
    rng = np.random.default_rng(7)
    ny, nm = 15, 5
    years = np.arange(1980, 1980 + ny)
    signal = rng.normal(size=(ny, 2, 2, 2)) + 0.1 * years[:, None, None, None]
    model = xr.DataArray(
        signal[:, :, None] + 0.05 * years[:, None, None, None, None] + rng.normal(size=(ny, 2, nm, 2, 2)),
        dims=ps.FORECAST_DIMS,
        coords={"Y": years, "L": [3, 6], "M": np.arange(nm), "lat": [0.0, 5.0], "lon": [0.0, 5.0]},
    )
    time = xr.DataArray(
        [[cftime.DatetimeNoLeap(y, 7, 15), cftime.DatetimeNoLeap(y, 10, 15)] for y in years],
        dims=("Y", "L"), coords={"Y": years, "L": [3, 6]},
    )
    obs_values = signal + 0.5 * rng.normal(size=signal.shape)
    obs = xr.DataArray(
        obs_values.reshape(ny * 2, 2, 2), dims=("time", "lat", "lon"),
        coords={"time": [cftime.DatetimeNoLeap(y, m, 15) for y in years for m in (7, 10)],
                "lat": [0.0, 5.0], "lon": [0.0, 5.0]},
    )
    aligned = ps.align_observations_to_hindcast(obs, time, climatology_years=(1981, 1990))
    Fa, Oa = ps.detrend_ensemble(model, aligned)
    np.testing.assert_allclose(Fa.var("M", ddof=1), model.var("M", ddof=1))
    scores = ps.compute_probabilistic_scores(Fa, Oa, min_years=3)
    reference = stats.compute_skill_seasonal(
        model.transpose("Y", "L", "M", "lat", "lon"), time, obs, 1981, 1990, nleads=2, detrend=True,
    )
    np.testing.assert_allclose(scores["acc"].values, reference["corr"].values, atol=1e-10)


def test_pooled_roc_is_exact_for_mixed_ensemble_sizes():
    prob = xr.DataArray([0.1, 0.3, 0.3, 0.5, 0.65, 0.9], dims="case")
    event = xr.DataArray([0, 0, 1, 0, 1, 1], dims="case")
    pooled = ps.roc_area_pooled(prob, event, dims=("case",))
    per_point = ps.roc_area_map(prob, event, dim="case")["roc_area"]
    assert float(pooled) == pytest.approx(float(per_point))
    # Event 0.3 beats 0.1 and ties 0.3; events 0.65 and 0.9 beat all three non-events.
    assert float(pooled) == pytest.approx(7.5 / 9)


def test_area_skill_from_yearly_sums_matches_weighted_skill_score():
    rng = np.random.default_rng(3)
    shape = (8, 2, 3, 4)
    coords = {"Y": np.arange(8), "L": [3, 6], "lat": [-30.0, 0.0, 30.0], "lon": np.arange(4) * 90.0}
    scores = xr.Dataset({
        name: (ps.OBSERVATION_DIMS, rng.random(shape) + 0.1)
        for name in ("rps", "rps_clim", "crps", "crps_clim", "total_var", "se")
    }, coords=coords)
    scores["rps"][0, 0, 0, 0] = np.nan
    weights = np.cos(np.deg2rad(scores["lat"])) * xr.ones_like(scores["lon"])
    sums = ps.yearly_area_sums(scores, weights)
    expected = ps.skill_score(scores["rps"], scores["rps_clim"], dims=("Y", "lat", "lon"), weights=weights)
    np.testing.assert_allclose(ps.area_skill(sums, "rpss"), expected)
    same = ps.paired_bootstrap(lambda s: ps.area_skill(s, "rpss"), sums, sums, n=50)
    np.testing.assert_allclose(same, 0.0, atol=1e-12)


def test_verification_rank_needs_every_member():
    forecast = _forecast([[[1.0, 2.0, 3.0]], [[1.0, np.nan, 3.0]]])
    obs = _observed([[0.0], [2.0]])
    rank = ps.verification_rank(forecast, obs)
    assert rank.isel(Y=0).item() == 0 and np.isnan(rank.isel(Y=1).item())
    np.testing.assert_array_equal(ps.rank_histogram(rank, 3), [1, 0, 0, 0])


def test_member_subsets_are_distinct_and_reproducible():
    draws = ps.member_subsets(20, 10, 10, seed=3)
    assert len({tuple(d) for d in draws}) == 10 and all(len(d) == 10 for d in draws)
    assert [tuple(d) for d in draws] == [tuple(d) for d in ps.member_subsets(20, 10, 10, seed=3)]
    with pytest.raises(ValueError):
        ps.member_subsets(10, 10, 2)


def test_subset_scores_pool_fair_terms_and_average_roc_areas():
    rng = np.random.default_rng(5)
    forecast = _forecast(rng.normal(size=(15, 2, 8)) + np.arange(15)[:, None, None] * 0.1)
    obs = _observed(np.arange(15)[:, None] * 0.1 + rng.normal(size=(15, 2)))
    per_draw = [ps.compute_probabilistic_scores(forecast.isel(M=idx), obs, min_years=3)
                for idx in ps.member_subsets(8, 4, 3)]
    stacked = xr.concat(per_draw, dim=ps.SUBSET_DIM)
    weights = xr.ones_like(obs.isel(Y=0, L=0, drop=True))
    pooled = ps.pooled_scores(stacked, weights)
    rps, ref = (xr.concat([d[v] for d in per_draw], "Y") for v in ("rps", "rps_clim"))
    np.testing.assert_allclose(pooled["rpss"], 1 - rps.mean(("Y", "lat", "lon")) / ref.mean(("Y", "lat", "lon")))
    roc = np.mean([ps.roc_area_pooled(d["p_above"], d["o_above"]).values for d in per_draw], axis=0)
    np.testing.assert_allclose(pooled["rocss_above"], 2 * roc - 1)
    maps = ps.score_maps(stacked)
    assert ps.SUBSET_DIM not in maps.dims
    np.testing.assert_allclose(maps["rpss"].squeeze(), pooled["rpss"])


def _write_prepared(folder, years, month=2):
    folder.mkdir(parents=True, exist_ok=True)
    name = (f"Reanalysis_init{month:02d}_PSL_seasonal_anomaly_y{years[0]}-{years[-1]}_ny{len(years)}"
            "_clim_1981_2010_m10_l8_5x5deg_skill_v1.nc")
    xr.Dataset(coords={"Y": [f"{y}{month:02d}0100" for y in years]}).to_netcdf(folder / name)
    return folder / name


def test_find_model_input_picks_the_cache_holding_every_sparse_start_year(tmp_path):
    from esp_lab.paths import leadtime_acc_dir
    from workflows.leadtime_skill import probabilistic_skill as prob_skill

    folder = leadtime_acc_dir("Reanalysis", "prepared_skill", "atm", "PSL", root=tmp_path)
    _write_prepared(folder, list(range(1980, 2016, 5)))  # stale every-5-years cache, same span
    sixteen = [1980, 1982, 1985, 1987, 1988, 1990, 1991, 1995, 1997, 1998, 2000, 2005, 2007, 2009, 2010, 2015]
    wanted = _write_prepared(folder, sixteen)
    kwargs = dict(years=(1980, 2018), climatology_years=(1981, 2010), grid="5x5deg")

    assert prob_skill.find_model_input([tmp_path], "Reanalysis", "atm", "PSL", 2,
                                       init_years=sixteen, **kwargs) == wanted
    with pytest.raises(FileNotFoundError, match="start years"):
        prob_skill.find_model_input([tmp_path], "Reanalysis", "atm", "PSL", 2,
                                    init_years=sixteen + [2016], **kwargs)


def test_land_probabilistic_identity_follows_reference_preparation():
    """A changed land reference preparation (same raw files) must rebuild 1d scores."""
    from esp_lab import land_input_cache
    from workflows.leadtime_skill.probabilistic_skill import _input_identity

    common = dict(
        field="TWS", source_kind="reference", source_name="C3S_TWSA",
        source_data_identity="sha256:raw-files", initialization_years=(1980, 2018),
        climatology_years=(1981, 2010), ensemble_members=["EN00"], monthly_nlead=24,
        target_grid_name="5x5deg", regridding_method="conservative",
        output_units="mm", reference_is_anomaly=True,
    )
    before = land_input_cache.expected_attrs(
        **common, reference_conversion={"scale": 1.0, "offset": 0.0})
    after = land_input_cache.expected_attrs(
        **common, reference_conversion={
            "scale": 1.0, "offset": 0.0, "nominal_month_overrides": '{"2011-10-31":"2011-11"}'})
    stored = {**before, "history": "rewritten", "date_created": "today"}

    assert _input_identity("lnd", before, observation=True) != _input_identity(
        "lnd", after, observation=True)
    # Only the preparation contract counts, not incidental file attributes.
    assert _input_identity("lnd", stored, observation=True) == _input_identity(
        "lnd", before, observation=True)
    # Other realms keep the identity their preparation step records.
    assert _input_identity("atm", {"observation_data_identity": "x"}, observation=True) == "x"


def test_lead_season_labels_follow_native_leads_when_seasons_are_dropped():
    from esp_lab.leadtime_plot_utils import seasonal_label
    from workflows.leadtime_skill import probabilistic_figures as figures

    data = xr.Dataset(coords={"L": [9, 12, 21, 24]})   # e.g. snow: seasons 1-2, 5-6 dropped
    ticks = figures.lead_season_ticks(data, 11)

    assert [tick.split(":")[0] for tick in ticks] == ["3", "4", "7", "8"]
    assert ticks[0] == f"3:{seasonal_label(11, 7)}"
    assert figures.lead_season(3) == 1
