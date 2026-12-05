import cftime
import numpy as np
import pytest
import xarray as xr

from esp_lab import probabilistic_skill as ps
from esp_lab import stats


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
