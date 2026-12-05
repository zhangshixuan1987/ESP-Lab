import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from esp_lab import sample_size_skill as sss, stats
from workflows.diagnostics import sample_size as ss


def _synthetic(n_years=12, n_members=5, seed=0):
    rng = np.random.default_rng(seed)
    years = np.arange(1980, 1980 + n_years)
    leads = [1, 2]
    months = {1: 7, 2: 10}
    signal = rng.normal(size=(n_years, len(leads), 2, 3)) + 0.05 * (years - 1980)[:, None, None, None]
    model = signal[:, :, None] + rng.normal(scale=0.8, size=(n_years, len(leads), n_members, 2, 3))
    mod = xr.DataArray(
        model, dims=("Y", "L", "M", "lat", "lon"),
        coords={"Y": [f"{y}050100" for y in years], "L": leads, "M": range(n_members),
                "lat": [-10.0, 10.0], "lon": [0.0, 120.0, 240.0]},
    )
    valid_time = xr.DataArray(
        np.asarray([[cftime.DatetimeNoLeap(y, months[l], 15) for l in leads] for y in years], dtype=object),
        dims=("Y", "L"), coords={"Y": mod.Y, "L": leads},
    )
    obs_times = [cftime.DatetimeNoLeap(y, m, 15) for y in years for m in (7, 10)]
    obs_values = np.stack([signal[i, j] + rng.normal(scale=0.5, size=(2, 3))
                           for i in range(n_years) for j in range(len(leads))])
    obs = xr.DataArray(obs_values, dims=("time", "lat", "lon"),
                       coords={"time": obs_times, "lat": mod.lat, "lon": mod.lon})
    return mod, valid_time, obs


@pytest.mark.parametrize("detrend", [True, False])
def test_full_sample_scores_match_compute_skill_seasonal(detrend):
    mod, valid_time, obs = _synthetic()
    reference = stats.compute_skill_seasonal(
        mod, valid_time, obs, nleads=2, detrend=detrend, is_anomaly=True
    ).compute()
    obs_at = sss.observations_at_valid_time(obs, valid_time)
    scores = sss.year_subset_scores(
        mod.mean("M"), obs_at, np.ones((1, mod.sizes["Y"])), detrend=detrend
    ).isel(draw=0)

    np.testing.assert_allclose(scores.acc.values, reference.corr.values, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(scores.nrmse.values, reference.rmse.values, rtol=1e-10, atol=1e-12)


def test_year_subsets_score_each_subset_like_a_direct_call():
    mod, valid_time, obs = _synthetic()
    obs_at = sss.observations_at_valid_time(obs, valid_time)
    weights = sss.random_subsets(mod.sizes["Y"], 6, 4, np.random.default_rng(1))
    scores = sss.year_subset_scores(mod.mean("M"), obs_at, weights, detrend=True, batch=3)
    for draw in range(len(weights)):
        keep = np.flatnonzero(weights[draw])
        direct = stats.compute_skill_seasonal(
            mod.isel(Y=keep), valid_time.isel(Y=keep), obs, nleads=2, detrend=True, is_anomaly=True
        ).compute()
        np.testing.assert_allclose(scores.acc.isel(draw=draw).values, direct.corr.values, atol=1e-9)
    assert int(scores.n.max()) == 6


def test_member_subsets_with_all_members_equal_full_ensemble():
    mod, valid_time, obs = _synthetic()
    obs_at = sss.observations_at_valid_time(obs, valid_time)
    full = sss.year_subset_scores(mod.mean("M"), obs_at, np.ones((1, mod.sizes["Y"])), detrend=True)
    members = sss.member_subset_scores(
        mod.transpose("Y", "M", ...), obs_at, np.ones((1, mod.sizes["M"])), detrend=True
    )
    np.testing.assert_allclose(members.acc.values, full.acc.values, rtol=1e-12)
    one_member = sss.member_subset_scores(
        mod.transpose("Y", "M", ...), obs_at, np.eye(mod.sizes["M"]), detrend=True
    )
    assert one_member.sizes["draw"] == mod.sizes["M"]


def test_climatology_from_all_years_has_no_bias_and_keeps_acc():
    mod, valid_time, obs = _synthetic()
    obs_at = sss.observations_at_valid_time(obs, valid_time)
    full = sss.climatology_subset_scores(
        mod.transpose("Y", "M", ...), obs_at, np.ones((1, mod.sizes["Y"]))
    ).isel(draw=0)
    np.testing.assert_allclose(full.bias.values, 0.0, atol=1e-12)
    np.testing.assert_allclose(full.clim_error.values, 0.0, atol=1e-12)
    raw = sss.year_subset_scores(mod.mean("M"), obs_at, np.ones((1, mod.sizes["Y"])), detrend=False)
    # A constant shift per lead and point leaves ACC unchanged.
    np.testing.assert_allclose(full.acc.values, raw.acc.isel(draw=0).values, rtol=1e-10)


def test_cross_validated_climatology_is_leave_one_out_at_n_minus_one():
    mod, valid_time, obs = _synthetic()
    obs_at = sss.observations_at_valid_time(obs, valid_time)
    n = mod.sizes["Y"]
    weights = sss.cross_validated_subsets(n, n - 1, 50, np.random.default_rng(3))
    assert weights.shape == (1, n, n) and np.all(np.diagonal(weights[0]) == 0)
    scores = sss.climatology_subset_scores(mod.transpose("Y", "M", ...), obs_at, weights).isel(draw=0)

    fmean, obsv = mod.mean("M").values, obs_at.values
    total_f, total_o = fmean.sum(0), obsv.sum(0)
    fa = fmean - (total_f - fmean) / (n - 1)       # each year minus the mean of the others
    oa = obsv - (total_o - obsv) / (n - 1)
    rmse = np.sqrt(((fa - oa) ** 2).mean(0))
    np.testing.assert_allclose(scores.nrmse.values, rmse / oa.std(0), rtol=1e-10)
    np.testing.assert_allclose(scores.rmse.values, rmse, rtol=1e-10)
    one = sss.climatology_subset_scores(
        mod.transpose("Y", "M", ...), obs_at, sss.cross_validated_subsets(n, 1, 200, np.random.default_rng(5))
    )
    # A one-year climatology inflates the cross-validated RMSE (not the nRMSE) by ~sqrt(2).
    assert float((one.rmse.median("draw") / scores.rmse).mean()) > 1.2
    assert int(scores.n.max()) == n

    few = sss.cross_validated_subsets(n, 3, 7, np.random.default_rng(4))
    assert few.shape == (7, n, n) and (few.sum(2) == 3).all()


def test_contiguous_subsets_are_blocks_around_the_target():
    n = 12
    rng = np.random.default_rng(7)
    for size in (1, 3, 6, n - 2):
        w = sss.contiguous_subsets(n, size, 40, rng)
        assert w.shape == (40, n, n) and (w.sum(2) == size).all()
        assert np.all(np.diagonal(w, axis1=1, axis2=2) == 0)
        with_target = w.copy()
        with_target[:, np.arange(n), np.arange(n)] = 1.0
        picked = np.argwhere(with_target)                       # (draw, target, year)
        for d, y in {(d, y) for d, y, _ in picked}:
            years = np.flatnonzero(with_target[d, y])
            assert years.max() - years.min() == size              # one consecutive block
    loo = sss.contiguous_subsets(n, n - 1, 40, rng)
    assert loo.shape == (1, n, n)
    np.testing.assert_array_equal(loo[0], sss.cross_validated_subsets(n, n - 1, 1, rng)[0])
    # Edge years can only use blocks after (first year) or before (last year) them.
    w = sss.contiguous_subsets(n, 3, 20, rng)
    assert (w[:, 0, 1:4] == 1).all() and (w[:, -1, -4:-1] == 1).all()
    with pytest.raises(ValueError):
        sss.contiguous_subsets(n, n, 5, rng)


def test_random_subsets_enumerates_small_spaces():
    rng = np.random.default_rng(0)
    assert sss.random_subsets(5, 5, 100, rng).shape == (1, 5)
    assert sss.random_subsets(5, 2, 100, rng).shape == (10, 5)
    big = sss.random_subsets(30, 10, 50, rng)
    assert big.shape == (50, 30) and (big.sum(1) == 10).all()


def test_acc_critical_value_and_member_extrapolation():
    assert sss.acc_critical_value(10, 0.1, detrend=True) == pytest.approx(0.582, abs=2e-3)
    assert sss.acc_critical_value(10, 0.1, detrend=False) == pytest.approx(0.549, abs=2e-3)
    members = [1, 2, 3, 5, 8, 10]
    curve = sss.member_curve(0.6, 4.0, members)
    acc_inf, ratio = sss.fit_member_curve(members, curve)
    assert acc_inf == pytest.approx(0.6) and ratio == pytest.approx(4.0)
    assert sss.member_curve(acc_inf, ratio, [np.inf])[0] == pytest.approx(0.6)
    assert np.isnan(sss.fit_member_curve([1, 2], [-0.1, -0.2])[0])
    # A steep curve that the free fit would extrapolate past ACC = 1 is capped at 1.
    steep = [0.3, 0.42, 0.6, 0.7]
    assert np.polyfit(1 / np.array([1, 2, 5, 10]), 1 / np.array(steep) ** 2, 1)[1] < 1
    acc_inf, ratio = sss.fit_member_curve([1, 2, 5, 10], steep)
    assert acc_inf == 1.0 and ratio > 0
    assert np.all(sss.member_curve(acc_inf, ratio, [1, 10, np.inf]) <= 1.0)


def test_member_nrmse_fit_recovers_parameters_and_theory():
    members = [1, 2, 3, 5, 8, 10]
    curve = sss.member_nrmse_curve(0.9, 1.5, members)
    nrmse_inf, noise = sss.fit_member_nrmse_curve(members, curve)
    assert nrmse_inf == pytest.approx(0.9) and noise == pytest.approx(1.5)
    assert sss.member_nrmse_curve(nrmse_inf, noise, [np.inf])[0] == pytest.approx(0.9)
    assert np.isnan(sss.fit_member_nrmse_curve([1], [1.2])[0])
    # A negative free intercept is set to 0.
    assert sss.fit_member_nrmse_curve([1, 2, 4], [1.0, 0.5, 0.1])[0] == 0.0
    # The model is exact for scores computed from member subsets: nRMSE**2 is
    # linear in 1/M when the scores average over all subsets of each size.
    rng = np.random.default_rng(3)
    years, n_members = 30, 6
    signal = rng.standard_normal(years)
    obs = xr.DataArray(signal + 0.5 * rng.standard_normal(years), dims="Y",
                       coords={"Y": np.arange(1980, 1980 + years)})
    members = xr.DataArray(signal[:, None] + rng.standard_normal((years, n_members)), dims=("Y", "M"),
                           coords={"Y": obs.Y})
    from itertools import combinations
    mse = []
    for m in range(1, n_members + 1):
        weights = np.array([[1.0 if i in c else 0.0 for i in range(n_members)]
                            for c in combinations(range(n_members), m)])
        s = sss.member_subset_scores(members, obs, weights, detrend=False)
        mse.append(float((s.nrmse ** 2).mean()))
    x = 1.0 / np.arange(1, n_members + 1)
    assert np.allclose(np.polyval(np.polyfit(x, mse, 1), x), mse, rtol=1e-6)


def test_smallest_stable_size():
    sizes = [3, 5, 8, 12]
    assert sss.smallest_stable_size(sizes, [1.3, 1.08, 1.03, 1.0], [1.6, 1.15, 1.08, 1.0], 1.0, 0.05) == 8
    assert sss.smallest_stable_size(sizes, [1.3, 1.3, 1.3, 1.3], [2, 2, 2, 2], 1.0, 0.05) is None
    # Two-sided: a curve that dips below the reference is only stable once it is back within tolerance.
    dip = [0.9, 0.93, 0.97, 1.0]
    assert sss.smallest_stable_size(sizes, dip, dip, 1.0, 0.05) == 3
    assert sss.smallest_stable_size(sizes, dip, dip, 1.0, 0.05, lower=dip) == 8


def test_missing_values_are_excluded_pairwise():
    mod, valid_time, obs = _synthetic()
    obs_at = sss.observations_at_valid_time(obs, valid_time)
    gappy = obs_at.copy()
    gappy[2, 0, 0, 0] = np.nan
    scores = sss.year_subset_scores(mod.mean("M"), gappy, np.ones((1, mod.sizes["Y"])), detrend=True)
    keep = [i for i in range(mod.sizes["Y"]) if i != 2]
    direct = sss.year_subset_scores(
        mod.mean("M").isel(Y=keep), obs_at.isel(Y=keep), np.ones((1, len(keep))), detrend=True
    )
    assert float(scores.n.isel(draw=0, L=0, lat=0, lon=0)) == len(keep)
    np.testing.assert_allclose(
        scores.acc.isel(draw=0, L=0, lat=0, lon=0), direct.acc.isel(draw=0, L=0, lat=0, lon=0), atol=1e-10
    )


# ------------------------------------------------------------------------
# sample size workflow
# ------------------------------------------------------------------------


def _scores(n_draws=20, lat=(-10.0, 10.0, 50.0), lon=(0.0, 120.0)):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(n_draws, 2, len(lat), len(lon)))
    return xr.Dataset(
        {"acc": (("draw", "L", "lat", "lon"), data), "clim_error": (("draw", "L", "lat", "lon"), np.abs(data))},
        coords={"L": [3, 6], "lat": list(lat), "lon": list(lon)},
    )


def test_best_prefers_longest_record_inside_span_then_earlier_root():
    cands = [dict(y0=1980, y1=2011, ny=32, rank=1), dict(y0=1980, y1=1995, ny=16, rank=0),
             dict(y0=1980, y1=2018, ny=39, rank=1), dict(y0=1980, y1=2018, ny=39, rank=0)]
    assert ss._best(cands, (1980, 2018)) == dict(y0=1980, y1=2018, ny=39, rank=0)
    assert ss._best(cands, (1980, 1995))["ny"] == 16
    assert ss._best(cands, (1990, 1995)) is None


def test_reducer_area_means_and_rms_for_climatology_error():
    scores = _scores()
    reduce = ss.make_reducer({"Tropics": (-20, 20, "all"), "All": (-60, 80, "all")})
    out = scores.map(reduce)
    assert list(out.region.values) == ["Tropics", "All"]
    tropics = scores.acc.sel(lat=[-10.0, 10.0]).mean(("lat", "lon"))
    np.testing.assert_allclose(out.acc.sel(region="Tropics"), tropics)
    rms = np.sqrt((scores.clim_error.sel(lat=[-10.0, 10.0]) ** 2).mean(("lat", "lon")))
    np.testing.assert_allclose(out.clim_error.sel(region="Tropics"), rms)
    index = xr.Dataset({"acc": (("draw", "L"), np.ones((3, 2)))}, coords={"L": [3, 6]}).map(ss.make_reducer({}))
    assert list(index.region.values) == ["index"]


def test_summarize_rows_and_year_members_subset():
    reduced = _scores().map(ss.make_reducer({"All": (-60, 80, "all")}))
    rows = pd.DataFrame(ss.summarize(reduced, ["acc"], group="atm", field="TS", experiment="x", n_years=5))
    assert len(rows) == 2 and set(rows.columns) >= {"p05", "median", "p95", "lead", "region", "n_years"}
    assert (rows.p05 <= rows["median"]).all() and (rows["median"] <= rows.p95).all()

    members = xr.DataArray(np.zeros((4, 20)), dims=("Y", "M"))
    picked = ss.year_members(members, 10, seed=1)
    assert picked.sizes["M"] == 10 and ss.year_members(members, 10, seed=1).M.equals(picked.M)
    assert ss.year_members(members, 30, seed=1).sizes["M"] == 20


def test_plot_curves_writes_one_figure(tmp_path):
    table = pd.DataFrame([
        dict(group="sst", field="Nino3.4", experiment="E3SM-FOSIRL", metric="acc", region="index",
             lead=lead, n_years=n, p05=0.4, median=0.6, p95=0.8)
        for lead in (0, 1) for n in (5, 10)
    ])
    data = {"sst": {"Nino3.4": {"E3SM-FOSIRL": {"labels": ["JJA0", "SON0"]}}}}
    experiments = {"E3SM-FOSIRL": dict(label="E3SMv3-FOSIRL", color="black")}
    path = ss.plot_curves(table, data, "sst", "n_years", "ACC", "test", tmp_path / "fig.png", metric="acc",
                          experiments=experiments, plot_region={"sst": "index"}, plot_leads={"sst": [0, 1]}, show=False)
    assert path.is_file()
    assert ss.plot_curves(table, data, "atm", "n_years", "ACC", "t", tmp_path / "none.png", metric="acc",
                          experiments=experiments, plot_region={"atm": "x"}, plot_leads={"atm": [0]}, show=False) is None


def test_load_inputs_rejects_unknown_groups():
    with pytest.raises(ValueError, match="Unknown groups"):
        ss.load_inputs({"ocn": ["SST"]}, {}, read_roots=[])


def test_loaders_close_their_files(tmp_path):
    folder = tmp_path / "TAG" / "sst_index" / "timeseries"
    folder.mkdir(parents=True)
    path = folder / "TAG_init05_TS_y2000-2001_M24_Nino3.4SST_seas.nc"
    xr.Dataset({"sst": ("Y", [1.0, 2.0]), "time": ("Y", [0.0, 1.0])}).to_netcdf(path)

    sst, _, found = ss._sst_source({"tag": "TAG", "years": (2000, 2001)}, "Nino3.4", [tmp_path], 5)

    assert found == path
    xr.Dataset({"sst": ("Y", [3.0, 4.0])}).to_netcdf(path, mode="w")
    np.testing.assert_array_equal(sst, [1.0, 2.0])
