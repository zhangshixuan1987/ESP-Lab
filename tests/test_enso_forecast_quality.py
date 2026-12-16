import numpy as np
import pandas as pd
import pytest
import xarray as xr

from workflows.diagnostics import enso_forecast_quality as efq


def _archive(n_years=20, n_members=10, seed=0, damp=(1.0, 0.5), noise=(0.5, 0.5)):
    """Synthetic archive: obs signal plus lead-dependent drift; strategy 2 is damped."""
    rng = np.random.default_rng(seed)
    years = np.arange(1980, 1980 + n_years)
    leads = np.arange(24)
    signal = rng.normal(size=(2, n_years, 24))                      # init_month, year, lead
    raw = np.empty((2, 2, n_years, n_members, 24))
    for s in range(2):
        drift = 0.05 * (s + 1) * leads
        raw[s] = (damp[s] * signal[:, :, None] + drift
                  + rng.normal(scale=noise[s], size=(2, n_years, n_members, 24)) + 27.0)
    coords = dict(strategy=list(efq.STRATEGIES), init_month=[5, 11], init_year=years,
                  member=[f"EN{i:02d}" for i in range(n_members)], lead=leads)
    raw = xr.DataArray(raw, dims=list(coords), coords=coords, name="nino34")
    obs = xr.DataArray(signal + 27.0 + 0.3 * rng.normal(size=signal.shape),
                       dims=("init_month", "init_year", "lead"),
                       coords=dict(init_month=[5, 11], init_year=years, lead=leads))
    rows = []
    for s in efq.STRATEGIES:
        for m in (5, 11):
            for f in years:
                for y in years:
                    role = "verify" if y == f else ("excluded" if abs(int(y) - int(f)) == 1 else "train")
                    rows.append(dict(fold_year=f, strategy=s, init_month=m, init_year=y, role=role))
    pred = xr.DataArray(rng.normal(size=(2, n_years, 2)), dims=("init_month", "init_year", "predictor"),
                        coords=dict(init_month=[5, 11], init_year=years, predictor=["S0", "H0"]))
    return dict(raw=raw, obs=obs, membership=pd.DataFrame(rows), predictors=pred)


def test_calibration_recovers_slope_and_spread():
    rng = np.random.default_rng(1)
    obs = rng.normal(size=2000)
    mean = 0.5 * obs                                  # damped mean: slope a = 2 corrects it
    members = mean[:, None] + rng.normal(scale=0.2, size=(2000, 10))
    a, b = efq.calibration_coefficients(members - members.mean(), obs - obs.mean())
    assert a == pytest.approx(2.0 / (1 + 0.04 / 10 / 0.25), rel=0.05)
    cal = efq.apply_calibration(members, a, b)
    resid = obs - cal.mean(1)
    assert (1 + 1 / 10) * cal.var(1, ddof=1).mean() == pytest.approx(resid.var(ddof=1), rel=0.05)


def test_heldout_uses_training_mean_only():
    arch = _archive()
    ds = efq.heldout_forecasts(arch, "May→JJA")
    train = efq.fold_roles(arch["membership"], "FOSIR", 5)[1990]
    raw = arch["raw"].sel(strategy="FOSIR", init_month=5)
    clim = raw.sel(init_year=train).mean(("init_year", "member"))
    expect = (raw.sel(init_year=1990) - clim).sel(lead=[1, 2, 3]).mean("lead")
    got = ds["fc"].sel(version="clim", strategy="FOSIR", year=1990)
    np.testing.assert_allclose(got.values, expect.values)
    assert ds["n_train"].sel(version="clim", strategy="FOSIR", year=1990) == len(train)
    assert (ds["a"].sel(version="clim") == 1).all()


def test_fold_roles_rejects_bad_fold():
    arch = _archive(n_years=6)
    mem = arch["membership"].copy()
    mem.loc[(mem.fold_year == 1982) & (mem.init_year == 1983), "role"] = "verify"
    with pytest.raises(ValueError, match="fold 1982"):
        efq.fold_roles(mem, "FOSIR", 5)


def test_damped_strategy_has_same_acc_lower_sd_ratio_and_calibration_removes_it():
    arch = _archive(n_years=39, damp=(1.0, 0.4), noise=(0.2, 0.08))
    terms = efq.yearly_terms(efq.heldout_forecasts(arch, "Nov→DJF"))
    sc = efq.aggregate_scores(terms)
    acc = sc["acc"].sel(version="clim")
    assert abs(float(acc.sel(strategy="FOSIR") - acc.sel(strategy="Reanalysis"))) < 0.1
    sd = sc["sd_ratio"].sel(version="clim")
    assert float(sd.sel(strategy="Reanalysis")) < 0.6 < float(sd.sel(strategy="FOSIR"))
    cal = sc["sd_ratio"].sel(version="cal")
    assert abs(float(cal.sel(strategy="FOSIR") - cal.sel(strategy="Reanalysis"))) < 0.25


def test_reliable_ensemble_coverage_and_spread_error():
    rng = np.random.default_rng(3)
    n, M = 4000, 10
    centre = rng.normal(size=n)
    fc = centre[:, None] + rng.normal(size=(n, M))
    obs = centre + rng.normal(size=n)
    ds = xr.Dataset(dict(fc=(("year", "member"), fc), obs=("year", obs),
                         fc_lo=-0.5, fc_hi=0.5, obs_lo=-0.5, obs_hi=0.5, crps_clim=("year", np.ones(n))),
                    coords=dict(year=np.arange(n)))
    t = efq.yearly_terms(ds)
    sc = efq.aggregate_scores(t)
    assert float(sc["coverage"]) == pytest.approx((M - 1) / (M + 1), abs=0.02)
    assert float(sc["spread_error"]) == pytest.approx(1.0, abs=0.04)
    hist = np.bincount(t["rank"].values.astype(int), minlength=M + 1) / n
    assert np.abs(hist - 1 / (M + 1)).max() < 0.02


def test_identical_strategies_give_zero_paired_differences():
    arch = _archive()
    arch["raw"].loc[dict(strategy="Reanalysis")] = arch["raw"].sel(strategy="FOSIR").values
    terms = {"May→DJF": efq.yearly_terms(efq.heldout_forecasts(arch, "May→DJF"))}
    table = efq.score_table(terms, n_draws=200, block=3)
    assert np.allclose(table["diff"], 0) and np.allclose(table[["diff_p5", "diff_p95"]], 0)
    cls = efq.classify_targets(table)
    assert cls.acc_status.iloc[0] == "comparable"
    assert cls.quality_differences_excluding_0.iloc[0] == "none"


def test_block_indices_keep_runs_together():
    idx = efq.block_indices(39, 50, 3, seed=2)
    assert idx.shape == (50, 39) and idx.min() >= 0 and idx.max() <= 38
    assert (np.diff(idx[:, :3], axis=1) == 1).all()


def test_vectorized_draws_match_single_draws():
    arch = _archive()
    t = efq.yearly_terms(efq.heldout_forecasts(arch, "Nov→JJA"))
    idx = efq.block_indices(t.sizes["year"], 4, 3)
    many = efq.aggregate_scores(t, idx)
    for k in range(4):
        one = efq.aggregate_scores(t, idx[k])
        xr.testing.assert_allclose(many.isel(draw=k), one)


def test_initial_state_regression_finds_planted_dependence():
    arch = _archive(n_years=39)
    t = efq.yearly_terms(efq.heldout_forecasts(arch, "Nov→JJA"))
    p = arch["predictors"].sel(init_month=11)
    h = ((p.sel(predictor="H0") - p.sel(predictor="H0").mean()) / p.sel(predictor="H0").std()).values
    t["err"].loc[dict(strategy="FOSIR")] = t["err"].sel(strategy="Reanalysis").values + 0.8 * h
    reg = efq.initial_state_regression(t, arch["predictors"], 11, efq.block_indices(39, 200, 3))
    d = reg[(reg.series == "FOSIR - Reanalysis") & (reg.version == "clim")].set_index("predictor")
    assert d.loc["H0", "beta"] == pytest.approx(0.8, abs=1e-8)
    assert abs(d.loc["S0", "beta"]) < 1e-8
    assert d.loc["H0", "p5"] > 0.5


def test_mse_decomposition_is_exact():
    arch = _archive(n_years=39, damp=(1.0, 0.4))
    sc = efq.aggregate_scores(efq.yearly_terms(efq.heldout_forecasts(arch, "May→DJF")))
    parts = sc["nmse_bias"] + sc["nmse_amp"] + sc["nmse_corr"]
    xr.testing.assert_allclose(parts, sc["nmse"])
    sd_o = sc["rmse"] / np.sqrt(sc["nmse"])
    assert np.all(sd_o > 0)


def test_probability_terms_are_consistent():
    arch = _archive(n_years=39)
    t = efq.yearly_terms(efq.heldout_forecasts(arch, "Nov→DJF"))
    np.testing.assert_allclose((t.p_cold + t.p_neutral + t.p_warm).values, 1)
    np.testing.assert_allclose((t.o_cold + t.o_neutral + t.o_warm).values, 1)
    np.testing.assert_allclose((t.below_min + t.inside + t.above_max).values, 1)
    assert float(t.sharpness.min()) >= 0 and float(t.sharpness.max()) <= 2 / 3 + 1e-12
    # Two-category RPS of ordered terciles equals the cold plus not-warm cumulative Brier terms.
    M = t.attrs["n_members"]
    c2, k2 = 1 - t.p_warm, 1 - t.o_warm
    np.testing.assert_allclose((t.bs_cold + (c2 - k2) ** 2 - c2 * (1 - c2) / (M - 1)).values, t.rps.values)


def test_climatological_probabilities_have_zero_sharpness_and_bss():
    n, M = 300, 9
    rng = np.random.default_rng(5)
    obs = rng.normal(size=n)
    fc = np.tile(np.r_[-1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], (n, 1))   # 3 members per tercile
    ds = xr.Dataset(dict(fc=(("year", "member"), fc), obs=("year", obs), fc_lo=-0.5, fc_hi=0.5,
                         obs_lo=np.quantile(obs, 1 / 3), obs_hi=np.quantile(obs, 2 / 3),
                         crps_clim=("year", np.ones(n))), coords=dict(year=np.arange(n)))
    t = efq.yearly_terms(ds)
    sc = efq.aggregate_scores(t)
    assert float(sc.sharpness) == pytest.approx(0, abs=1e-12)
    # Fair Brier of exact 1/3 from 9 members is (1/3-o)^2 - (2/9)/8, slightly below the reference.
    assert float(sc.bss_warm) == pytest.approx(1 - (2 / 9 - 1 / 36) / (2 / 9), abs=0.02)


def test_reliability_table_counts_and_bins():
    arch = _archive(n_years=39)
    t = efq.yearly_terms(efq.heldout_forecasts(arch, "May→DJF"))
    rel = efq.reliability_table(t, "warm")
    assert set(rel.groupby(["version", "strategy"]).n.sum()) == {39}
    ok = rel.dropna(subset=["obs_freq"])
    assert ((ok.lo <= ok.obs_freq + 1e-12) & (ok.obs_freq <= ok.hi + 1e-12)).all()
    assert rel.bin.iloc[-1].endswith("]")


@pytest.mark.parametrize("variant_mode", ["mean", "trend", "regime"])
def test_fold_climatology_modes(variant_mode):
    years = np.arange(1980, 2019)
    vals = 0.1 * (years - 1980)[:, None] + np.zeros((len(years), 3))
    da = xr.DataArray(vals, dims=("init_year", "lead"), coords=dict(init_year=years, lead=[0, 1, 2]))
    train = years[years != 2005]
    at_y, at_train, used = efq.fold_climatology(da, train, 2005, variant_mode)
    if variant_mode == "trend":
        np.testing.assert_allclose(at_y.values, 2.5)                 # a linear trend is removed exactly
        np.testing.assert_allclose((da.sel(init_year=used) - at_train).values, 0, atol=1e-12)
    elif variant_mode == "regime":
        assert used.min() >= efq.SPLIT_YEAR
        np.testing.assert_allclose(at_y.values, da.sel(init_year=used).mean("init_year").values)
    else:
        assert len(used) == len(train)


def test_standardized_error_of_reliable_ensemble_has_unit_variance():
    rng = np.random.default_rng(7)
    n, M = 4000, 10
    centre = rng.normal(size=n)
    fc = centre[:, None] + rng.normal(size=(n, M))
    obs = centre + rng.normal(size=n)
    ds = xr.Dataset(dict(fc=(("year", "member"), fc), obs=("year", obs), fc_lo=-0.5, fc_hi=0.5,
                         obs_lo=-0.5, obs_hi=0.5, crps_clim=("year", np.ones(n))), coords=dict(year=np.arange(n)))
    z = efq.yearly_terms(ds)["zerr"].values
    # The per-year spread comes from M members, so z is Student-t with M - 1 degrees of freedom.
    assert abs(z.mean()) < 0.05 and z.std() == pytest.approx(np.sqrt((M - 1) / (M - 3)), abs=0.04)


def test_interval_score_terms():
    # Hand example: members 1..10, obs below, inside and above the inner (2nd..9th) interval.
    fc = xr.DataArray(np.tile(np.arange(1.0, 11.0), (3, 1)), dims=("year", "member"))
    obs = xr.DataArray([0.0, 5.0, 12.0], dims="year")
    inner = efq.interval_terms(fc, obs, 2)
    alpha = 4 / 11
    np.testing.assert_allclose(inner["width"], 7.0)
    np.testing.assert_allclose(inner["pen"], [2 / alpha * 2.0, 0.0, 2 / alpha * 3.0])
    np.testing.assert_array_equal(inner["inside"], [0, 1, 0])
    assert inner["nominal"] == pytest.approx(7 / 11)
    rng_ = efq.interval_terms(fc, obs, 1)
    np.testing.assert_allclose(rng_["width"], 9.0)
    np.testing.assert_allclose(rng_["pen"], [2 / (2 / 11) * 1.0, 0.0, 2 / (2 / 11) * 2.0])
    with pytest.raises(ValueError):
        efq.interval_terms(fc, obs, 6)


def test_interval_coverage_matches_order_statistic_nominal():
    rng = np.random.default_rng(11)
    n, M = 6000, 10
    centre = rng.normal(size=n)
    fc = centre[:, None] + rng.normal(size=(n, M))
    obs = centre + rng.normal(size=n)
    ds = xr.Dataset(dict(fc=(("year", "member"), fc), obs=("year", obs), fc_lo=-0.5, fc_hi=0.5,
                         obs_lo=-0.5, obs_hi=0.5, crps_clim=("year", np.ones(n))), coords=dict(year=np.arange(n)))
    t = efq.yearly_terms(ds)
    sc = efq.aggregate_scores(t)
    assert float(sc["coverage_inner"]) == pytest.approx(t.attrs["nominal_inner"], abs=0.02)
    assert float(sc["coverage"]) == pytest.approx(t.attrs["nominal_range"], abs=0.02)
    assert float(sc["is_inner"]) == pytest.approx(float(sc["width_inner"] + sc["pen_inner"]))
    # Over-dispersing the ensemble widens the interval and raises the interval score.
    wide = ds.assign(fc=ds["fc"] * 0 + centre[:, None] + 3 * rng.normal(size=(n, M)))
    sw = efq.aggregate_scores(efq.yearly_terms(wide))
    assert float(sw["width_inner"]) > float(sc["width_inner"]) and float(sw["is_inner"]) > float(sc["is_inner"])
