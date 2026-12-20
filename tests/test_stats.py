import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import xskillscore as xs

from esp_lab import stats
from esp_lab.diagnostics import (
    DEFAULT_CLIMATOLOGY_END_YEAR,
    DEFAULT_CLIMATOLOGY_START_YEAR,
    DEFAULT_CLIMATOLOGY_YEARS,
)
from esp_lab.stats import (
    _climatology_mean_by_year,
    compute_resampled_nrmse_prepared,
    compute_skill_seasonal_batch,
    detrend_linear,
    prepare_skill_seasonal_lead,
)


def test_detrend_linear():
    """
    Test the detrend_linear function.
    """

    temperature = np.array([[[16,  2,  3],
                             [14, 27, 12]],
                            [[14, 14,  6],
                             [12, 10, 12]]])
    lon = [[-99.83, -99.32], [-99.79, -99.23]]
    lat = [[42.25, 42.21], [42.63, 42.59]]
    time = pd.date_range("2014-09-06", periods=3)
    reference_time = pd.Timestamp("2014-09-05")
    da = xr.DataArray(data=temperature,
                      dims=["x", "y", "time"],
                      coords=dict(
                            lon=(["x", "y"], lon),
                            lat=(["x", "y"], lat),
                            time=time,
                            reference_time=reference_time),
                      attrs=dict(
                            description="Temperature.",
                            units="degC"))

    # Apply linear detrending
    final_dat = detrend_linear(da, "time")

    assert final_dat.dims == ('x', 'y', 'time')
    assert final_dat.data[0][0][0] > 2.4
    assert final_dat.data[0][0][0] < 2.5
    assert final_dat.data[1][1][1] > -1.4
    assert final_dat.data[1][1][1] < -1.3
    assert final_dat.data[1][0][1] > 2.6
    assert final_dat.data[1][0][1] < 2.7


def test_climatology_mean_by_year_accepts_cftime_bounds_for_datetime_index():
    time = pd.date_range("1979-01-15", "1982-01-15", freq="YS") + pd.Timedelta(days=14)
    da = xr.DataArray(np.arange(time.size, dtype=float), dims="time", coords={"time": time})

    clim = _climatology_mean_by_year(
        da,
        "time",
        cftime.DatetimeNoLeap(1980, 1, 1),
        cftime.DatetimeNoLeap(1981, 12, 31),
    )

    expected = da.sel(time=slice("1980", "1981")).mean("time")
    xr.testing.assert_allclose(clim, expected)


def test_climatology_mean_by_year_accepts_string_bounds_for_cftime_index():
    time = [cftime.DatetimeNoLeap(year, 1, 15) for year in range(1979, 1983)]
    da = xr.DataArray(np.arange(len(time), dtype=float), dims="time", coords={"time": time})

    clim = _climatology_mean_by_year(da, "time", "1980", "1981")

    expected = da.isel(time=[1, 2]).mean("time")
    xr.testing.assert_allclose(clim, expected)


def test_compute_skill_seasonal_batch_can_return_corr_only():
    rng = np.random.default_rng(4)
    years = np.arange(2000, 2012)
    lat = [0, 1]
    lon = [0, 1, 2]
    model = xr.DataArray(
        rng.normal(size=(years.size, 1, 4, len(lat), len(lon))),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={"Y": years, "L": [1], "M": np.arange(4), "lat": lat, "lon": lon},
    )
    model_time = xr.DataArray(
        np.array(
            [[cftime.DatetimeNoLeap(int(year), 1, 15)] for year in years],
            dtype=object,
        ),
        dims=("Y", "L"),
        coords={"Y": years, "L": [1]},
    )
    observations = xr.DataArray(
        rng.normal(size=(years.size, len(lat), len(lon))),
        dims=("time", "lat", "lon"),
        coords={
            "time": [
                cftime.DatetimeNoLeap(int(year), 1, 15) for year in years
            ],
            "lat": lat,
            "lon": lon,
        },
    )
    member_indices = np.array([[0, 1], [2, 3]])

    full = compute_skill_seasonal_batch(
        model,
        model_time,
        observations,
        member_indices_all=member_indices,
        nleads=1,
        is_anomaly=True,
    )
    corr_only = compute_skill_seasonal_batch(
        model,
        model_time,
        observations,
        member_indices_all=member_indices,
        nleads=1,
        is_anomaly=True,
        metrics=("corr",),
    )

    assert list(corr_only.data_vars) == ["corr"]
    xr.testing.assert_allclose(corr_only["corr"], full["corr"])


def test_compute_skill_seasonal_batch_vectorizes_member_samples():
    years = np.arange(2000, 2004)
    model = xr.DataArray(
        np.arange(years.size * 4, dtype=float).reshape(years.size, 1, 4, 1, 1),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={"Y": years, "L": [1], "M": np.arange(4), "lat": [0], "lon": [0]},
    )
    model_time = xr.DataArray(
        [[cftime.DatetimeNoLeap(int(year), 1, 15)] for year in years],
        dims=("Y", "L"),
        coords={"Y": years, "L": [1]},
    )
    observations = xr.DataArray(
        np.arange(years.size, dtype=float),
        dims="time",
        coords={
            "time": [
                cftime.DatetimeNoLeap(int(year), 1, 15) for year in years
            ],
        },
    ).expand_dims(lat=[0], lon=[0])
    member_indices = np.array([[0, 1], [2, 3]])

    result = compute_skill_seasonal_batch(
        model,
        model_time,
        observations,
        member_indices_all=member_indices,
        nleads=1,
        is_anomaly=True,
        metrics=("rmse",),
    )

    model_by_iteration = np.stack([
        model.isel(L=0, M=indices).mean("M").transpose("Y", "lat", "lon").values
        for indices in member_indices
    ])
    observation_values = observations.transpose("time", "lat", "lon").values
    expected_rmse = np.sqrt(
        np.mean((model_by_iteration - observation_values) ** 2, axis=1)
    ) / observations.std("time").values

    np.testing.assert_allclose(
        result["rmse"].isel(L=0).values,
        expected_rmse,
    )


def test_compute_skill_seasonal_batch_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unknown metrics"):
        compute_skill_seasonal_batch(
            xr.DataArray(),
            xr.DataArray(),
            xr.DataArray(),
            member_indices_all=np.zeros((1, 1), dtype=int),
            metrics=("not-a-metric",),
        )


def test_prepared_resampled_nrmse_matches_batch_calculation():
    rng = np.random.default_rng(8)
    years = np.arange(2000, 2008)
    model = xr.DataArray(
        rng.normal(size=(years.size, 1, 4, 2, 2)),
        dims=("Y", "L", "M", "lat", "lon"),
        coords={
            "Y": years,
            "L": [3],
            "M": np.arange(4),
            "lat": [0, 1],
            "lon": [0, 1],
        },
    )
    model_time = xr.DataArray(
        [[cftime.DatetimeNoLeap(int(year), 3, 15)] for year in years],
        dims=("Y", "L"),
        coords={"Y": years, "L": [3]},
    )
    observations = xr.DataArray(
        rng.normal(size=(years.size, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={
            "time": [
                cftime.DatetimeNoLeap(int(year), 3, 15) for year in years
            ],
            "lat": [0, 1],
            "lon": [0, 1],
        },
    )
    member_indices = np.array([[0, 1], [2, 3], [0, 3]])

    batch = compute_skill_seasonal_batch(
        model,
        model_time,
        observations,
        member_indices_all=member_indices,
        nleads=1,
        detrend=True,
        is_anomaly=True,
        metrics=("rmse",),
    )
    model_prepared, obs_prepared = prepare_skill_seasonal_lead(
        model,
        model_time,
        observations,
        lead_index=0,
        detrend=True,
        is_anomaly=True,
    )
    prepared = compute_resampled_nrmse_prepared(
        model_prepared,
        obs_prepared,
        member_indices,
    )

    xr.testing.assert_allclose(prepared, batch["rmse"].isel(L=0))


def test_prepared_resampled_nrmse_supports_repeated_member_indices():
    model = xr.DataArray(
        np.arange(3 * 4, dtype=float).reshape(3, 4, 1, 1),
        dims=("time", "M", "lat", "lon"),
        coords={
            "time": [2000, 2001, 2002],
            "M": np.arange(4),
            "lat": [0],
            "lon": [0],
        },
    )
    observations = xr.DataArray(
        np.arange(3, dtype=float).reshape(3, 1, 1),
        dims=("time", "lat", "lon"),
        coords={"time": [2000, 2001, 2002], "lat": [0], "lon": [0]},
    )
    member_indices = np.array([[0, 0, 2], [1, 3, 3]])

    result = compute_resampled_nrmse_prepared(
        model,
        observations,
        member_indices,
    )
    expected_means = np.stack([
        model.isel(M=indices).mean("M").values
        for indices in member_indices
    ])
    expected = np.sqrt(
        np.mean((expected_means - observations.values) ** 2, axis=1)
    ) / observations.std("time").values

    np.testing.assert_allclose(result.values, expected)


# ------------------------------------------------------------------------
# stats common samples
# ------------------------------------------------------------------------
def _hindcast(years, leads=(1, 2), members=2):
    leads = list(leads)
    times = np.asarray(
        [
            [cftime.DatetimeNoLeap(year + lead - 1, 1, 15) for lead in leads]
            for year in years
        ],
        dtype=object,
    )
    values = np.arange(len(years) * len(leads) * members, dtype=float).reshape(
        len(years), len(leads), members
    )
    index = xr.DataArray(
        values,
        dims=("Y", "L", "M"),
        coords={"Y": [f"{year}110100" for year in years], "L": leads, "M": range(members)},
    )
    valid_time = xr.DataArray(
        times,
        dims=("Y", "L"),
        coords={"Y": index.Y, "L": leads},
    )
    return index, valid_time


def test_common_valid_target_years_intersects_each_lead_separately():
    first, first_time = _hindcast([2000, 2001, 2002])
    second, second_time = _hindcast([2000, 2001, 2002])
    second.loc[{"Y": "2001110100", "L": 1}] = np.nan
    obs = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0],
        dims="time",
        coords={
            "time": [
                cftime.DatetimeNoLeap(year, 1, 15)
                for year in range(2000, 2004)
            ]
        },
    )

    result = stats.common_valid_target_years_seasonal(
        {"first": first, "second": second},
        {"first": first_time, "second": second_time},
        obs,
        leads=[1, 2], require_all_members=False,
    )

    assert result[1] == [2000, 2002]
    assert result[2] == [2001, 2002, 2003]


def test_compute_skill_records_explicit_target_year_cohort():
    model, valid_time = _hindcast([2000, 2001, 2002, 2003], leads=(1,))
    obs = xr.DataArray(
        [0.0, 1.0, 2.0, 3.0],
        dims="time",
        coords={
            "time": [
                cftime.DatetimeNoLeap(year, 1, 15)
                for year in range(2000, 2004)
            ]
        },
    )

    result = stats.compute_skill_seasonal(
        model,
        valid_time,
        obs,
        nleads=1,
        detrend=False,
        is_anomaly=True,
        target_years_by_lead={1: [2000, 2002, 2003]},
    )

    assert int(result.sample_count.sel(L=1)) == 3
    assert int(result.valid_sample_count.sel(L=1)) == 3
    assert int(result.target_year_start.sel(L=1)) == 2000
    assert int(result.target_year_end.sel(L=1)) == 2003


def test_common_valid_target_years_can_require_every_member():
    model, valid_time = _hindcast([2000, 2001, 2002], leads=(1,))
    model.loc[{"Y": "2001110100", "L": 1, "M": 0}] = np.nan
    obs = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims="time",
        coords={
            "time": [cftime.DatetimeNoLeap(year, 1, 15) for year in range(2000, 2003)]
        },
    )

    permissive = stats.common_valid_target_years_seasonal(
        {"model": model}, {"model": valid_time}, obs, leads=[1], require_all_members=False
    )
    strict = stats.common_valid_target_years_seasonal(
        {"model": model}, {"model": valid_time}, obs, leads=[1],
        require_all_members=True,
    )

    assert permissive[1] == [2000, 2001, 2002]
    assert strict[1] == [2000, 2002]


def test_land_evaluation_cohort_own_versus_shared_years():
    from esp_lab import land_skill

    long_case, long_time = _hindcast([2000, 2001, 2002, 2003, 2004], leads=(1,))
    short_case, short_time = _hindcast([2000, 2001, 2002], leads=(1,))
    obs = xr.DataArray(
        np.ones(6), dims="time",
        coords={"time": [cftime.DatetimeNoLeap(year, 1, 15) for year in range(2000, 2006)]},
    )
    inputs = dict(
        forecast_by_case_month={"long": {11: long_case}, "short": {11: short_case}},
        valid_time_by_case_month={"long": {11: long_time}, "short": {11: short_time}},
        expected_years_by_case_month={
            "long": {11: {1: [2000, 2001, 2002, 2003, 2004]}},
            "short": {11: {1: [2000, 2001, 2002]}},
        },
        reference=obs, climatology_years=(2000, 2002), reference_is_anomaly=False,
    )

    own = land_skill.land_evaluation_cohort(["long"], 11, [1], **inputs)
    shared = land_skill.land_evaluation_cohort(["long", "short"], 11, [1], **inputs)

    assert own[1] == [2000, 2001, 2002, 2003, 2004]
    assert shared[1] == [2000, 2001, 2002]


# ------------------------------------------------------------------------
# correlation significance
# ------------------------------------------------------------------------
def test_pearson_r_and_pvalue():
    rng = np.random.default_rng(0)
    a = xr.DataArray(np.linspace(0, 10, 10) + rng.normal(0, 0.1, 10), dims=['time'])
    b = xr.DataArray(np.linspace(0, 10, 10) + rng.normal(0, 0.1, 10), dims=['time'])

    r = xs.pearson_r(a, b, dim='time')
    pval = xs.pearson_r_p_value(a, b, dim='time')
    pval_eff = xs.pearson_r_eff_p_value(a, b, dim='time')

    assert float(r) > 0.9, f"Expected high correlation, got {float(r)}"
    assert 0.0 <= float(pval) <= 1.0
    # Effective p-value can be NaN when effective dof calculation is degenerate
    assert np.isnan(float(pval_eff)) or (0.0 <= float(pval_eff) <= 1.0)


def test_pearson_statistics_define_small_sample_behavior():
    """Small samples may be undefined, but must not produce invalid probabilities."""
    rng = np.random.default_rng(1)
    for sample_size in (2, 3):
        first = xr.DataArray(rng.normal(size=sample_size), dims="time")
        second = xr.DataArray(rng.normal(size=sample_size), dims="time")

        correlation = float(xs.pearson_r(first, second, dim="time"))
        p_value = float(xs.pearson_r_p_value(first, second, dim="time"))
        effective_p_value = float(xs.pearson_r_eff_p_value(first, second, dim="time"))

        assert np.isnan(correlation) or -1 <= correlation <= 1
        assert np.isnan(p_value) or 0 <= p_value <= 1
        assert np.isnan(effective_p_value) or 0 <= effective_p_value <= 1


# ------------------------------------------------------------------------
# climatology defaults
# ------------------------------------------------------------------------
def test_default_climatology_is_1981_2010_thirty_year_normal():
    assert DEFAULT_CLIMATOLOGY_YEARS == (1981, 2010)
    assert DEFAULT_CLIMATOLOGY_START_YEAR == 1981
    assert DEFAULT_CLIMATOLOGY_END_YEAR == 2010
    assert DEFAULT_CLIMATOLOGY_END_YEAR - DEFAULT_CLIMATOLOGY_START_YEAR + 1 == 30


def _seasonal_lead_inputs(start_months, years=range(1990, 2000)):
    """Model (Y, L=1) and monthly obs for one lead, Y = (year, start month)."""
    rng = np.random.default_rng(0)
    init = [(y, m) for m in start_months for y in years]
    mod_time = xr.DataArray(
        [[cftime.DatetimeNoLeap(y, m, 15)] for y, m in init],
        dims=("Y", "L"),
        coords={"L": [0]},
    )
    mod_da = xr.DataArray(
        rng.standard_normal((len(init), 1)), dims=("Y", "L"), coords={"L": [0]}
    )
    obs_time = [
        cftime.DatetimeNoLeap(y, m, 15)
        for y in range(1985, 2005) for m in range(1, 13)
    ]
    obs_da = xr.DataArray(
        rng.standard_normal(len(obs_time)), dims="time",
        coords={"time": obs_time},
    )
    return mod_da, mod_time, obs_da


def test_prepare_skill_seasonal_lead_rejects_mixed_start_months():
    mod_da, mod_time, obs_da = _seasonal_lead_inputs([5, 11])
    with pytest.raises(ValueError, match="several months"):
        prepare_skill_seasonal_lead(mod_da, mod_time, obs_da, 0, is_anomaly=True)


def test_prepare_skill_seasonal_lead_rejects_repeated_target_years():
    mod_da, mod_time, obs_da = _seasonal_lead_inputs([5, 5])
    with pytest.raises(ValueError, match="years repeat"):
        prepare_skill_seasonal_lead(mod_da, mod_time, obs_da, 0, is_anomaly=True)


def test_prepare_skill_seasonal_lead_drops_identical_obs_duplicates():
    mod_da, mod_time, obs_da = _seasonal_lead_inputs([5])
    _, expected_obs = prepare_skill_seasonal_lead(
        mod_da, mod_time, obs_da, 0, is_anomaly=True
    )
    overlap = xr.concat([obs_da, obs_da.isel(time=slice(60, 84))], dim="time")
    _, obs_aligned = prepare_skill_seasonal_lead(
        mod_da, mod_time, overlap, 0, is_anomaly=True
    )
    xr.testing.assert_identical(obs_aligned, expected_obs)


def test_prepare_skill_seasonal_lead_rejects_conflicting_obs_duplicates():
    mod_da, mod_time, obs_da = _seasonal_lead_inputs([5])
    overlap = xr.concat(
        [obs_da, obs_da.isel(time=slice(60, 84)) + 1.0], dim="time"
    )
    with pytest.raises(ValueError, match="different values"):
        prepare_skill_seasonal_lead(mod_da, mod_time, overlap, 0, is_anomaly=True)
