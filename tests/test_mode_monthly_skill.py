"""4a monthly skill row: scoring helpers and averaging."""

import numpy as np
import pandas as pd
import xarray as xr

from workflows.modes_of_variability import monthly_skill as ms


YEARS = range(1980, 2000)
OBS_TIMES = pd.date_range("1979-01-01", "2003-12-01", freq="MS") + pd.Timedelta(days=14)
OBS = xr.DataArray(np.random.default_rng(1).standard_normal(OBS_TIMES.size), dims="time",
                   coords={"time": OBS_TIMES})


def _time(init_month=5, leads=24):
    times = [[pd.Timestamp(year, init_month, 15) + pd.DateOffset(months=lead - 1) for lead in range(1, leads + 1)]
             for year in YEARS]
    return xr.DataArray(np.array(times, dtype="datetime64[ns]"), dims=("Y", "L"),
                        coords={"Y": list(YEARS), "L": np.arange(1, leads + 1)})


def _index(time, members=3, noise=0.3):
    """Forecasts = the observed value at each target month plus member noise."""
    truth = OBS.sel(time=time.values.ravel()).values.reshape(time.shape)
    rng = np.random.default_rng(0)
    data = truth[..., None] + noise * rng.standard_normal((*time.shape, members))
    return xr.DataArray(data, dims=("Y", "L", "M"),
                        coords={**time.coords, "M": [f"EN{i}" for i in range(members)]})


def test_monthly_skill_scores_every_lead_and_averages():
    time = _time()
    index = _index(time)
    leads = ms.common_leads({"a": index, "b": index}, 24)
    assert leads == list(range(1, 25))
    skill, cohorts = ms.monthly_lead_skill({"a": index}, {"a": time}, OBS, leads=leads,
                                           climatology=(1981, 1998), detrend=False)
    assert skill["a"].sizes["L"] == 24 and len(cohorts[1]) == 20
    assert float(skill["a"].corr.min()) > 0.8
    average = ms.all_init_average({5: skill, 11: skill})
    assert set(average["a"].data_vars) == {"corr", "rmse"}   # no averaged p value
    np.testing.assert_allclose(average["a"].corr, skill["a"].corr)
