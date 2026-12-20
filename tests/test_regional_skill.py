"""2a regional skill: input selection by content, figure layout, sea-ice mask."""

import ast
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from esp_lab.plot_styles import FORECAST_SYSTEM_STYLES
from workflows.leadtime_skill import regional_nrmse as rs
from workflows.leadtime_skill.monthly_skill import produce_monthly_skill_cache
from workflows.leadtime_skill.regional_acc import regional_acc, regional_skill_metrics

NOTEBOOKS = Path(__file__).resolve().parents[1] / "jupyter"


def _settings_assignments(source):
    return {
        target.id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _notebook_setting(realm, name):
    notebook = NOTEBOOKS / f"2a_{realm}_regional_leadtime_skill.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    source = next("".join(cell["source"]) for cell in cells if "REGIONS = {\n" in cell["source"])
    return ast.literal_eval(_settings_assignments(source)[name])


def _skill(leads, *, value=0.5, **attrs):
    lat, lon = np.array([-60.0, 0.0, 60.0]), np.array([0.0, 120.0, 240.0])
    shape = (len(leads), lat.size, lon.size)
    return xr.Dataset(
        {name: (("L", "lat", "lon"), np.full(shape, value)) for name in ("corr", "rmse", "pval")}
        | {"sig_obs": (("L", "lat", "lon"), np.broadcast_to([[1.0, 5.0, 5.0]] * 3, shape).copy())},
        coords={"L": leads, "lat": lat, "lon": lon}, attrs=attrs,
    )


def _write(directory, name, **attrs):
    path = directory / name
    _skill([3, 6, 9], **attrs).to_netcdf(path)
    return path


def test_seasonal_selection_uses_content_not_date(tmp_path):
    good = _write(tmp_path, "X_init05_T_skill_y1980-2018_ny39_detrend.nc", initialization_month=5, detrend=1)
    # Written later, but each is the wrong product for 2a.
    _write(tmp_path, "X_init05_T_skill_y1980-2011_ny32_detrend.nc", initialization_month=5, detrend=1)
    _write(tmp_path, "X_init05_T_skill_y1980-2018_ny39.nc", initialization_month=5, detrend=0)
    _write(tmp_path, "X_init05_T_skill_y1980-2018_ny39_overlap_detrend.nc", initialization_month=5, detrend=1)
    _write(tmp_path, "X_init11_T_skill_y1980-2018_ny39_detrend.nc", initialization_month=11, detrend=1)
    assert rs.select_seasonal_skill_file(tmp_path, 5) == good
    assert rs.select_seasonal_skill_file(tmp_path, 2) is None


def test_monthly_selection_requires_years_and_detrend(tmp_path):
    attrs = dict(frequency="monthly", initialization_month=5, initialization_year_start=1980, detrend=1)
    leads = list(range(1, 25))
    _skill(leads, **attrs, initialization_year_end=2011).to_netcdf(tmp_path / "old.nc")
    _skill(leads, **{**attrs, "detrend": 0}, initialization_year_end=2018).to_netcdf(tmp_path / "raw.nc")
    assert rs.select_monthly_skill_file(tmp_path, 5, (1980, 2018)) is None
    _skill(leads, **attrs, initialization_year_end=2018).to_netcdf(tmp_path / "new.nc")
    assert rs.select_monthly_skill_file(tmp_path, 5, (1980, 2018)) == tmp_path / "new.nc"


def test_season_labels_follow_lead_centre_month():
    # May start, L=3 is centred on July (JJA); Nov start, L=3 on January (DJF).
    assert rs.season_label((5 + 3 - 2) % 12 + 1) == "JJA"
    assert rs.season_label((11 + 3 - 2) % 12 + 1) == "DJF"


def test_regional_figure_layout_and_colours():
    regions = {"global": _notebook_setting("atm", "REGIONS")["global"]}
    systems = ("E3SMv3-FOSIRL", "E3SMv3-Reanalysis", "CESM-SMYLE")
    seasonal = {(s, m): regional_skill_metrics(_skill([3, 6, 9, 12, 15, 18, 21, 24]), regions)
                for s in systems for m in (5, 11)}
    monthly = {(s, m): regional_skill_metrics(_skill(list(range(1, 25))), regions)
               for s in systems for m in (5, 11)}
    fig = rs.plot_regional_skill(seasonal, monthly, region="global", title="t\nForecasts started 1980–2018",
                                 init_months=(5, 11), settings=_notebook_setting("atm", "FIGURE_SETTINGS"))
    axes = np.asarray(fig.axes).reshape(3, 2)
    assert [axes[0, 0].get_title(), axes[0, 1].get_title()] == ["ACC", "nRMSE"]
    assert axes[0, 0].get_title(loc="left") == "(a) MAY init"
    assert axes[2, 1].get_title(loc="left") == "(f) ALL init average (monthly)"
    labels = [t.get_text() for t in axes[0, 0].get_xticklabels()]
    assert labels[0] == "1:JJA" and labels[1] == "2:SON" and labels[-1] == "7:DJF"  # lead seasons; leads beyond 21 not shown
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == list(systems)
    for line, system in zip(legend.get_lines(), systems):
        assert matplotlib.colors.same_color(line.get_color(), FORECAST_SYSTEM_STYLES[system]["color"])


def test_sea_ice_mask_blanks_weak_observed_variability():
    masked = rs._masked(_skill([3]), 2.0)
    assert np.isnan(masked["corr"].values[0, :, 0]).all()   # sig_obs 1 < 2 (first longitude)
    assert np.isfinite(masked["corr"].values[0, :, 1:]).all()


@pytest.mark.parametrize("realm,field", [("atm", "TREFHT"), ("lnd", "TWS"), ("ocn", "SST"), ("ice", "SIC")])
def test_component_notebooks_use_shared_driver(realm, field):
    notebook = NOTEBOOKS / f"2a_{realm}_regional_leadtime_skill.ipynb"
    source = "\n".join(
        "".join(cell["source"]) for cell in json.loads(notebook.read_text())["cells"] if cell["cell_type"] == "code"
    )
    assert f"FIELD = '{field}'" in source
    assert "regional_nrmse.run_regional_skill(" in source
    assert "region_definitions=REGIONS" in source
    assert "figure_settings=FIGURE_SETTINGS" in source
    assert f"REALM = '{realm}'" in source
    assert not (NOTEBOOKS / "2a_regional_acc_skill_ts.ipynb").exists()

    assignments = _settings_assignments(source)
    notebook_regions = ast.literal_eval(assignments["REGIONS"])
    selections = {
        "atm": ("ALL_REGIONS",),
        "lnd": ("LND_REGIONS", "SNOW_REGIONS"),
        "ocn": ("OCN_REGIONS",),
        "ice": ("ICE_REGIONS",),
    }[realm]
    for selection in selections:
        assert set(ast.literal_eval(assignments[selection])) <= set(notebook_regions)


def test_driver_uses_notebook_regions_and_figure_settings(tmp_path, monkeypatch):
    lat, lon, leads = [-60.0, 0.0, 60.0], [0.0, 120.0, 240.0], [3]
    corr = np.broadcast_to(np.array([0.2, 0.5, 0.9])[None, None, :], (1, 3, 3))
    skill = xr.Dataset(
        {
            "corr": (("L", "lat", "lon"), corr),
            "rmse": (("L", "lat", "lon"), np.ones((1, 3, 3))),
            "sig_obs": (("L", "lat", "lon"), np.full((1, 3, 3), 5.0)),
        },
        coords={"L": leads, "lat": lat, "lon": lon},
    )
    seasonal_path, monthly_path = tmp_path / "seasonal.nc", tmp_path / "monthly.nc"
    skill.to_netcdf(seasonal_path)
    monthly = xr.Dataset(
        {
            "corr": (("L", "lat", "lon"), np.broadcast_to(corr[0], (24, 3, 3))),
            "rmse": (("L", "lat", "lon"), np.ones((24, 3, 3))),
            "sig_obs": (("L", "lat", "lon"), np.full((24, 3, 3), 5.0)),
        },
        coords={"L": np.arange(1, 25), "lat": lat, "lon": lon},
    )
    monthly.to_netcdf(monthly_path)
    monkeypatch.setattr(rs, "select_seasonal_skill_file", lambda *_args: seasonal_path)
    monkeypatch.setattr(rs, "select_monthly_skill_file", lambda *_args: monthly_path)

    custom_regions = {
        "first_meridian": {
            "bounds": (0.0, 0.0, -90.0, 90.0), "mask": None, "label": "First meridian",
        },
    }
    saved = []
    results = []
    original_metrics = rs.regional_skill_metrics

    def record_metrics(data, regions):
        result = original_metrics(data, regions)
        results.append(result)
        return result

    monkeypatch.setattr(rs, "regional_skill_metrics", record_metrics)

    def save(fig, path, **_kwargs):
        saved.append((fig, path))

    rs.run_regional_skill(
        realm="atm",
        fields={"X": {"label": "test field", "regions": ("first_meridian",)}},
        systems={"Model": "model"},
        diag_root=tmp_path,
        figure_dir=tmp_path,
        save_figure=save,
        monthly_builder=None,
        init_months=(5, 11),
        cache_mode="require",
        region_definitions=custom_regions,
        figure_settings={**_notebook_setting("atm", "FIGURE_SETTINGS"), "fig_width": 7.0, "line_width": 3.4},
        show=False,
    )

    assert results[0]["corr"].sel(region="first_meridian", L=3).item() == pytest.approx(0.2)
    assert len(saved) == 1
    fig, _ = saved[0]
    assert fig.get_size_inches()[0] == pytest.approx(7.0)
    assert fig.axes[0].lines[0].get_linewidth() == pytest.approx(3.4)


OCEAN_REGIONS = ('global_ocean', 'tropical_pacific', 'tropical_atlantic', 'tropical_indian',
                 'north_pacific', 'north_atlantic', 'subpolar_north_atlantic', 'southern_ocean')
LAND_REGIONS = ('global_land', 'tropical_land', 'nh_extratropical_land', 'north_america_land',
                'conus_land', 'south_america', 'europe', 'asia', 'eurasia_land', 'africa', 'australia')


def test_component_regions_keep_only_their_surface_and_use_wmo_bands():
    ocn = _notebook_setting("ocn", "REGIONS")
    lnd = _notebook_setting("lnd", "REGIONS")
    atm = _notebook_setting("atm", "REGIONS")
    assert all(ocn[name]['mask'] == 'ocean' for name in OCEAN_REGIONS)
    assert all(lnd[name]['mask'] == 'land' for name in LAND_REGIONS)
    assert atm['tropics']['bounds'][2:] == (-20.0, 20.0)
    assert atm['nhex']['bounds'][2:] == (20.0, 90.0) and atm['shex']['bounds'][2:] == (-90.0, -20.0)
    assert ocn['southern_ocean']['bounds'][2:] == (-70.0, -50.0)


def test_plot_requires_complete_figure_settings():
    with pytest.raises(KeyError, match="font_size"):
        rs.plot_regional_skill({}, {}, region="global", title="Skill", init_months=(5,), settings={})


def test_component_notebooks_choose_fitting_regions():
    def source(realm):
        nb = json.loads((NOTEBOOKS / f"2a_{realm}_regional_leadtime_skill.ipynb").read_text())
        return "\n".join("".join(c["source"]) for c in nb["cells"])
    ocn, lnd = source("ocn"), source("lnd")
    assert all(f"'{name}'" in ocn for name in OCEAN_REGIONS) and "'conus'" not in ocn
    assert "'H2OSNO': {'label': 'snow water equivalent', 'regions': SNOW_REGIONS}" in lnd
    snow = lnd.split("SNOW_REGIONS = (")[1].split(")")[0]
    assert "'tropical_land'" not in snow and "'africa'" not in snow and "'australia'" not in snow


def test_land_mask_covers_the_western_hemisphere():
    import importlib

    regional_acc = importlib.import_module("workflows.leadtime_skill.regional_acc")
    for lon in (np.arange(2.5, 360, 5.0), np.arange(-177.5, 180, 5.0)):
        grid = xr.DataArray(np.zeros((36, lon.size)), dims=("lat", "lon"),
                            coords={"lat": np.arange(-87.5, 90, 5.0), "lon": lon})
        land = regional_acc.natural_earth_land_mask(grid)
        kansas = 262.5 if lon.max() > 180 else -97.5
        assert bool(land.sel(lat=37.5, lon=kansas))            # North America is land
        assert bool(land.sel(lat=-12.5, lon=307.5 if lon.max() > 180 else -52.5))  # Brazil
        assert not bool(land.sel(lat=2.5, lon=202.5 if lon.max() > 180 else -157.5))  # Pacific


# ------------------------------------------------------------------------
# regional acc
# ------------------------------------------------------------------------
def _acc_skill():
    return xr.Dataset({"corr": xr.DataArray(
        [[[0.1, 0.3], [0.5, 0.7]], [[0.2, 0.4], [0.6, 0.8]]],
        dims=("L", "lat", "lon"), coords={"L": [1, 2], "lat": [-20, 40], "lon": [250, 300]},
    )})


def test_regional_acc_applies_region_and_land_masks():
    regions = {
        "Global": {"bounds": (0, 360, -90, 90), "mask": None},
        "Land": {"bounds": (0, 360, -90, 90), "mask": "land"},
        "CONUS": {"bounds": (-124.78, -66.92, 24.7, 49.4), "mask": None},
    }
    land = xr.DataArray([[True, False], [False, True]], dims=("lat", "lon"), coords={"lat": [-20, 40], "lon": [250, 300]})
    area = xr.ones_like(land, dtype=float)
    result = regional_acc(_acc_skill(), regions, land_mask=land, area=area)
    np.testing.assert_allclose(result.sel(region="Land"), [0.4, 0.5])
    # 250E is 110W and lies in CONUS; 300E is 60W and lies east of it.
    np.testing.assert_allclose(result.sel(region="CONUS"), [0.5, 0.6])


# ------------------------------------------------------------------------
# Monthly skill keeps L=1..N and leaves leads without reference months missing
# ------------------------------------------------------------------------
def test_leads_without_reference_month_are_missing_not_fatal(tmp_path):
    rng = np.random.default_rng(0)
    years = np.arange(2000, 2008)
    nlead = 4  # November starts: Dec, Jan, Feb, Mar
    valid = np.array([[pd.Timestamp(y, 11, 15) + pd.DateOffset(months=l + 1) for l in range(nlead)]
                      for y in years], dtype="datetime64[ns]")
    time = xr.DataArray(valid, dims=("Y", "L"), coords={"Y": years, "L": np.arange(1, nlead + 1)})
    model = xr.DataArray(rng.normal(size=(len(years), nlead, 3, 1, 1)), dims=("Y", "L", "M", "lat", "lon"),
                         coords={"Y": years, "L": np.arange(1, nlead + 1), "lat": [0.0], "lon": [0.0]})
    obs_time = pd.date_range("1999-01-15", "2009-12-15", freq="MS") + pd.Timedelta(days=14)
    obs_time = obs_time[obs_time.month != 1]  # the reference never has January
    obs = xr.DataArray(rng.normal(size=(len(obs_time), 1, 1)), dims=("time", "lat", "lon"),
                       coords={"time": obs_time, "lat": [0.0], "lon": [0.0]})

    skill = produce_monthly_skill_cache(
        model, time, obs, climatology_years=(2000, 2007), cache_path=tmp_path / "skill.nc",
        expected_attrs={"field": "X"}, detrend=False,
    )

    assert skill.sizes["L"] == nlead
    assert np.isnan(skill["corr"].sel(L=2)).all()  # January target
    assert np.isfinite(skill["corr"].sel(L=[1, 3, 4])).all()
    assert skill.attrs["unverifiable_leads"] == "2"


def test_monthly_skill_cache_checks_recorded_input_provenance(tmp_path):
    from workflows.leadtime_skill import monthly_skill as mskill

    attrs = {"field": "TS", "frequency": "monthly", "cache_kind": "monthly_skill_v1"}
    skill = xr.Dataset({name: ("L", [0.5]) for name in mskill.MONTHLY_SKILL_VARIABLES})
    legacy, current = tmp_path / "legacy.nc", tmp_path / "current.nc"
    skill.assign_attrs(attrs).to_netcdf(legacy)
    provenance = mskill._provenance(observation="ERA5:1979-2019", members="EN00,EN01")
    skill.assign_attrs({**attrs, **provenance}).to_netcdf(current)

    assert not mskill._cache_is_current(legacy, {"field": "TS"}, provenance)  # not recorded
    assert mskill._cache_is_current(current, {"field": "TS"}, provenance)
    changed = mskill._provenance(observation="ERA5:1979-2024", members="EN00,EN01")
    assert not mskill._cache_is_current(current, {"field": "TS"}, changed)


def test_land_monthly_skill_provenance_covers_reference_preprocessing(tmp_path, monkeypatch):
    from workflows.leadtime_skill import monthly_skill as mskill

    class _Source:
        def close(self):
            pass

    checked = []
    monkeypatch.setattr(mskill, "_load_land_reference", lambda *_a: (_Source(), None))
    monkeypatch.setattr(mskill, "_on_grid", lambda data, *_a, **_k: data)
    monkeypatch.setattr(
        mskill, "_cache_is_current",
        lambda _path, _attrs, provenance: checked.append(provenance) or True,
    )
    reference = {"product": "C3S", "variable": "swe", "path": "/obs/swe_*.nc",
                 "scale": 1.0, "offset": 0.0, "mask_negative_categorical_flags": True,
                 "is_anomaly": False}

    def provenance(**changes):
        mskill.build_land_monthly_skill_caches(
            field="H2OSNO", source_tags={"E3SM": "tag"},
            cases={"E3SM": {"cache_tag": "tag", "case_prefix": "p"}},
            reference_config={**reference, **changes}, diagnostic_root=tmp_path,
            raw_model_root=tmp_path, year_end=2001, initialization_months=(5,),
        )
        return checked.pop()

    baseline = provenance()
    for change in ({"scale": 1000.0}, {"offset": 1.0},
                   {"mask_negative_categorical_flags": False}, {"is_anomaly": True}):
        assert provenance(**change) != baseline, change


def test_monthly_skill_provenance_covers_model_variable_and_realm(tmp_path, monkeypatch):
    from workflows.leadtime_skill import monthly_skill as mskill

    class _Reference(dict):
        def close(self):
            pass

    checked = []
    monkeypatch.setattr(mskill, "_open_reference", lambda *_a: _Reference(sst=None))
    monkeypatch.setattr(mskill, "_on_grid", lambda data, *_a, **_k: data)
    monkeypatch.setattr(
        mskill, "_cache_is_current",
        lambda _path, _attrs, provenance: checked.append(provenance) or True,
    )
    config = {"obs_product": "HadISST", "obs_variable": "sst", "obs_year_start": 1980,
              "obs_year_end": 2018, "model_convert": lambda d: d, "obs_convert": lambda d: d}

    def provenance(**changes):
        mskill.build_atmospheric_monthly_skill_caches(
            field="SST", source_tags={"E3SM": "tag"},
            cases={"E3SM": {"cache_tag": "tag", "case_prefix": "p"}},
            variable_config={**config, **changes}, diagnostic_root=tmp_path,
            raw_model_root=tmp_path, observation_root=tmp_path, year_end=2001,
            initialization_months=(5,),
        )
        return checked.pop()

    baseline = provenance(model_variable="timeMonthly_avg_activeTracers_temperature",
                          model_realm="ocn")
    assert baseline["input_model_variable"] == "timeMonthly_avg_activeTracers_temperature"
    assert baseline["input_model_realm"] == "ocn"
    assert provenance(model_variable="TS", model_realm="ocn") != baseline
    assert provenance(model_variable="timeMonthly_avg_activeTracers_temperature",
                      model_realm="atm") != baseline


def test_monthly_skill_cache_is_not_reused_for_other_calculation_settings(tmp_path, monkeypatch):
    from workflows.leadtime_skill import monthly_skill as mskill

    rng = np.random.default_rng(1)
    years, nlead = np.arange(2000, 2008), 3
    valid = np.array([[pd.Timestamp(y, 5, 15) + pd.DateOffset(months=l + 1) for l in range(nlead)]
                      for y in years], dtype="datetime64[ns]")
    time = xr.DataArray(valid, dims=("Y", "L"), coords={"Y": years, "L": np.arange(1, nlead + 1)})
    model = xr.DataArray(rng.normal(size=(len(years), nlead, 3, 1, 1)), dims=("Y", "L", "M", "lat", "lon"),
                         coords={"Y": years, "L": np.arange(1, nlead + 1), "lat": [0.0], "lon": [0.0]})
    obs_time = pd.date_range("1999-01-01", "2009-12-01", freq="MS") + pd.Timedelta(days=14)
    obs = xr.DataArray(rng.normal(size=(len(obs_time), 1, 1)), dims=("time", "lat", "lon"),
                       coords={"time": obs_time, "lat": [0.0], "lon": [0.0]})
    path = tmp_path / "skill.nc"
    base = dict(climatology_years=(2000, 2007), cache_path=path, expected_attrs={"field": "X"})

    produce_monthly_skill_cache(model, time, obs, **base).close()
    calls = []
    original = mskill.compute_monthly_skill_lead_range
    monkeypatch.setattr(mskill, "compute_monthly_skill_lead_range",
                        lambda *a, **k: calls.append(k) or original(*a, **k))

    produce_monthly_skill_cache(model, time, obs, **base).close()
    assert calls == []  # same settings: reused
    for change in ({"detrend": False}, {"climatology_years": (2001, 2006)},
                   {"lead_start": 2}, {"observations_are_anomalies": True}):
        produce_monthly_skill_cache(model, time, obs, **{**base, **change}).close()
        produce_monthly_skill_cache(model, time, obs, **base).close()
    assert len(calls) == 8  # every changed setting, and each return to the default, recomputes


def test_monthly_skill_path_names_the_years_climatology_and_leads(tmp_path):
    from workflows.leadtime_skill import monthly_skill as mskill

    default = mskill._monthly_path(tmp_path, "JRA55_FOSIRL", "atm", "TS", 5, (1980, 2018))
    assert default.name == (
        "JRA55_FOSIRL_init05_TS_monthly_skill_y1980-2018_clim1981-2010_l1-24_detrend.nc"
    )
    other = mskill._monthly_path(
        tmp_path, "JRA55_FOSIRL", "atm", "TS", 5, (1985, 2018), "_2x2deg",
        climatology_years=(1991, 2010), nlead=12,
    )
    assert other.name == (
        "JRA55_FOSIRL_init05_TS_monthly_skill_y1985-2018_clim1991-2010_l1-12_2x2deg_detrend.nc"
    )


def test_select_monthly_skill_file_rejects_ambiguous_matches(tmp_path):
    def write(name, clim):
        xr.Dataset({"corr": ("L", np.zeros(24))}, attrs={
            "frequency": "monthly", "initialization_month": 5,
            "initialization_year_start": 1980, "initialization_year_end": 2018,
            "climatology_year_start": clim[0], "climatology_year_end": clim[1],
            "detrend": 1,
        }).to_netcdf(tmp_path / name)

    write("a.nc", (1981, 2010))
    assert rs.select_monthly_skill_file(tmp_path, 5, (1980, 2018)) == tmp_path / "a.nc"
    write("b.nc", (1991, 2010))
    with pytest.raises(ValueError, match="Several monthly skill files"):
        rs.select_monthly_skill_file(tmp_path, 5, (1980, 2018))
    assert rs.select_monthly_skill_file(
        tmp_path, 5, (1980, 2018), climatology_years=(1991, 2010)
    ) == tmp_path / "b.nc"
