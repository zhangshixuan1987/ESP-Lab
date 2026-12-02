"""2a regional skill: input selection by content, figure layout, sea-ice mask."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr

from esp_lab.plot_styles import FORECAST_SYSTEM_STYLES
from workflows.leadtime_skill import regional_skill as rs
from workflows.leadtime_skill.regional_acc import regional_skill_metrics

NOTEBOOKS = Path(__file__).resolve().parents[1] / "jupyter"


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
    regions = {"global": rs.REGIONS["global"]}
    systems = ("E3SMv3-FOSIRL", "E3SMv3-Reanalysis", "CESM-SMYLE")
    seasonal = {(s, m): regional_skill_metrics(_skill([3, 6, 9, 12, 15, 18, 21, 24]), regions)
                for s in systems for m in (5, 11)}
    monthly = {(s, m): regional_skill_metrics(_skill(list(range(1, 25))), regions)
               for s in systems for m in (5, 11)}
    fig = rs.plot_regional_skill(seasonal, monthly, region="global", title="t\nForecasts started 1980–2018",
                                 init_months=(5, 11))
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
    source = "\n".join("".join(cell["source"]) for cell in json.loads(notebook.read_text())["cells"])
    assert f"FIELD = '{field}'" in source
    assert "regional_skill.run_regional_skill(" in source
    assert f"REALM = '{realm}'" in source
    assert not (NOTEBOOKS / "2a_regional_acc_skill_ts.ipynb").exists()


OCEAN_REGIONS = ('global_ocean', 'tropical_pacific', 'tropical_atlantic', 'tropical_indian',
                 'north_pacific', 'north_atlantic', 'subpolar_north_atlantic', 'southern_ocean')
LAND_REGIONS = ('global_land', 'tropical_land', 'nh_extratropical_land', 'north_america_land',
                'conus_land', 'south_america', 'europe', 'asia', 'eurasia_land', 'africa', 'australia')


def test_component_regions_keep_only_their_surface_and_use_wmo_bands():
    assert all(rs.REGIONS[name]['mask'] == 'ocean' for name in OCEAN_REGIONS)
    assert all(rs.REGIONS[name]['mask'] == 'land' for name in LAND_REGIONS)
    assert rs.REGIONS['tropics']['bounds'][2:] == (-20.0, 20.0)
    assert rs.REGIONS['nhex']['bounds'][2:] == (20.0, 90.0) and rs.REGIONS['shex']['bounds'][2:] == (-90.0, -20.0)
    assert rs.REGIONS['southern_ocean']['bounds'][2:] == (-70.0, -50.0)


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
