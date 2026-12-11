import importlib.util
import json
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from IPython.core.interactiveshell import InteractiveShell

from esp_lab import (
    data_access_cesm_smyle,
    data_access_cesm_smyle as smyle,
    data_access_e3sm,
    data_access_e3sm as e3sm,
    data_access_obs,
    data_access_smyle,
)
from esp_lab.data_access_e3sm import e3sm_region_mask, e3sm_regional_weights
from esp_lab.data_access_obs import crop_time, preprocessor_monthly, transform_to_mid_month
from esp_lab.data_access_smyle import file_dict, nested_file_list_by_year

_TEST_DATA = Path(__file__).parent / "test_data"


def test_file_dict():
    """
    Test the file_dict function.
    """

    filetemplate = str(_TEST_DATA / 'b.e21.BSMYLE.f09_g17.????-MM.EEE.pop.h.zsatcalc.*.nc')
    filetype = '.pop.h.'
    mem = 3
    stmon = 2

    filepaths = file_dict(filetemplate, filetype, mem, stmon)

    expected = str(_TEST_DATA / 'b.e21.BSMYLE.f09_g17.1986-02.003.pop.h.zsatcalc.198602-198801.nc')
    assert filepaths[1986] == expected
    assert len(filepaths.keys()) == 3


def test_nested_file_list_by_year():
    """
    Test the nested_file_list_by_year function.
    """
    filetemplate = str(_TEST_DATA / 'b.e21.BSMYLE.f09_g17.????-MM.EEE.pop.h.zsatcalc.*.nc')
    filetype = '.pop.h.'
    ens = 3
    start_years = [1986, 1987, 1988]
    stmon = 2

    nested_files = nested_file_list_by_year(filetemplate, filetype, ens, start_years, stmon)

    assert nested_files[1][2] == 1988


def test_bad_nested_file_list_by_year():
    """
    Test the nested_file_list_by_year function for a bad value.
    """
    filetemplate = str(_TEST_DATA / 'b.e21.BSMYLE.f09_g17.????-MM.EEE.pop.h.NONEXISTANT_FIELD.*.nc')
    filetype = '.pop.h.'
    ens = 3
    start_years = [1986, 1987, 1988]
    stmon = 2

    nested_files = nested_file_list_by_year(filetemplate, filetype, ens, start_years, stmon)

    assert nested_files[0] == []


def test_time_set_midmonth():
    """
    Test the time_set_midmonth function.
    """
    ds = xr.Dataset(
        {"foo": ("time", np.arange(2))},
        coords={
            "time": [
                cftime.DatetimeNoLeap(1980, 6, 1),
                cftime.DatetimeNoLeap(1980, 6, 30),
            ]
        },
    )

    out = data_access_smyle.time_set_midmonth(ds, "time")

    assert list(out.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_smyle_time_set_midmonth_preserves_feb29_month_end():
    ds = xr.Dataset(
        {"foo": ("time", np.arange(3))},
        coords={"time": pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"])},
    )

    out = data_access_smyle.time_set_midmonth(ds, "time")

    assert list(out.time.values) == [
        np.datetime64("2000-01-15T00:00:00.000000000"),
        np.datetime64("2000-02-15T00:00:00.000000000"),
        np.datetime64("2000-03-15T00:00:00.000000000"),
    ]


# ------------------------------------------------------------------------
# data access cesm smyle
# ------------------------------------------------------------------------
def _benchmark_dataset(time_values):
    return xr.Dataset(
        {"TREFHT": (("Y", "L", "M"), np.ones((2, 3, 1)))},
        coords={
            "Y": ["1980110100", "1981110100"],
            "L": [3, 6, 9],
            "M": ["EN01"],
            "time": (("Y", "L"), time_values),
        },
    )


def test_expected_verification_time_uses_init_tag_and_lead():
    result = smyle.expected_verification_time(
        ["1980110100", "1981110100"],
        [3, 6, 9],
    )

    assert list(result.isel(Y=0).values) == [
        cftime.DatetimeNoLeap(1981, 1, 15),
        cftime.DatetimeNoLeap(1981, 4, 15),
        cftime.DatetimeNoLeap(1981, 7, 15),
    ]
    assert result.isel(Y=1, L=0).item() == cftime.DatetimeNoLeap(1982, 1, 15)


def test_e3sm_verification_time_uses_init_tag_and_lead():
    result = e3sm._verification_time_from_init_tags(
        ["1980050100", "1981050100"],
        [3, 6, 9],
    )

    assert list(result.isel(Y=0).values) == [
        cftime.DatetimeNoLeap(1980, 7, 15),
        cftime.DatetimeNoLeap(1980, 10, 15),
        cftime.DatetimeNoLeap(1981, 1, 15),
    ]


def test_ensure_verification_time_repairs_scrambled_benchmark_dates():
    bad_time = np.array(
        [
            [
                cftime.DatetimeNoLeap(2010, 1, 15),
                cftime.DatetimeNoLeap(2010, 4, 15),
                cftime.DatetimeNoLeap(2010, 7, 15),
            ],
            [
                cftime.DatetimeNoLeap(1985, 1, 15),
                cftime.DatetimeNoLeap(1985, 4, 15),
                cftime.DatetimeNoLeap(1985, 7, 15),
            ],
        ],
        dtype=object,
    )
    dataset = _benchmark_dataset(bad_time)

    with pytest.warns(UserWarning, match="Repairing 6 inconsistent"):
        result = smyle.ensure_verification_time(dataset, init_month=11)

    assert smyle.verification_time_mismatch_count(result, init_month=11) == 0
    assert result.time.isel(Y=0, L=0).item() == cftime.DatetimeNoLeap(1981, 1, 15)
    assert result.attrs["verification_time_repaired_count"] == 6


def test_benchmark_path_resolves_standard_diagnostic_layout(tmp_path):
    filename = smyle.benchmark_filename("TREFHT", 11)
    expected = tmp_path / "leadtime_acc" / "inputs" / "atm" / "TREFHT" / filename
    expected.parent.mkdir(parents=True)
    expected.touch()

    assert smyle.benchmark_path("TREFHT", 11, tmp_path) == expected


def test_benchmark_path_reports_all_candidates_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Benchmark file not found"):
        smyle.benchmark_path("TREFHT", 11, tmp_path)


# ------------------------------------------------------------------------
# chunking policy
# ------------------------------------------------------------------------
def test_e3sm_defers_concat_dimension_chunks():
    open_chunks, post_chunks = data_access_e3sm._split_open_and_post_chunks(
        {"Y": 1, "L": 12, "M": -1, "lat": 90, "lon": 180}
    )

    assert open_chunks == {"L": 12, "lat": 90, "lon": 180}
    assert post_chunks == {"Y": 1, "M": -1}


def test_cesm_smyle_defers_concat_dimension_chunks():
    open_chunks, post_chunks = data_access_cesm_smyle._split_open_and_post_chunks(
        {"Y": -1, "L": 12, "M": 1, "lat": 96, "lon": 144}
    )

    assert open_chunks == {"L": 12, "lat": 96, "lon": 144}
    assert post_chunks == {"Y": -1, "M": 1}


def test_none_chunks_use_native_open_chunks():
    assert data_access_e3sm._split_open_and_post_chunks(None) == ({}, {})
    assert data_access_cesm_smyle._split_open_and_post_chunks(None) == ({}, {})


# ------------------------------------------------------------------------
# cesm smyle benchmark notebook
# ------------------------------------------------------------------------
NOTEBOOK = (
    Path(__file__).parents[1]
    / "jupyter"
    / "0_run_cesm_smyle_benchmark.ipynb"
)


def _notebook_source():
    notebook = json.loads(NOTEBOOK.read_text())
    return "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )


def test_benchmark_notebook_has_a_bounded_restartable_driver():
    source = _notebook_source()

    assert '(candidate / "esp_lab").is_dir()' in source
    assert 'sys.path.insert(0, str(REPO_ROOT))' in source
    assert 'import esp_lab' not in source
    assert "/global/homes/" not in source
    assert "restart_notebook_cluster" in source
    assert "close_notebook_resources(globals())" in source
    assert "use_dask = True" in source
    assert "workers = 4" in source
    assert 'memory_limit = "4GB"' in source
    assert "workers = 32" not in source
    assert "prep.existing_benchmark_issues" in source
    assert "if unsuccessful:" in source
    assert "Benchmark output validation failed" in source


def test_benchmark_notebook_code_cells_compile():
    notebook = json.loads(NOTEBOOK.read_text())
    shell = InteractiveShell.instance()

    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        transformed = shell.transform_cell("".join(cell.get("source", [])))
        compile(transformed, f"benchmark notebook cell {index}", "exec")


# ------------------------------------------------------------------------
# data access e3sm
# ------------------------------------------------------------------------
def _dataset_with_time(times):
    return xr.Dataset(
        {"TS": ("time", np.arange(len(times), dtype=float))},
        coords={"time": times},
    )


def test_time_set_midmonth_keeps_represented_month_from_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 5, 1),
            cftime.DatetimeNoLeap(1980, 6, 1),
        ]
    )
    ds.encoding["source"] = "/tmp/TS_198005_198006.nc"

    res = e3sm.time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_shifts_following_month_from_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 6, 1),
            cftime.DatetimeNoLeap(1980, 7, 1),
        ]
    )
    ds.encoding["source"] = "/tmp/TS_198005_198006.nc"

    res = e3sm.time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_shifts_day_one_without_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 6, 1),
            cftime.DatetimeNoLeap(1980, 7, 1),
        ]
    )

    res = e3sm.time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_keeps_end_of_month_without_filename():
    ds = _dataset_with_time(
        [
            cftime.DatetimeNoLeap(1980, 5, 31),
            cftime.DatetimeNoLeap(1980, 6, 30),
        ]
    )

    res = e3sm.time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_uses_bounds_before_filename():
    ds = xr.Dataset(
        {
            "TS": ("time", np.arange(2, dtype=float)),
            "time_bnds": (
                ("time", "bnds"),
                [
                    [cftime.DatetimeNoLeap(1980, 5, 1), cftime.DatetimeNoLeap(1980, 6, 1)],
                    [cftime.DatetimeNoLeap(1980, 6, 1), cftime.DatetimeNoLeap(1980, 7, 1)],
                ],
            ),
        },
        coords={
            "time": [
                cftime.DatetimeNoLeap(1980, 6, 1),
                cftime.DatetimeNoLeap(1980, 7, 1),
            ],
            "bnds": [0, 1],
        },
    )
    ds["time"].attrs["bounds"] = "time_bnds"
    ds.encoding["source"] = "/tmp/TS_198006_198007.nc"

    res = e3sm.time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(1980, 5, 15),
        cftime.DatetimeNoLeap(1980, 6, 15),
    ]


def test_time_set_midmonth_preserves_datetime64_calendar():
    ds = _dataset_with_time(pd.date_range("1980-06-01", periods=2, freq="MS"))

    res = e3sm.time_set_midmonth(ds, "time")

    assert np.issubdtype(res.time.dtype, np.datetime64)
    assert list(res.time.values) == [
        np.datetime64("1980-05-15T00:00:00.000000000"),
        np.datetime64("1980-06-15T00:00:00.000000000"),
    ]


def test_model_drop_feb29_datetime64():
    ds = _dataset_with_time(pd.to_datetime(["2000-02-28", "2000-02-29", "2000-03-01"]))

    res = e3sm.drop_feb29(ds)

    assert list(res.time.values) == [
        np.datetime64("2000-02-28T00:00:00.000000000"),
        np.datetime64("2000-03-01T00:00:00.000000000"),
    ]


def test_time_set_midmonth_preserves_feb29_month_end():
    ds = _dataset_with_time(pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"]))

    res = e3sm.time_set_midmonth(ds, "time")

    assert list(res.time.values) == [
        np.datetime64("2000-01-15T00:00:00.000000000"),
        np.datetime64("2000-02-15T00:00:00.000000000"),
        np.datetime64("2000-03-15T00:00:00.000000000"),
    ]


def test_get_monthly_data_uses_resolved_files_without_archive_discovery(monkeypatch):
    resolved = [["/archive/case/EN00/TWS_200005_200006.nc"]]

    def forbid_discovery(**kwargs):
        raise AssertionError("archive discovery should be skipped")

    def fake_open_mfdataset(files, **kwargs):
        assert files == resolved
        return xr.Dataset(
            {"TWS": (("Y", "M", "L"), np.ones((1, 1, 2)))},
            coords={"L": [1, 2]},
        )

    monkeypatch.setattr(data_access_e3sm, "_nested_files_and_members_by_init", forbid_discovery)
    monkeypatch.setattr(data_access_e3sm.xr, "open_mfdataset", fake_open_mfdataset)

    result = data_access_e3sm.get_monthly_data(
        data_dir="/archive",
        case_prefix="case",
        members=["EN00"],
        init_tags=["2000050100"],
        field="TWS",
        nlead=2,
        resolved_files=resolved,
    )

    assert result.sizes == {"Y": 1, "L": 2, "M": 1}
    assert result.Y.values.tolist() == ["2000050100"]


def _fake_member_archive(monkeypatch, module, present):
    """Patch discovery so ``present[init]`` lists the members found per init.

    Each fake file holds its member index as data, so the test can check
    that the M label matches the data stacked under it.
    """
    def fake_file_dict(*, member, **kwargs):
        return {
            init: f"/archive/{init}/{member}/{member}.nc"
            for init, members in present.items() if member in members
        }

    opened = []

    def fake_open_mfdataset(files, **kwargs):
        opened.append(files)
        data = np.array([
            [[float(Path(f).stem[2:])] * 2 for f in group] for group in files
        ])
        return xr.Dataset(
            {"TS": (("Y", "M", "L"), data)}, coords={"L": [1, 2]}
        )

    monkeypatch.setattr(module, "file_dict", fake_file_dict)
    monkeypatch.setattr(module.xr, "open_mfdataset", fake_open_mfdataset)
    return opened


def _load_partial(module, members, init_tags):
    kwargs = dict(
        data_dir="/archive", members=members, init_tags=init_tags,
        field="TS", nlead=2, require_all_members=False,
    )
    if module is data_access_e3sm:
        kwargs["case_prefix"] = "case"
    return module.get_monthly_data(**kwargs)


@pytest.mark.parametrize("module", [data_access_e3sm, smyle])
def test_partial_members_are_labelled_from_discovered_files(monkeypatch, module):
    inits = ["2000050100", "2001050100"]
    _fake_member_archive(
        monkeypatch, module, {init: ["EN02", "EN03"] for init in inits}
    )

    with pytest.warns(UserWarning, match="missing \\['EN01'\\]"):
        result = _load_partial(module, ["EN01", "EN02", "EN03"], inits)

    assert result.M.values.tolist() == ["EN02", "EN03"]
    np.testing.assert_array_equal(
        result.TS.isel(Y=0, L=0).values, [2.0, 3.0]
    )


@pytest.mark.parametrize("module", [data_access_e3sm, smyle])
def test_differing_member_sets_fail_before_opening(monkeypatch, module):
    opened = _fake_member_archive(monkeypatch, module, {
        "2000050100": ["EN01", "EN02"],
        "2001050100": ["EN02", "EN03"],
    })

    with pytest.raises(ValueError, match="Members differ across initializations"):
        _load_partial(module, ["EN01", "EN02", "EN03"], ["2000050100", "2001050100"])
    assert opened == []


def test_resolved_files_reject_partial_member_groups(monkeypatch):
    monkeypatch.setattr(
        data_access_e3sm.xr, "open_mfdataset",
        lambda *a, **k: pytest.fail("open_mfdataset should not be reached"),
    )
    with pytest.raises(ValueError, match="every requested member"):
        data_access_e3sm.get_monthly_data(
            data_dir="/archive", case_prefix="case",
            members=["EN00", "EN01"], init_tags=["2000050100"],
            field="TWS", nlead=2, require_all_members=False,
            resolved_files=[["/archive/case/EN01/TWS.nc"]],
        )


# ------------------------------------------------------------------------
# e3sm mask
# ------------------------------------------------------------------------
def _make_da():
    lat = np.linspace(-90, 90, 100)
    lon = np.linspace(0, 359, 100)
    data = np.ones((100, 100))
    return xr.DataArray(data, coords={"lat": lat, "lon": lon}, dims=["lat", "lon"])


def test_e3sm_region_mask_shape():
    da = _make_da()
    mask = e3sm_region_mask(da, [-170, -120, -5, 5])
    assert mask.shape == da.shape


def test_e3sm_regional_weights_zero_outside_region():
    da = _make_da()
    mask = e3sm_region_mask(da, [-170, -120, -5, 5])
    weights = e3sm_regional_weights(da, [-170, -120, -5, 5])
    bool_mask = mask.astype(bool)
    assert (weights.where(~bool_mask).fillna(0) == 0).all()


def test_e3sm_regional_weights_nonzero_inside_region():
    da = _make_da()
    mask = e3sm_region_mask(da, [-170, -120, -5, 5])
    weights = e3sm_regional_weights(da, [-170, -120, -5, 5])
    bool_mask = mask.astype(bool)
    assert weights.where(bool_mask).count().values > 0


def test_e3sm_region_mask_treats_zero_to_360_as_full_longitude():
    da = xr.DataArray(
        np.ones((3, 4)),
        dims=("lat", "lon"),
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]},
    )

    mask = e3sm_region_mask(da, [0.0, 360.0, -20.0, 20.0])

    assert mask.sel(lat=0.0).all()
    assert not mask.sel(lat=-30.0).any()
    assert not mask.sel(lat=30.0).any()


# ------------------------------------------------------------------------
# e3sm regional statistics
# ------------------------------------------------------------------------
def _uniform_global_field():
    lat = np.linspace(-90, 90, 100)
    lon = np.linspace(0, 359, 100)
    return xr.DataArray(
        np.ones((lat.size, lon.size)),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
    )


def test_nino34_mask_is_nonempty_and_respects_latitude_bounds():
    field = _uniform_global_field()

    mask = e3sm_region_mask(field, [170, 240, -5, 5])

    assert int(mask.sum()) > 0, "Niño3.4 must contain grid cells on a 0–360 grid"
    selected_lat = field.lat.where(mask.any("lon"), drop=True)
    assert float(selected_lat.min()) >= -5
    assert float(selected_lat.max()) <= 5


def test_equivalent_longitude_conventions_select_identical_region():
    field = _uniform_global_field()

    positive = e3sm_region_mask(field, [190, 240, -5, 5])
    negative = e3sm_region_mask(field, [-170, -120, -5, 5])

    xr.testing.assert_identical(negative, positive)


# ------------------------------------------------------------------------
# data access obs
# ------------------------------------------------------------------------
_MODULE_PATH = Path(__file__).resolve().parents[1] / "esp_lab" / "data_access_obs.py"
_SPEC = importlib.util.spec_from_file_location("data_access_obs", _MODULE_PATH)
obs_access = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(obs_access)


def _write_monthly_obs(path, var_name="PRECT"):
    time = [pd.Timestamp(2000, month, 15) for month in range(1, 13)]
    ds = xr.Dataset(
        {
            var_name: (
                ("time", "lat", "lon"),
                np.ones((12, 2, 3), dtype=np.float32),
            )
        },
        coords={
            "time": time,
            "lat": [-45.0, 45.0],
            "lon": [0.0, 120.0, 240.0],
        },
    )
    ds.to_netcdf(path)


def test_get_monthly_data_falls_back_to_native_obs_filename(tmp_path):
    product_dir = tmp_path / "GPCP_v2.3"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "PRECT_200001_200012.nc")

    ds = obs_access.get_monthly_data(
        obs_dir=str(tmp_path),
        product="GPCP_v2.3",
        field="PRECT",
        field_map={"PRECT": "pr"},
        start_year=2000,
        end_year=2000,
        harmonize_time=False,
    )

    assert list(ds.data_vars) == ["pr"]
    assert ds["pr"].sizes == {"time": 12, "lat": 2, "lon": 3}


def test_get_monthly_data_can_preserve_native_obs_variable_name(tmp_path):
    product_dir = tmp_path / "GPCP_v2.3"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "PRECT_200001_200012.nc")

    ds = obs_access.get_monthly_data(
        obs_dir=str(tmp_path),
        product="GPCP_v2.3",
        field="PRECT",
        field_map={"PRECT": "PRECT"},
        start_year=2000,
        end_year=2000,
        harmonize_time=False,
    )

    assert list(ds.data_vars) == ["PRECT"]
    assert ds["PRECT"].sizes == {"time": 12, "lat": 2, "lon": 3}


def test_obs_region_mask_treats_zero_to_360_as_full_longitude():
    da = xr.DataArray(
        np.ones((3, 4)),
        dims=("lat", "lon"),
        coords={"lat": [-30.0, 0.0, 30.0], "lon": [0.0, 90.0, 180.0, 270.0]},
    )

    mask = obs_access.obs_region_mask(da, [0.0, 360.0, -20.0, 20.0])

    assert mask.sel(lat=0.0).all()
    assert not mask.sel(lat=-30.0).any()
    assert not mask.sel(lat=30.0).any()


def test_hadisst_sst_masks_cells_ever_ice_covered_and_keeps_land_missing(tmp_path):
    # HadISST1.1 SST is missing over land and, in the archive, under sea ice.
    # Any cell where sic reaches 0.15 in some month is masked for the whole
    # record, whatever SST the file holds there; cells below 0.15 are kept.
    product_dir = tmp_path / "HadISST1.1"
    product_dir.mkdir()
    _write_monthly_obs(product_dir / "sst_200001_200012.nc", var_name="sst")
    _write_monthly_obs(product_dir / "sic_200001_200012.nc", var_name="sic")
    with xr.open_dataset(product_dir / "sst_200001_200012.nc") as ds:
        sst = ds.load()
    with xr.open_dataset(product_dir / "sic_200001_200012.nc") as ds:
        sic = ds.load()
    sic["sic"][:] = 0.0
    sst["sst"][:, 0, 0] = np.nan  # land
    sic["sic"][:, 0, 0] = np.nan
    sic["sic"][2, 1, 1] = 0.5  # ice in one month only, SST missing then
    sst["sst"][2, 1, 1] = np.nan
    sic["sic"][5, 0, 2] = 0.15  # at the threshold, SST present (a filled value)
    sst["sst"][5, 0, 2] = -1.8
    sic["sic"][:, 1, 2] = 0.1  # below the threshold
    sst.to_netcdf(product_dir / "sst_200001_200012.nc")
    sic.to_netcdf(product_dir / "sic_200001_200012.nc")

    for ds in (
        obs_access.get_monthly_data(obs_dir=str(tmp_path), product="HadISST1.1", field="sst",
                                    harmonize_time=False),
        obs_access.get_monthly_data_from_pattern(str(product_dir / "sst_*.nc"), field="sst",
                                                 harmonize_time=False),
        obs_access.get_monthly_data(obs_dir=str(tmp_path), product="HadISST1.1", field="sst",
                                    start_year=2000, end_year=2000, harmonize_time=False),
    ):
        assert bool(ds["sst"][:, 0, 0].isnull().all())
        assert bool(ds["sst"][:, 1, 1].isnull().all())
        assert bool(ds["sst"][:, 0, 2].isnull().all())
        np.testing.assert_allclose(ds["sst"][:, 1, 2], 1.0)
        np.testing.assert_allclose(ds["sst"][:, 1, 0], 1.0)
        assert ds["sst"].attrs["sea_ice_mask_version"] == obs_access.SEA_ICE_SST_MASK_VERSION

    identity = obs_access.sea_ice_sst_mask_identity(product_dir / "sst_200001_200012.nc")
    assert identity["sic_file"] == "sic_200001_200012.nc"
    assert identity["version"] == obs_access.SEA_ICE_SST_MASK_VERSION
    assert obs_access.sea_ice_sst_mask_identity(tmp_path / "GPCP_v2.3" / "PRECT_200001_200012.nc") is None

    assert obs_access.obs_file_pattern(tmp_path, "HadISST1.1", "sst") == f"{tmp_path}/HadISST1.1/sst_*.nc"
    sic_loaded = obs_access.get_monthly_data_from_pattern(str(product_dir / "sic_*.nc"), field="sic",
                                                          harmonize_time=False)
    assert bool(sic_loaded["sic"][:, 0, 0].isnull().all())
    np.testing.assert_allclose(sic_loaded["sic"][2, 1, 1], 0.5)


# ------------------------------------------------------------------------
# observation monthly preprocessing
# ------------------------------------------------------------------------
def test_preprocessor_monthly_datetime64():
    time_pd = pd.date_range("1999-01-01", periods=24, freq="MS")
    ds = xr.Dataset({"obs_var": ("time", np.random.rand(24))}, coords={"time": time_pd})
    res = preprocessor_monthly(ds, field="obs_var", start_year=2000, end_year=2000, harmonize_time=True)
    # Month-start observational timestamps should stay in their represented
    # month instead of being shifted backward.
    assert len(res.time) == 12


def test_preprocessor_monthly_cftime():
    time_cf = [cftime.DatetimeNoLeap(y, m, 1) for y in [1999, 2000] for m in range(1, 13)]
    ds = xr.Dataset({"obs_var": ("time", np.random.rand(24))}, coords={"time": time_cf})
    res = preprocessor_monthly(ds, field="obs_var", start_year="2000", end_year="2000", harmonize_time=True)
    assert len(res.time) == 12


def test_transform_to_mid_month_keeps_existing_midmonth():
    time_cf = [cftime.DatetimeNoLeap(2000, m, 15) for m in range(1, 4)]
    ds = xr.Dataset({"obs_var": ("time", np.arange(3))}, coords={"time": time_cf})

    res = transform_to_mid_month(ds)

    assert list(res.time.values) == time_cf


def test_transform_to_mid_month_uses_bounds_for_following_month_start():
    ds = xr.Dataset(
        {
            "obs_var": ("time", np.arange(2)),
            "time_bnds": (
                ("time", "bnds"),
                [
                    [cftime.DatetimeNoLeap(2000, 1, 1), cftime.DatetimeNoLeap(2000, 2, 1)],
                    [cftime.DatetimeNoLeap(2000, 2, 1), cftime.DatetimeNoLeap(2000, 3, 1)],
                ],
            ),
        },
        coords={
            "time": [
                cftime.DatetimeNoLeap(2000, 2, 1),
                cftime.DatetimeNoLeap(2000, 3, 1),
            ],
            "bnds": [0, 1],
        },
    )
    ds["time"].attrs["bounds"] = "time_bnds"

    res = transform_to_mid_month(ds)

    assert list(res.time.values) == [
        cftime.DatetimeNoLeap(2000, 1, 15),
        cftime.DatetimeNoLeap(2000, 2, 15),
    ]


def test_transform_to_mid_month_preserves_datetime64_calendar():
    time_pd = pd.date_range("2000-01-01", periods=2, freq="MS")
    ds = xr.Dataset({"obs_var": ("time", np.arange(2))}, coords={"time": time_pd})

    res = transform_to_mid_month(ds)

    assert np.issubdtype(res.time.dtype, np.datetime64)
    assert list(res.time.values) == [
        np.datetime64("2000-01-15T00:00:00.000000000"),
        np.datetime64("2000-02-15T00:00:00.000000000"),
    ]


def test_drop_feb29_datetime64():
    time_pd = pd.to_datetime(["2000-02-28", "2000-02-29", "2000-03-01"])
    ds = xr.Dataset({"obs_var": ("time", np.arange(3))}, coords={"time": time_pd})

    res = data_access_obs.drop_feb29(ds)

    assert list(res.time.values) == [
        np.datetime64("2000-02-28T00:00:00.000000000"),
        np.datetime64("2000-03-01T00:00:00.000000000"),
    ]


def test_preprocessor_monthly_preserves_feb29_month_end():
    time_pd = pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"])
    ds = xr.Dataset({"obs_var": ("time", np.arange(3))}, coords={"time": time_pd})

    res = preprocessor_monthly(ds, field="obs_var", harmonize_time=True)

    assert list(res.time.dt.month.values) == [1, 2, 3]
    assert list(res.time.dt.day.values) == [15, 15, 15]
    assert list(res.obs_var.values) == [0, 1, 2]


# ------------------------------------------------------------------------
# observation time selection
# ------------------------------------------------------------------------
@pytest.mark.parametrize("bounds", [(2000, 2002), ("2000", "2002")])
def test_crop_time_datetime64_accepts_integer_and_string_years(bounds):
    ds = xr.Dataset(
        {"data": ("time", [1, 2, 3, 4, 5])},
        coords={"time": pd.date_range("1999-01-01", periods=5, freq="YS")}
    )
    result = crop_time(ds, start_year=bounds[0], end_year=bounds[1])

    np.testing.assert_array_equal(result.time.dt.year, [2000, 2001, 2002])
    np.testing.assert_array_equal(result.data, [2, 3, 4])


def test_crop_time_cftime():
    time_cftime = [cftime.DatetimeNoLeap(y, 1, 1) for y in [1999, 2000, 2001, 2002, 2003]]
    ds = xr.Dataset({"data": ("time", [1, 2, 3, 4, 5])}, coords={"time": time_cftime})
    result = crop_time(ds, start_year="2000", end_year="2002")

    np.testing.assert_array_equal(result.time.dt.year, [2000, 2001, 2002])
    np.testing.assert_array_equal(result.data, [2, 3, 4])


def test_crop_time_integer_coords():
    ds = xr.Dataset(
        {"data": ("time", [1, 2, 3, 4, 5])},
        coords={"time": [1999, 2000, 2001, 2002, 2003]}
    )
    result = crop_time(ds, start_year=2000, end_year=2002)

    np.testing.assert_array_equal(result.time, [2000, 2001, 2002])
    np.testing.assert_array_equal(result.data, [2, 3, 4])


def test_crop_time_without_time_coordinate_returns_equivalent_dataset():
    source = xr.Dataset({"data": ("station", [1, 2, 3])})

    result = crop_time(source, start_year=2000, end_year=2002)

    xr.testing.assert_identical(result, source)


def test_crop_time_rejects_reversed_year_bounds():
    source = xr.Dataset(
        {"data": ("time", [1, 2])},
        coords={"time": pd.date_range("2000-01-01", periods=2, freq="YS")},
    )

    with pytest.raises(ValueError, match="must be <="):
        crop_time(source, start_year=2002, end_year=2000)


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc to count open files")
def test_closing_a_loaded_observation_dataset_releases_its_file(tmp_path):
    import os

    from esp_lab import data_access_obs

    path = tmp_path / "tas.nc"
    time = pd.date_range("1990-01-15", periods=24, freq="MS")
    xr.Dataset({"tas": (("time", "lat", "lon"), np.ones((24, 2, 2)))},
               coords={"time": time, "lat": [0.0, 1.0], "lon": [0.0, 1.0]}).to_netcdf(path)

    def open_files():
        return sum(os.path.realpath(f"/proc/self/fd/{fd}") == str(path) for fd in os.listdir("/proc/self/fd"))

    dataset = data_access_obs.get_monthly_data_from_pattern(str(path), "tas", start_year="1990", end_year="1991")
    dataset["tas"].load()
    assert open_files() == 1
    dataset.close()
    assert open_files() == 0
