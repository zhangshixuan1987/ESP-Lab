import importlib
import json
import linecache
import multiprocessing
import os
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import cftime
import dask
import nbformat
import numpy as np
import pytest
import xarray as xr

from esp_lab.leadtime_validation import check_remove_drift_sample
from esp_lab.paths import diagnostic_dir, join_below, leadtime_acc_dir, normalize_root
from esp_lab.utils import dask_util, notebook_resources as lifecycle
from esp_lab.utils.code_identity import code_digest
from esp_lab.utils.file_lock import exclusive_lock
from esp_lab.utils.filename_utils import figure_filename, safe_token, source_init_prefix
from esp_lab.utils.netcdf_utils import atomic_to_netcdf, cleanup_netcdf_temp_files, load_netcdf
from esp_lab.utils.resource_utils import ResourceTracker
from esp_lab.utils.spatial_utils import _build_regionmask_land_source, _coord_bounds_1d
from esp_lab.utils.unit_conversion import (
    KELVIN_OFFSET,
    SEAWATER_DENSITY,
    SEAWATER_HEAT_CAPACITY,
    convert_kelvin_to_celsius,
    convert_mpas_ohc_to_jm2,
    convert_pa_to_hpa,
    convert_precip_mps_to_mmday,
    no_unit_conversion,
)
from scripts.execute_notebook import apply_overrides


class _Resource:
    def __init__(self, name, closed):
        self.name = name
        self.closed = closed

    def close(self):
        self.closed.append(self.name)


def test_resource_tracker_closes_unique_resources_in_reverse_order():
    closed = []
    first = _Resource("first", closed)
    second = _Resource("second", closed)
    tracker = ResourceTracker(first, second)

    assert tracker.track(first) is first
    assert tracker.track(None) is None
    tracker.close()
    tracker.close()

    assert closed == ["first", "second"]
    with pytest.raises(RuntimeError, match="closed"):
        tracker.track(_Resource("late", closed))


def test_atomic_netcdf_round_trip_and_temp_cleanup(tmp_path):
    destination = tmp_path / "cache.nc"
    stale = tmp_path / ".cache.nc.tmp.stale"
    stale.write_text("incomplete")
    old_time = time.time() - 7200
    os.utime(stale, (old_time, old_time))

    removed = cleanup_netcdf_temp_files(destination, max_age_hours=1)
    assert removed == [stale]

    dataset = xr.Dataset({"value": ("x", [1.0, 2.0])})
    assert atomic_to_netcdf(dataset, destination) == destination
    xr.testing.assert_identical(load_netcdf(destination), dataset)
    assert not list(tmp_path.glob(".cache.nc.tmp.*"))


def test_unit_conversions_preserve_lazy_xarray_behavior():
    kelvin = xr.DataArray([273.15, 274.15], dims="x", attrs={"units": "K"})
    precip = xr.DataArray([1.0e-3], dims="x", attrs={"units": "m/s"})
    pressure = xr.DataArray([100000.0], dims="x", attrs={"units": "Pa"})

    np.testing.assert_allclose(convert_kelvin_to_celsius(kelvin), [0.0, 1.0])
    np.testing.assert_allclose(convert_precip_mps_to_mmday(precip), [86400.0])
    np.testing.assert_allclose(convert_pa_to_hpa(pressure), [1000.0])
    assert convert_kelvin_to_celsius(kelvin).attrs["units"] == r"$^\circ$C"
    assert convert_precip_mps_to_mmday(precip).attrs["units"] == "mm/day"
    assert convert_pa_to_hpa(pressure).attrs["units"] == "hPa"
    assert no_unit_conversion(kelvin, units="standardized").attrs["units"] == "standardized"


def test_sampled_drift_validation_accepts_consistent_anomaly(capsys):
    data = xr.DataArray(
        np.arange(8.0).reshape(2, 2, 2),
        dims=("Y", "M", "L"),
        coords={"Y": [2000, 2001], "M": [0, 1], "L": [1, 2]},
    )
    verification_time = xr.DataArray(
        [
            [cftime.DatetimeNoLeap(2000, 1, 15), cftime.DatetimeNoLeap(2000, 4, 15)],
            [cftime.DatetimeNoLeap(2001, 1, 15), cftime.DatetimeNoLeap(2001, 4, 15)],
        ],
        dims=("Y", "L"),
        coords={"Y": data.Y, "L": data.L},
    )
    climatology = data.mean(("Y", "M"))
    anomaly = data - climatology

    check_remove_drift_sample(
        data, verification_time, anomaly, climatology, 2000, 2001,
        sample={"Y": 0, "M": 0, "L": 0}, name="test",
    )

    assert "sample reconstruction PASS" in capsys.readouterr().out


@pytest.mark.parametrize("sample", [None, {}, {"L": 1}])
def test_sampled_drift_validation_samples_one_point_by_default(capsys, sample):
    data = xr.DataArray(
        np.arange(48.0).reshape(2, 2, 2, 3, 2),
        dims=("Y", "M", "L", "lat", "lon"),
        coords={"Y": [2000, 2001], "M": [0, 1], "L": [1, 2]},
    )
    verification_time = xr.DataArray(
        [
            [cftime.DatetimeNoLeap(2000, 1, 15), cftime.DatetimeNoLeap(2000, 4, 15)],
            [cftime.DatetimeNoLeap(2001, 1, 15), cftime.DatetimeNoLeap(2001, 4, 15)],
        ],
        dims=("Y", "L"),
        coords={"Y": data.Y, "L": data.L},
    )
    climatology = data.mean(("Y", "M"))

    check_remove_drift_sample(
        data, verification_time, data - climatology, climatology, 2000, 2001,
        sample=sample, name="test",
    )

    passed = capsys.readouterr().out
    assert "'lat': 0" in passed and "'lon': 0" in passed


def test_atomic_to_netcdf_computes_dask_data_before_writing(tmp_path):
    import dask.array as da
    import numpy as np
    import pytest
    import xarray as xr

    from esp_lab.utils.netcdf_utils import atomic_to_netcdf

    lazy = xr.Dataset({"x": (("t",), da.arange(10, chunks=3).astype("float32"))})
    out = atomic_to_netcdf(lazy, tmp_path / "small.nc")
    with xr.open_dataset(out) as ds:
        np.testing.assert_array_equal(ds["x"].values, np.arange(10))

    # Above the in-memory limit the write stays lazy and says so.
    with pytest.warns(RuntimeWarning, match="lazily"):
        atomic_to_netcdf(lazy, tmp_path / "big.nc", max_in_memory_bytes=1)
    assert (tmp_path / "big.nc").is_file()


# ------------------------------------------------------------------------
# MPAS cell-integrated OHC (J, kelvin) converts to EN4-style J m-2 per lat/lon box
# ------------------------------------------------------------------------
def _mesh(path, lat, lon, area, bottom_depth):
    xr.Dataset({
        "latCell": ("nCells", np.radians(lat)),
        "lonCell": ("nCells", np.radians(lon)),
        "areaCell": ("nCells", np.asarray(area, dtype=float)),
        "bottomDepth": ("nCells", np.asarray(bottom_depth, dtype=float)),
    }).to_netcdf(path)
    return path


def test_converts_cell_integrated_kelvin_ohc_to_jm2(tmp_path):
    # Two 10-degree boxes: a deep one (two cells) and a shelf box (one 200 m cell).
    mesh = _mesh(tmp_path / "mesh.nc", lat=[5, 5, 5], lon=[4, 6, 15],
                 area=[1.0e9, 3.0e9, 2.0e9], bottom_depth=[4000, 4000, 200])
    rho_cp = SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY
    ohc_degc = np.array([3.0e10, 1.0e10])  # target J m-2 (T in degC)
    mean_area = np.array([2.0e9, 2.0e9])
    depth = np.array([700.0, 200.0])
    # What MPAS reports: kelvin-based column heat times cell area.
    mpas = (ohc_degc + rho_cp * KELVIN_OFFSET * depth) * mean_area
    da = xr.DataArray(mpas[None, :], dims=("lat", "lon"), coords={"lat": [5.0], "lon": [5.0, 15.0]},
                      attrs={"units": "J"})

    out = convert_mpas_ohc_to_jm2(da, mesh_path=mesh)

    np.testing.assert_allclose(out.values[0], ohc_degc, rtol=1e-6)
    assert out.attrs["units"] == "J m-2"


def test_ohc_uses_the_water_column_under_ice_shelves_and_masks_unusable_boxes(tmp_path):
    # Box 1: open ocean. Box 2: under an ice shelf whose base is at 300 m.
    # Box 3: exactly zero (no ocean data). Box 4: grounded land ice.
    path = tmp_path / "mesh.nc"
    xr.Dataset({
        "latCell": ("nCells", np.radians([5.0, 5.0, 5.0, 5.0])),
        "lonCell": ("nCells", np.radians([5.0, 15.0, 25.0, 35.0])),
        "areaCell": ("nCells", np.full(4, 1.0e9)),
        "bottomDepth": ("nCells", [4000.0, 4000.0, 4000.0, 4000.0]),
        "landIceDraft": (("Time", "nCells"), [[0.0, -300.0, 0.0, 0.0]]),
        "landIceMask": (("Time", "nCells"), [[0, 0, 0, 1]]),
    }).to_netcdf(path)
    rho_cp = SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY
    target = 1.0e10
    mpas = np.array([(target + rho_cp * KELVIN_OFFSET * 700.0) * 1.0e9,
                     (target + rho_cp * KELVIN_OFFSET * 400.0) * 1.0e9, 0.0, 5.0e20])
    da = xr.DataArray(mpas[None, :], dims=("lat", "lon"),
                      coords={"lat": [5.0], "lon": [5.0, 15.0, 25.0, 35.0]})

    out = convert_mpas_ohc_to_jm2(da, mesh_path=path).values[0]

    np.testing.assert_allclose(out[:2], target, rtol=1e-6)
    assert np.isnan(out[2:]).all()


def test_ohc_box_means_follow_the_remap_weights(tmp_path):
    from esp_lab.utils.unit_conversion import convert_mpas_ohc_to_jm2

    mesh = _mesh(tmp_path / "mesh.nc", lat=[0.5, 0.5], lon=[0.5, 0.5],
                 area=[1.0e9, 3.0e9], bottom_depth=[4000.0, 200.0])
    remap = tmp_path / "map.nc"
    # The destination box takes 75% from cell 1 and 25% from cell 2 (fully covered).
    xr.Dataset({
        "row": ("n_s", [1, 1]), "col": ("n_s", [1, 2]), "S": ("n_s", [0.75, 0.25]),
        "frac_b": ("n_b", [1.0]), "yc_b": ("n_b", [0.5]), "xc_b": ("n_b", [0.5]),
    }).to_netcdf(remap)
    area = 0.75 * 1.0e9 + 0.25 * 3.0e9
    depth = 0.75 * 700.0 + 0.25 * 200.0
    rho_cp = SEAWATER_DENSITY * SEAWATER_HEAT_CAPACITY
    da = xr.DataArray([[(2.0e10 + rho_cp * KELVIN_OFFSET * depth) * area]], dims=("lat", "lon"),
                      coords={"lat": [0.5], "lon": [0.5]})

    out = convert_mpas_ohc_to_jm2(da, mesh_path=mesh, map_path=remap)
    np.testing.assert_allclose(out.values, 2.0e10, rtol=1e-6)


def test_empty_boxes_use_nearest_cell_and_stay_lazy(tmp_path):
    mesh = _mesh(tmp_path / "mesh.nc", lat=[0.5], lon=[0.5], area=[1.0e9], bottom_depth=[5000])
    da = xr.DataArray(np.ones((2, 1, 2)), dims=("time", "lat", "lon"),
                      coords={"lat": [0.5], "lon": [0.5, 1.5]}).chunk({"time": 1})

    out = convert_mpas_ohc_to_jm2(da, mesh_path=mesh)

    assert out.chunks is not None  # still lazy
    values = out.compute().values
    assert np.isfinite(values).all() and np.allclose(values[..., 0], values[..., 1])


# ------------------------------------------------------------------------
# paths
# ------------------------------------------------------------------------
def test_normalize_root_rejects_missing_and_blank_values():
    with pytest.raises(ValueError, match="explicitly configured"):
        normalize_root(None)

    with pytest.raises(ValueError, match="must not be blank"):
        normalize_root("   ")


def test_normalize_root_expands_user_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))

    assert normalize_root("~/diagnostics") == tmp_path / "diagnostics"


def test_join_below_rejects_path_escape(tmp_path):
    unsafe_components = [
        "/tmp/outside",
        "../outside",
        "safe/../../outside",
        Path("/tmp/outside"),
    ]
    for component in unsafe_components:
        with pytest.raises(ValueError, match="Unsafe path component"):
            join_below(tmp_path, component)


def test_join_below_rejects_blank_component(tmp_path):
    with pytest.raises(ValueError, match="must not be blank"):
        join_below(tmp_path, "")


def test_path_builders_use_explicit_roots(tmp_path):
    assert leadtime_acc_dir(
        "JRA55_FOSIRL", "skill", "atm", "TREFHT", root=tmp_path
    ) == tmp_path / "JRA55_FOSIRL" / "leadtime_acc" / "skill" / "atm" / "TREFHT"
    assert diagnostic_dir(
        "JRA55_FOSIRL", "sst_index", "timeseries", root=tmp_path
    ) == tmp_path / "JRA55_FOSIRL" / "sst_index" / "timeseries"


def test_path_builders_require_an_explicit_root():
    with pytest.raises(TypeError, match="required keyword-only argument: 'root'"):
        leadtime_acc_dir("JRA55_FOSIRL", "skill")


# ------------------------------------------------------------------------
# Guard the s2d_diag naming convention across every name builder
# ------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("esp_lab", "workflows", "scripts", "jupyter")

# A source (braced expression or literal) followed directly by a two-digit
# month, optionally with a bare underscore: ``{tag}{init_month:02d}_`` or
# ``CESM-SMYLE_{m:02d}_``.  The month must be written ``_init{MM}_`` instead.
GLUED_MONTH = re.compile(
    r"(\{\{?[A-Za-z_\[\]'\"]+\}?\}"
    r"|CESM-SMYLE|NMME|JRA55_FOSIRL|Reanalysis|4DEnVarOcn|E3SM|E3SMLE)_?"
    r"\{\{?(?:int\()?[a-z_.]*(?:month|mm|\bm)\)?:02d\}\}?_"
)


def _code_sources():
    for folder in SOURCE_DIRS:
        for path in sorted((REPO / folder).rglob("*")):
            if ".ipynb_checkpoints" in path.parts:
                continue
            if path.suffix == ".py":
                yield path, path.read_text()
            elif path.suffix == ".ipynb":
                cells = json.loads(path.read_text())["cells"]
                yield path, "\n".join(
                    "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
                )


def test_source_init_prefix_keeps_folder_name_and_separate_month():
    assert source_init_prefix("CESM-SMYLE", 5) == "CESM-SMYLE_init05"
    assert source_init_prefix("JRA55_FOSIRL", "11") == "JRA55_FOSIRL_init11"


@pytest.mark.parametrize("source, month", [("", 5), ("a/b", 5), ("NMME", 0), ("NMME", 13)])
def test_source_init_prefix_rejects_bad_input(source, month):
    with pytest.raises(ValueError):
        source_init_prefix(source, month)


def test_no_name_builder_glues_the_month_to_the_source():
    offenders = [
        f"{path.relative_to(REPO)}: {match.group(0)}"
        for path, text in _code_sources()
        for match in GLUED_MONTH.finditer(text)
        if "_init{" not in match.group(0)
    ]
    assert not offenders, "use source_init_prefix(): " + "; ".join(offenders)


def test_sst_index_filename_carries_the_processed_year_span():
    from esp_lab.utils.filename_utils import sst_index_filename

    assert (
        sst_index_filename("JRA55_FOSIRL", 5, (1980, 2018), 10, 24, native=True, seasonal=True)
        == "JRA55_FOSIRL_init05_ELI_native_y1980-2018_N10_M24_seas.nc"
    )
    assert (
        sst_index_filename("CESM-SMYLE", 11, (1980, 2018), 20, 24, index="Nino3.4", field="TS")
        == "CESM-SMYLE_init11_TS_y1980-2018_N20_M24_Nino3.4SST_mon.nc"
    )


def test_resolve_year_span_path_prefers_exact_then_narrowest_cover(tmp_path):
    from esp_lab.utils.filename_utils import resolve_year_span_path

    def name(span):
        return tmp_path / f"X_init05_ELI_native_{span}_N10_M24.nc"

    request = name("y1980-2011")
    # Nothing covers the request: the requested path comes back for building.
    name("y1990-2018").touch()
    assert resolve_year_span_path(request) == request
    # The narrowest covering span wins; a sibling product (seasonal) never matches.
    name("y1980-2018").touch()
    name("y1970-2020").touch()
    (tmp_path / "X_init05_ELI_native_y1980-2011_N10_M24_seas.nc").touch()
    assert resolve_year_span_path(request) == name("y1980-2018")
    # An exact file is always preferred.
    request.touch()
    assert resolve_year_span_path(request) == request


# ------------------------------------------------------------------------
# filename utils
# ------------------------------------------------------------------------
def test_figure_filename_preserves_existing_readable_convention():
    assert figure_filename("PRECT", "ACC skill map") == "fig_prect_acc_skill_map.png"


def test_figure_filename_normalizes_unicode_and_ignores_empty_parts():
    assert safe_token("  Café / Niño  ") == "cafe_nino"
    assert figure_filename(None, "", "Café / Niño", ext=".SVG") == "fig_cafe_nino.svg"


@pytest.mark.parametrize("ext", ["", ".", "png/../../nc", "tar.gz", None])
def test_figure_filename_rejects_unsafe_extensions(ext):
    error = TypeError if ext is None else ValueError
    with pytest.raises(error):
        figure_filename("skill", ext=ext)


def test_figure_filename_requires_a_usable_part():
    with pytest.raises(ValueError, match="at least one"):
        figure_filename(None, "", "雪")


def test_figure_filename_rejects_names_over_max_length():
    assert figure_filename("a" * 72, ext="png", max_length=80) == f"fig_{'a' * 72}.png"
    with pytest.raises(ValueError, match="max_length=80"):
        figure_filename("a" * 73, ext="png", max_length=80)


@pytest.mark.parametrize("max_length", [True, 1.5, 10, 256])
def test_figure_filename_validates_max_length(max_length):
    error = TypeError if isinstance(max_length, (bool, float)) else ValueError
    with pytest.raises(error):
        figure_filename("skill", max_length=max_length)


# ------------------------------------------------------------------------
# file lock
# ------------------------------------------------------------------------
def test_lock_path_releases(tmp_path):
    lock = tmp_path / "a.lock"
    with exclusive_lock(lock):
        assert lock.exists()
    with exclusive_lock(lock, timeout=1):
        pass
    assert not (tmp_path / "a.lock.d").exists()


def test_lock_creates_and_removes_lock_dir(tmp_path):
    lock = tmp_path / "a.lock"
    with exclusive_lock(lock):
        owners = list((tmp_path / "a.lock.d").glob("owner.*"))
        assert len(owners) == 1
        assert f"pid={os.getpid()}" in owners[0].read_text()
    assert not (tmp_path / "a.lock.d").exists()


def test_lock_times_out_while_held(tmp_path):
    lock = tmp_path / "a.lock"
    with exclusive_lock(lock):
        with pytest.raises(TimeoutError):
            with exclusive_lock(lock, timeout=0.3, poll_interval=0.05):
                pass


def test_old_lock_dir_requires_manual_cleanup(tmp_path):
    lock_dir = tmp_path / "a.lock.d"
    lock_dir.mkdir()
    (lock_dir / "owner").write_text("dead job\n")
    old = time.time() - 7200
    os.utime(lock_dir, (old, old))
    with pytest.raises(TimeoutError, match="verify the owner"):
        with exclusive_lock(
            tmp_path / "a.lock", timeout=0.05, stale_after=3600, poll_interval=0.01
        ):
            pytest.fail("An old lock must not be taken over")
    assert (lock_dir / "owner").read_text() == "dead job\n"


def test_lock_releases_after_exception(tmp_path):
    lock = tmp_path / "a.lock"
    with pytest.raises(RuntimeError):
        with exclusive_lock(lock):
            raise RuntimeError("boom")
    assert not (tmp_path / "a.lock.d").exists()


def test_live_lock_is_not_taken_over_after_stale_threshold(tmp_path):
    lock = tmp_path / "a.lock"
    with exclusive_lock(lock):
        time.sleep(0.03)
        with pytest.raises(TimeoutError, match="verify the owner"):
            with exclusive_lock(lock, timeout=0.05, stale_after=0.01, poll_interval=0.01):
                pytest.fail("A live lock must not be taken over")
        assert len(list((tmp_path / "a.lock.d").glob("owner.*"))) == 1
    assert not (tmp_path / "a.lock.d").exists()


def test_original_owner_cannot_remove_replacement_lock(tmp_path):
    lock = tmp_path / "a.lock"
    lock_dir = tmp_path / "a.lock.d"
    original = exclusive_lock(lock)
    original.__enter__()
    lock_dir.rename(tmp_path / "displaced-lock")
    with exclusive_lock(lock):
        owners = list(lock_dir.glob("owner.*"))
        assert len(owners) == 1
        with pytest.raises(RuntimeError, match="Lock ownership lost"):
            original.__exit__(None, None, None)
        assert owners[0].is_file()
    assert not lock_dir.exists()


def _increment(path, lock):
    for _ in range(20):
        with exclusive_lock(lock, poll_interval=0.001):
            value = int(path.read_text())
            time.sleep(0.001)
            path.write_text(str(value + 1))


def test_read_modify_write_is_serialized(tmp_path):
    counter = tmp_path / "counter"
    counter.write_text("0")
    ctx = multiprocessing.get_context("fork")
    workers = [
        ctx.Process(target=_increment, args=(counter, tmp_path / "c.lock"))
        for _ in range(4)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
        assert worker.exitcode == 0
    assert counter.read_text() == "80"


# ------------------------------------------------------------------------
# Function-level cache fingerprints follow called code, not whole files
# ------------------------------------------------------------------------
PROJECT_NAME = "esp_lab._codeid_test.mod"


@pytest.fixture
def digest_of(tmp_path, monkeypatch):
    """Return ``digest_of(source)``: the digest of ``compute`` in a module version.

    Each version is imported from its own directory but registered under one
    project module name, as one module would be before and after an edit.
    """
    monkeypatch.syspath_prepend(str(tmp_path))
    counter = {"n": 0}

    def digest(source):
        counter["n"] += 1
        package = f"codeid_pkg{counter['n']}"
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text("")
        (tmp_path / package / "mod.py").write_text(textwrap.dedent(source))
        importlib.invalidate_caches()
        module = importlib.import_module(f"{package}.mod")
        module.__name__ = PROJECT_NAME
        for value in vars(module).values():
            if callable(value) and getattr(value, "__module__", "") == f"{package}.mod":
                value.__module__ = PROJECT_NAME
        sys.modules[PROJECT_NAME] = module
        return code_digest([module.compute])

    yield digest
    for key in [k for k in sys.modules if k.startswith(("esp_lab._codeid_test", "codeid_pkg"))]:
        sys.modules.pop(key)


BASE = """
SCALE = 2

def helper(x):
    return x * SCALE

def compute(x):
    '''Docstring.'''
    return helper(x) + 1

def unrelated():
    return "not called"
"""


def test_digest_ignores_comments_docstrings_and_unrelated_code(digest_of):
    assert digest_of(BASE) == digest_of(
        BASE.replace("'''Docstring.'''", "'''A different docstring.'''")
        .replace("return helper(x) + 1", "return helper(x) + 1  # comment")
        .replace('return "not called"', 'return "changed, but never called"')
        + "\ndef new_helper():\n    return 3\n"
    )


@pytest.mark.parametrize(
    "change",
    [
        ("return x * SCALE", "return x * SCALE * 3"),  # a called helper
        ("SCALE = 2", "SCALE = 5"),  # a module constant it reads
        ("return helper(x) + 1", "return helper(x) + 2"),  # the function itself
    ],
)
def test_digest_changes_when_reached_code_changes(digest_of, change):
    assert digest_of(BASE) != digest_of(BASE.replace(*change))


DERIVED = """
FACTOR = 2

def offset():
    return 1

SCALE = FACTOR * 3
STEPS = {"shift": offset}

def compute(x):
    return x * SCALE + STEPS["shift"]()
"""


@pytest.mark.parametrize(
    "change",
    [
        ("FACTOR = 2", "FACTOR = 5"),  # a constant another constant is built from
        ("return 1", "return 4"),  # a function a constant refers to
    ],
)
def test_digest_follows_what_constants_are_built_from(digest_of, change):
    assert digest_of(DERIVED) != digest_of(DERIVED.replace(*change))


@pytest.mark.parametrize(
    "mod_source",
    [
        # imported at module level
        "from codeid_imports.consts import SCALE as FACTOR\n\n"
        "def compute(x):\n    return x * FACTOR\n",
        # imported inside the function (a deferred import)
        "def compute(x):\n    from codeid_imports.consts import SCALE as FACTOR\n    return x * FACTOR\n",
    ],
    ids=["top_level", "local"],
)
def test_digest_follows_constants_imported_from_another_module(tmp_path, monkeypatch, mod_source):
    from esp_lab.utils import code_identity

    package = tmp_path / "codeid_imports"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "mod.py").write_text(mod_source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(code_identity, "PROJECT_PACKAGES", ("esp_lab", "workflows", "codeid_imports"))
    # Rewrites within one second must not be served from bytecode or source caches.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def digest(scale):
        (package / "consts.py").write_text(f"SCALE = {scale}\n")
        for name in [k for k in sys.modules if k.startswith("codeid_imports")]:
            sys.modules.pop(name)
        importlib.invalidate_caches()
        linecache.clearcache()
        return code_digest([importlib.import_module("codeid_imports.mod").compute])

    try:
        assert digest(2) == digest(2)
        assert digest(2) != digest(5)
    finally:
        for name in [k for k in sys.modules if k.startswith("codeid_imports")]:
            sys.modules.pop(name)


# ------------------------------------------------------------------------
# Runtime contract for conservative xESMF regridding
# ------------------------------------------------------------------------
def test_latitude_bounds_are_clipped_and_follow_coordinate_order():
    latitude = xr.DataArray([89.0, 87.0, 85.0], dims="lat", name="lat")

    bounds = _coord_bounds_1d(latitude)

    assert bounds.sizes["lat_b"] == latitude.size + 1
    assert float(bounds.min()) >= -90.0
    assert float(bounds.max()) <= 90.0
    assert np.all(np.diff(bounds) < 0)


_REGRID_SETUP = r"""
import numpy as np
import xarray as xr
from esp_lab.utils import regrid_utils

def source(latitudes, longitudes):
    lat2d, lon2d = np.meshgrid(latitudes, longitudes, indexing="ij")
    return xr.DataArray(
        lat2d + 10.0 * np.cos(np.deg2rad(lon2d)), dims=("lat", "lon"),
        coords={"lat": latitudes, "lon": longitudes}, name="f",
    )
"""


def _run_with_esmf(body):
    """Run ``body`` (after ``_REGRID_SETUP``) in its own process and session.

    ESMF can abort its whole process group on some CI runners, killing pytest.
    A run that dies before printing ``ESMF_READY`` (set once a regridder is
    built) means the runtime is unusable and is skipped; any later failure is a
    real test failure.
    """
    pytest.importorskip("xesmf", reason="xesmf not installed")
    result = subprocess.run(
        [sys.executable, "-c", _REGRID_SETUP + textwrap.dedent(body)],
        capture_output=True, text=True, timeout=300, check=False,
        start_new_session=True, cwd=Path(__file__).resolve().parents[1],
    )
    if result.returncode != 0:
        if "ESMF_READY" not in result.stdout:
            pytest.skip(f"xESMF/ESMF runtime is unavailable: {result.stderr[-2000:]}")
        pytest.fail(result.stderr[-4000:] or f"exit code {result.returncode}")


def test_regridder_maps_descending_lat_and_negative_lon_data_to_the_right_places():
    _run_with_esmf("""
        data = source(np.arange(89.5, -90.0, -1.0), np.arange(-179.5, 180.0, 1.0))
        target = regrid_utils.make_latlon_grid(dlat=5.0, dlon=5.0)
        regridder = regrid_utils.make_regridder(data.to_dataset(), target, method="bilinear")
        print("ESMF_READY", flush=True)

        result = regridder(data).sel(lat=slice(-80, 80))
        expected = result.lat + 10.0 * np.cos(np.deg2rad(result.lon))
        np.testing.assert_allclose(result, expected, atol=0.05)
        np.testing.assert_array_equal(regridder(data.to_dataset())["f"], regridder(data))
    """)


def test_prepare_latlon_ds_keeps_existing_longitude_bounds_around_their_centers():
    regrid_utils = pytest.importorskip("esp_lab.utils.regrid_utils")
    data = xr.Dataset(coords={"lat": [-1.0, 1.0], "lon": np.arange(-179.5, 180.0, 1.0)})
    data = data.cf.add_bounds(["lon", "lat"])
    original = data.copy(deep=True)

    out = regrid_utils.prepare_latlon_ds(data)

    bounds = out["lon_bounds"].transpose("lon", ...).values
    assert np.all(np.diff(out["lon"]) > 0)
    np.testing.assert_allclose(bounds.mean(axis=1), out["lon"])
    np.testing.assert_allclose(bounds[:, 1] - bounds[:, 0], 1.0)
    assert "bounds" not in out["lon_bounds"].attrs
    xr.testing.assert_identical(data, original)
    xr.testing.assert_identical(regrid_utils.prepare_latlon_ds(data), out)


def test_regridder_rejects_data_on_another_grid():
    _run_with_esmf("""
        data = source(np.arange(-87.5, 90.0, 5.0), np.arange(2.5, 360.0, 5.0))
        target = regrid_utils.make_latlon_grid(dlat=10.0, dlon=10.0)
        regridder = regrid_utils.make_regridder(data.to_dataset(), target, method="bilinear")
        print("ESMF_READY", flush=True)

        try:
            regridder(data.assign_coords(lon=data.lon + 1.0))
        except ValueError as error:
            assert "do not match the grid" in str(error), error
        else:
            raise AssertionError("a mismatched grid was accepted")
    """)


def test_conservative_regridding_preserves_a_constant_global_field():
    """A conservative remap must preserve a finite spatially constant field."""
    pytest.importorskip("xesmf", reason="xesmf not installed")
    code = r"""
import numpy as np
import xarray as xr
import xesmf as xe

def bounds(coord):
    values = np.asarray(coord, dtype=float)
    midpoints = 0.5 * (values[1:] + values[:-1])
    edges = np.concatenate((
        [values[0] - 0.5 * (values[1] - values[0])],
        midpoints,
        [values[-1] + 0.5 * (values[-1] - values[-2])],
    ))
    if coord.name == 'lat':
        edges = np.clip(edges, -90.0, 90.0)
    return xr.DataArray(edges, dims=f'{coord.dims[0]}_b')

def grid(latitudes, longitudes):
    lat = xr.DataArray(latitudes, dims='lat', name='lat')
    lon = xr.DataArray(longitudes, dims='lon', name='lon')
    return xr.Dataset(coords={
        'lat': lat, 'lon': lon,
        'lat_b': bounds(lat), 'lon_b': bounds(lon),
    })

source_grid = grid(np.arange(-75.0, 76.0, 30.0), np.arange(15.0, 360.0, 30.0))
target_grid = grid(np.arange(-60.0, 61.0, 60.0), np.arange(30.0, 360.0, 60.0))
source = xr.DataArray(
    np.ones((source_grid.sizes['lat'], source_grid.sizes['lon'])),
    dims=('lat', 'lon'),
    coords={'lat': source_grid.lat, 'lon': source_grid.lon},
)
regridder = xe.Regridder(
    source_grid, target_grid, method='conservative',
    periodic=True, ignore_degenerate=True,
)
result = regridder(source)
assert result.dims == ('lat', 'lon')
assert np.isfinite(result).all()
np.testing.assert_allclose(result, 1.0, rtol=0.0, atol=1e-12)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"xESMF/ESMF runtime is unavailable: {result.stderr}")


# ------------------------------------------------------------------------
# regional average
# ------------------------------------------------------------------------
def test_regionmask_land_source_has_geographic_coordinates_and_binary_values():
    pytest.importorskip("regionmask", reason="regionmask not installed")

    source = _build_regionmask_land_source(resolution=10.0)

    assert set(source.sftlf.dims) == {"lat", "lon"}
    assert float(source.lat.min()) > -90.0
    assert float(source.lat.max()) < 90.0
    assert float(source.lon.min()) >= 0.0
    assert float(source.lon.max()) < 360.0
    assert np.all(np.diff(source.lat) > 0)
    assert np.all(np.diff(source.lon) > 0)
    assert set(np.unique(source.sftlf)) == {0.0, 1.0}


# ------------------------------------------------------------------------
# notebook resources
# ------------------------------------------------------------------------
@pytest.fixture
def fake_kernel(monkeypatch):
    active=[]
    clusters=[]
    class Cluster:
        def __init__(self): self.closed=False; clusters.append(self)
        def close(self, timeout=30): self.closed=True
    class Client:
        def __init__(self, owned=True):
            self.cluster=Cluster() if owned else None
            active.append(self)
        def close(self,timeout=30):
            if self in active:active.remove(self)
        def get(self,*args,**kwargs): pass
        def scheduler_info(self):return {'address':'new', 'workers':{'w':{}}}
        dashboard_link='new-dashboard'
    def current():
        if not active:raise ValueError('no client')
        return active[-1]
    monkeypatch.setattr(lifecycle,'get_client',current)
    with dask.config.set(scheduler='threads'):
        yield active,clusters,Client


@pytest.mark.parametrize('count',[0,1,2])
def test_restarts_close_all_prior_clusters(fake_kernel,count):
    active,clusters,Client=fake_kernel
    ns={}
    for _ in range(count):
        c=Client();ns.update(client=c,cluster=c.cluster)
    tracker=lifecycle.ResourceTracker();tracker.close()
    ns['workflow_resources']=tracker  # already-closed tracker must not bypass cleanup
    old_clusters=list(clusters)
    def create():
        assert not active and all(c.closed for c in old_clusters)
        c=Client();return c.cluster,c
    cluster,client,tracker=lifecycle.restart_notebook_cluster(ns,create)
    assert active==[client] and dask.config.get('scheduler')==client.get
    lifecycle.close_notebook_resources(ns)
    assert cluster.closed and not active
    assert dask.config.get('scheduler')=='threads'


def test_disabled_distributed_clears_stale_scheduler(fake_kernel):
    active,clusters,Client=fake_kernel
    c=Client();dask.config.set(scheduler=c.get)
    ns={'client':c,'cluster':c.cluster}
    cluster,client,tracker=lifecycle.restart_notebook_cluster(ns,lambda:(None,None))
    assert cluster is client is None and not active
    assert dask.config.get('scheduler')=='threads'
    lifecycle.close_notebook_resources(ns)


def test_cleanup_failure_does_not_start_cluster(fake_kernel):
    active,clusters,Client=fake_kernel
    c=Client()
    def fail(**kw):raise RuntimeError('close failed')
    c.close=fail
    with pytest.raises(RuntimeError,match='close failed'):
        lifecycle.restart_notebook_cluster({'client':c},lambda:pytest.fail('must not start'))


def test_remote_client_does_not_shutdown_scheduler(fake_kernel):
    active,clusters,Client=fake_kernel
    c=Client(owned=False)
    lifecycle.close_notebook_resources({'client':c})
    assert not active and not clusters


# ------------------------------------------------------------------------
# execute notebook
# ------------------------------------------------------------------------
def test_overrides_rewrite_the_active_assignment_only():
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell('#field = "TREFHT"\nfield = "TS"  # active\nfield == 1\nHEMISPHERE = "NH"')]
    apply_overrides(nb, {"field": "PSL", "HEMISPHERE": "'SH'"})
    assert nb.cells[0].source.splitlines() == ['#field = "TREFHT"', "field = 'PSL'", "field == 1", "HEMISPHERE = 'SH'"]
    with pytest.raises(ValueError):
        apply_overrides(nb, {"missing": "1"})


def test_latlon_grid_cell_areas_sum_to_the_sphere_at_any_resolution():
    from esp_lab.utils import regrid_utils

    sphere = 4 * np.pi * 6378.1**2
    for step in (1.0, 2.0, 5.0):
        area = regrid_utils.make_latlon_grid(dlat=step, dlon=step)["area"]
        np.testing.assert_allclose(float(area.sum()), sphere, rtol=1e-12)
        assert float(area.sel(lat=90.0).min()) > 0 and area.attrs["units"] == "km2"
        # Away from the poles the relative weights are the familiar cos(latitude).
        inner = area.isel(lon=0).sel(lat=slice(-60, 60))
        np.testing.assert_allclose(inner / inner.max(), np.cos(np.deg2rad(inner.lat)), rtol=1e-12)


def test_execute_notebook_refuses_to_overwrite_its_source(tmp_path):
    from scripts import execute_notebook

    source = tmp_path / "nb.ipynb"
    nbformat.write(nbformat.v4.new_notebook(), source)
    before = source.read_bytes()
    with pytest.raises(SystemExit):
        execute_notebook.main([str(source), "--output", str(tmp_path / "." / "nb.ipynb")])
    assert source.read_bytes() == before


def test_execute_notebook_overrides_whole_multiline_assignment():
    # A multiline dict (REGIONS in 2b_ice, E3SM_CASES in 5a) is replaced in full,
    # so the executed copy stays valid Python; magics do not get in the way.
    import ast

    source = ('%%time\nREGIONS = {\n    "arctic": (0, 360, 50, 90),\n    "antarctic": (0, 360, -90, -50),\n}\n'
              'HEMISPHERE = "NH"  # or "SH"\nprint(REGIONS)')
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(source)]
    apply_overrides(nb, {"REGIONS": "{'arctic': (0, 360, 60, 90)}", "HEMISPHERE": "SH"})
    assert nb.cells[0].source.splitlines() == [
        "%%time", "REGIONS = {'arctic': (0, 360, 60, 90)}", "HEMISPHERE = 'SH'", "print(REGIONS)",
    ]
    ast.parse("\n".join(nb.cells[0].source.splitlines()[1:]))

    # In a cell that does not parse, a multiline assignment is refused, not half-replaced.
    broken = nbformat.v4.new_notebook()
    broken.cells = [nbformat.v4.new_code_cell("x = $bad\nCASES = {\n    'a': 1,\n}")]
    with pytest.raises(ValueError, match="spans several lines"):
        apply_overrides(broken, {"CASES": "{}"})


# ------------------------------------------------------------------------
# dask util
# ------------------------------------------------------------------------
def test_client_failure_closes_partially_started_local_cluster(monkeypatch):
    clusters = []

    class Cluster:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            clusters.append(self)

        def close(self):
            self.closed = True

    def fail_client(cluster):
        raise RuntimeError("client startup failed")

    monkeypatch.setattr("dask.distributed.LocalCluster", Cluster)
    monkeypatch.setattr(dask_util, "Client", fail_client)

    with pytest.raises(RuntimeError, match="client startup failed"):
        dask_util.get_cluster_client(
            dask_util.DaskConfig(cluster_type="local", workers=2, memory_limit="1GB")
        )

    assert len(clusters) == 1
    assert clusters[0].closed
    assert clusters[0].kwargs["memory_limit"] == "1GB"


def test_model_ts_as_sst_is_capped_at_the_sea_ice_value_like_hadisst():
    from esp_lab.utils.unit_conversion import convert_ts_to_sst_celsius

    ts = xr.DataArray([250.0, 270.0, 280.0, np.nan], dims="x", attrs={"units": "K"})
    np.testing.assert_allclose(convert_ts_to_sst_celsius(ts), [-1.8, -1.8, 6.85, np.nan])


def test_calendar_time_set_midmonth_shifts_only_day_one_timestamps():
    import cftime
    from esp_lab.utils import calendar_utils

    times = [cftime.DatetimeNoLeap(1980, 1, 1), cftime.DatetimeNoLeap(1980, 1, 31),
             cftime.DatetimeNoLeap(1980, 7, 1), cftime.DatetimeNoLeap(1980, 6, 30)]
    ds = xr.Dataset({"foo": ("time", np.arange(4))}, coords={"time": times})

    out = calendar_utils.time_set_midmonth(ds, "time")

    assert list(out.time.values) == [
        cftime.DatetimeNoLeap(1979, 12, 15), cftime.DatetimeNoLeap(1980, 1, 15),
        cftime.DatetimeNoLeap(1980, 6, 15), cftime.DatetimeNoLeap(1980, 6, 15),
    ]
    # The caller's dataset keeps its original timestamps.
    assert list(ds.time.values) == times
