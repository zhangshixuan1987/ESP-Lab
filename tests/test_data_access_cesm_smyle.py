import json
from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr
from IPython.core.interactiveshell import InteractiveShell

from esp_lab import (
    data_access_cesm_smyle,
    data_access_cesm_smyle as smyle,
    data_access_e3sm,
    data_access_e3sm as e3sm,
)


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
