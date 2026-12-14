"""Tests for the shared saved-result rules in esp_lab.cache."""

import numpy as np
import pytest
import xarray as xr

from esp_lab import cache


def _write(path, **attrs):
    xr.Dataset({"value": ("x", np.arange(3.0))}, attrs=attrs).to_netcdf(path)


def test_open_if_current_requires_schema_and_fingerprint(tmp_path):
    path = tmp_path / "result.nc"
    _write(path, schema="demo_v1", fingerprint="abc")

    loaded = cache.open_if_current(path, schema="demo_v1", fingerprint="abc")
    assert loaded is not None
    loaded.close()
    assert cache.open_if_current(path, schema="demo_v1", fingerprint="other") is None
    assert cache.open_if_current(path, schema="demo_v2", fingerprint="abc") is None
    assert cache.open_if_current(tmp_path / "absent.nc", schema="demo_v1", fingerprint="abc") is None


@pytest.mark.parametrize("attrs", [{}, {"schema": "demo_v1"}, {"fingerprint": "abc"}])
def test_missing_identity_is_a_mismatch(tmp_path, attrs):
    path = tmp_path / "result.nc"
    _write(path, **attrs)
    assert not cache.is_current(path, schema="demo_v1", fingerprint="abc")


def test_unreadable_file_is_not_reused(tmp_path):
    path = tmp_path / "result.nc"
    path.write_text("not netcdf")
    assert cache.open_if_current(path, schema="demo_v1", fingerprint="abc") is None


def test_write_result_stamps_identity_without_touching_input(tmp_path):
    dataset = xr.Dataset({"value": ("x", [1.0])}, attrs={"note": "kept"})
    path = cache.write_result(
        dataset, tmp_path / "sub" / "result.nc", schema="demo_v1", fingerprint="abc"
    )
    assert "schema" not in dataset.attrs
    with xr.open_dataset(path) as saved:
        assert saved.attrs["note"] == "kept"
    assert cache.is_current(path, schema="demo_v1", fingerprint="abc")
    assert not list(path.parent.glob(".*tmp*"))


def test_file_signature_records_missing_inputs(tmp_path):
    present = tmp_path / "a.nc"
    present.write_text("x")
    records = cache.file_signature([present, tmp_path / "gone.nc", None, ""])
    assert [r["path"] for r in records] == [str(present), str(tmp_path / "gone.nc")]
    assert records[1] == {"path": str(tmp_path / "gone.nc"), "missing": True}
    before = cache.fingerprint({"sources": records})
    present.write_text("changed")
    assert cache.fingerprint({"sources": cache.file_signature([present])}) != before


def test_attrs_match_treats_missing_as_mismatch():
    assert cache.attrs_match({"a": 1, "b": "x"}, {"a": "1"})
    assert not cache.attrs_match({"a": 1}, {"a": 1, "b": "x"})
    assert not cache.attrs_match({"a": None}, {"a": "None"})
    assert not cache.attrs_match({"a": 2}, {"a": 1})


def test_fingerprint_is_order_independent_and_short():
    assert cache.fingerprint({"a": 1, "b": [1, 2]}) == cache.fingerprint({"b": [1, 2], "a": 1})
    assert len(cache.fingerprint({})) == cache.FINGERPRINT_LENGTH


def test_cache_mode_validation():
    assert cache.cache_mode(None) == "auto"
    assert cache.cache_mode("require") == "require"
    with pytest.raises(ValueError):
        cache.cache_mode("sometimes")
