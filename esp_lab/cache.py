"""Shared rules for reusing saved diagnostic results.

A saved result is reused only when the file records the same ``schema`` and
``fingerprint`` as the current request. The fingerprint is a hash of the
settings that shape the result and of the size and modification time of every
input file. Missing information never counts as a match: a file without a
schema or fingerprint, or an input file that is gone, gives a mismatch, so the
result is rebuilt instead of reused.

File names stay fixed and readable; the fingerprint lives in the file's
attributes only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import xarray as xr

from esp_lab.utils.netcdf_utils import atomic_to_netcdf

SCHEMA_ATTR = "schema"
FINGERPRINT_ATTR = "fingerprint"
CACHE_MODES = ("auto", "rebuild", "require")
FINGERPRINT_LENGTH = 16


def cache_mode(value: Any) -> str:
    """Validate a cache mode: ``auto`` (reuse when current), ``rebuild`` or ``require``."""
    mode = str(value if value is not None else "auto")
    if mode not in CACHE_MODES:
        raise ValueError(f"cache mode must be one of {CACHE_MODES}, got {value!r}")
    return mode


def file_signature(paths: Iterable[Path | str]) -> list[dict[str, Any]]:
    """Size and modification time of each input file, sorted by path.

    A path that is not a file is recorded as missing rather than left out, so
    a vanished input changes the fingerprint.
    """
    records: list[dict[str, Any]] = []
    for path in sorted({Path(p) for p in paths if p is not None and str(p) != ""}):
        if path.is_file():
            stat = path.stat()
            records.append({
                "path": str(path),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            })
        else:
            records.append({"path": str(path), "missing": True})
    return records


def fingerprint(payload: Mapping[str, Any]) -> str:
    """Stable short SHA-256 of a JSON-serialisable settings mapping."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:FINGERPRINT_LENGTH]


def attrs_match(attrs: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """True only when every expected attribute is present and equal (as text)."""
    for key, value in expected.items():
        if key not in attrs or attrs[key] is None:
            return False
        if str(attrs[key]) != str(value):
            return False
    return True


def identity_mismatch(
    attrs: Mapping[str, Any], *, schema: str, fingerprint: str
) -> str | None:
    """Why a file's stored identity does not match, or None when it does."""
    stored_schema = attrs.get(SCHEMA_ATTR)
    if stored_schema is None:
        return "no schema recorded"
    if str(stored_schema) != schema:
        return f"schema {stored_schema!r}, expected {schema!r}"
    stored = attrs.get(FINGERPRINT_ATTR)
    if stored is None:
        return "no fingerprint recorded"
    if str(stored) != fingerprint:
        return "built with different settings or inputs"
    return None


def open_if_current(
    path: Path | str,
    *,
    schema: str,
    fingerprint: str,
    chunks: Mapping[str, int] | str | None = None,
    opener: Callable[..., xr.Dataset] | None = None,
    quiet: bool = False,
) -> xr.Dataset | None:
    """Open ``path`` when its stored schema and fingerprint match, else None.

    A missing, unreadable or mismatching file returns None (and is reported
    unless ``quiet``); a mismatching file is closed before returning.
    """
    path = Path(path)
    if not path.is_file():
        return None
    open_kwargs = {} if chunks is None else {"chunks": chunks}
    try:
        dataset = (opener or xr.open_dataset)(path, **open_kwargs)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is rebuilt
        if not quiet:
            print(f"Ignoring unreadable saved result {path}: {exc}")
        return None
    reason = identity_mismatch(dataset.attrs, schema=schema, fingerprint=fingerprint)
    if reason is None:
        return dataset
    dataset.close()
    if not quiet:
        print(f"Ignoring saved result {path}: {reason}")
    return None


def is_current(path: Path | str, *, schema: str, fingerprint: str) -> bool:
    """True when ``path`` exists and records this schema and fingerprint."""
    dataset = open_if_current(path, schema=schema, fingerprint=fingerprint, quiet=True)
    if dataset is None:
        return False
    dataset.close()
    return True


def write_result(
    dataset: xr.Dataset,
    path: Path | str,
    *,
    schema: str,
    fingerprint: str,
    attrs: Mapping[str, Any] | None = None,
    **write_options: Any,
) -> Path:
    """Stamp ``dataset`` with its identity and write it atomically to ``path``."""
    stamped = dataset.copy(deep=False)
    stamped.attrs = {
        **dataset.attrs,
        **dict(attrs or {}),
        SCHEMA_ATTR: schema,
        FINGERPRINT_ATTR: fingerprint,
    }
    return atomic_to_netcdf(stamped, path, **write_options)


__all__ = [
    "CACHE_MODES",
    "FINGERPRINT_ATTR",
    "SCHEMA_ATTR",
    "attrs_match",
    "cache_mode",
    "file_signature",
    "fingerprint",
    "identity_mismatch",
    "is_current",
    "open_if_current",
    "write_result",
]
