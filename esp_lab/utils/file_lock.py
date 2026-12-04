"""Exclusive directory locks that work on Perlmutter CFS nodes.

All callers use the same atomic ``mkdir`` protocol. Lock directories are
never removed based on age alone: after a crash, verify the host and PID in
the ``owner.<token>`` file are no longer running before manually removing
its lock directory. Never remove a lock while its owner is active.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def exclusive_lock(
    lock_path: str | Path,
    *,
    timeout: float = 1800.0,
    stale_after: float = 3600.0,
    poll_interval: float = 0.5,
) -> Iterator[None]:
    """Hold a lock; ``stale_after`` controls the timeout's cleanup advice."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # All node types must contend for the same directory lock.
    lock_path.touch(exist_ok=True)

    lock_dir = lock_path.with_name(lock_path.name + ".d")
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            try:
                age = time.time() - lock_dir.stat().st_mtime
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                advice = (
                    "; verify the owner is no longer running before manually "
                    "removing the lock directory"
                    if age > stale_after else ""
                )
                raise TimeoutError(
                    f"Timed out after {timeout:.0f}s waiting for lock {lock_dir}{advice}"
                ) from None
            time.sleep(poll_interval)
    owner = lock_dir / f"owner.{uuid.uuid4().hex}"
    try:
        owner.write_text(f"{os.uname().nodename} pid={os.getpid()}\n")
    except OSError:
        owner.unlink(missing_ok=True)
        lock_dir.rmdir()
        raise
    try:
        yield
    finally:
        try:
            owner.unlink()
        except FileNotFoundError as exc:
            raise RuntimeError(f"Lock ownership lost for {lock_dir}") from exc
        lock_dir.rmdir()
