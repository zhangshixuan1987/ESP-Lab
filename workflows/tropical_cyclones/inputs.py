"""Ensure TempestExtremes inputs without executing the tracking runner notebook."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from esp_lab.utils.file_lock import exclusive_lock


# Tracking a case can take hours; wait for another build of it to finish.
LOCK_TIMEOUT_SECONDS = 24 * 3600.0

def track_paths(root, case, member, parset):
    base = Path(root) / case / member / "post" / "atm" / "tc-analysis"
    stem = f"{case}_{member}_{parset}_TCS"
    return base / f"{stem}_track.txt", base / f"{stem}_hist.nc"


PATH_OPTIONS = frozenset({"sim_dir", "te_bin", "connect_file", "nco_bin"})


def ensure_tracks(*, repo_root, track_root, cases, members, parsets, settings,
                  mode="auto", runner=None):
    """Reuse complete legacy pairs, or build missing/stale pairs with the CLI.

    ``settings`` holds the notebook's tracking options, including
    ``"warm_core"``: the warm-core fields and threshold of every tracking
    method (``{"set3": {"wc1": "Z300", "wc2": "Z500", "wc_mag": -6.0}, ...}``).
    Newly built pairs get a settings receipt. Legacy runner products have no
    receipt and are reported separately: their thresholds cannot be verified.
    Raw simulation files and executables are needed only for processing.
    """
    if mode not in {"auto", "require", "rebuild"}:
        raise ValueError("TC input mode must be auto, require, or rebuild")
    cases, members, parsets = list(cases), list(members), list(parsets)
    if not cases or not members or not parsets:
        raise ValueError("TC cases, members, and parsets must be nonempty")
    warm_core = settings.get("warm_core")
    if not isinstance(warm_core, dict):
        raise ValueError('TC settings must include "warm_core": {method: warm-core settings}')
    if set(parsets) - warm_core.keys():
        raise ValueError(f"Unknown tracking methods: {set(parsets) - warm_core.keys()}")
    runner = runner or subprocess.run
    # The CLI runs in repo_root, so relative paths must not depend on the caller's cwd.
    absolute = lambda path: Path(os.path.abspath(path))  # noqa: E731
    repo_root, track_root = absolute(repo_root), absolute(track_root)
    # Strings name paths too; an empty string keeps its meaning (structured
    # tracking for connect_file, executables on PATH for te_bin/nco_bin).
    settings = {
        key: absolute(value) if isinstance(value, Path) or (
            key in PATH_OPTIONS and isinstance(value, str) and value
        ) else value
        for key, value in settings.items()
    }
    report = {"reused": 0, "legacy_reused": 0, "built": 0}
    script = Path(repo_root) / "scripts" / "run_process_tc_track_e3sm.py"
    stale = []
    for parset in parsets:
        options = dict(settings)
        options.pop("warm_core")
        options.update(warm_core[parset])
        identity = json.loads(json.dumps(options, default=str))
        for case in cases:
            # One lock per CLI group, held from the reuse check through receipt
            # publication, so concurrent builds cannot pair one run's receipt
            # with another run's outputs.
            lock = track_root / case / f".{parset}_tc_inputs.lock"
            with exclusive_lock(lock, timeout=LOCK_TIMEOUT_SECONDS):
                pending = []
                for member in members:
                    track, hist = track_paths(track_root, case, member, parset)
                    receipt = track.with_suffix(".inputs.json")
                    complete = track.is_file() and hist.is_file() and hist.stat().st_size > 0
                    # An empty track can be a valid zero-storm result.
                    compatible = True
                    if receipt.exists():
                        try:
                            compatible = json.loads(receipt.read_text()) == identity
                        except (ValueError, OSError):
                            compatible = False
                    if mode != "rebuild" and complete and compatible:
                        report["reused" if receipt.exists() else "legacy_reused"] += 1
                    else:
                        pending.append((member, receipt))
                if mode == "require":
                    stale.extend(f"{case}/{member}/{parset}" for member, _ in pending)
                elif pending:
                    _build(runner, script, repo_root, track_root, case, parset,
                           options, identity, pending)
                    report["built"] += len(pending)
    if stale:
        preview = ", ".join(stale[:5])
        raise FileNotFoundError(f"{len(stale)} missing or stale TC input pairs: {preview}")
    if report["legacy_reused"]:
        print(f"[TC inputs] Reused {report['legacy_reused']} legacy pairs without settings receipts; "
              "use rebuild to enforce the configured tracking thresholds.")
    return report


def _build(runner, script, repo_root, track_root, case, parset, options, identity, pending):
    """Run the tracking CLI for one case/method and publish verified receipts."""
    if not script.is_file():
        raise FileNotFoundError(script)
    members = [member for member, _ in pending]
    cmd = [sys.executable, str(script), "--outdir", str(track_root),
           "--cases", case, "--members", *members, "--parset", parset, "--force"]
    for key, value in options.items():
        cmd.extend(["--" + key.replace("_", "-"), str(value)])
    print(f"[TC inputs] Processing {case}/{parset}: {len(members)} members", flush=True)
    before = {}
    for member in members:
        for path in track_paths(track_root, case, member, parset):
            before[path] = (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None
    # Prevent reuse of a partial pair if processing fails or is interrupted.
    for _, receipt in pending:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text("null\n")
    runner(cmd, check=True, cwd=str(repo_root))
    for member, receipt in pending:
        track, hist = track_paths(track_root, case, member, parset)
        if not track.is_file() or not hist.is_file() or hist.stat().st_size == 0:
            raise RuntimeError(f"Tracking did not produce a complete output pair: {track}")
        if any(before[path] == (path.stat().st_mtime_ns, path.stat().st_size)
               for path in (track, hist)):
            raise RuntimeError(f"Tracking left a stale output unchanged: {track}")
        temporary = receipt.with_name(f".{receipt.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n")
            temporary.replace(receipt)
        finally:
            temporary.unlink(missing_ok=True)
