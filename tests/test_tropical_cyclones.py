import json
import subprocess
from pathlib import Path

import pytest

from workflows.tropical_cyclones.inputs import WARM_CORE, ensure_tracks, track_paths


@pytest.fixture
def tracking_pair(tmp_path):
    track, hist = track_paths(tmp_path, "case", "member", "set1")
    track.parent.mkdir(parents=True)
    track.write_text("old track")
    hist.write_text("old histogram")
    receipt = track.with_suffix(".inputs.json")
    receipt.write_text(json.dumps(WARM_CORE["set1"]))
    args = {
        "repo_root": Path(__file__).resolve().parents[1],
        "track_root": tmp_path,
        "cases": ["case"],
        "members": ["member"],
        "parsets": ["set1"],
        "settings": {},
    }
    return args, track, hist, receipt


def test_failed_rebuild_invalidates_receipt_until_both_outputs_are_refreshed(tracking_pair):
    args, track, hist, receipt = tracking_pair

    def fail_after_track(*_args, **_kwargs):
        track.write_text("new track from interrupted rebuild")
        raise subprocess.CalledProcessError(1, "tracking")

    with pytest.raises(subprocess.CalledProcessError):
        ensure_tracks(**args, mode="rebuild", runner=fail_after_track)
    assert json.loads(receipt.read_text()) is None
    with pytest.raises(FileNotFoundError, match="missing or stale"):
        ensure_tracks(**args, mode="require")

    def rebuild(*_args, **_kwargs):
        track.write_text("fully rebuilt track")
        hist.write_text("fully rebuilt histogram")

    assert ensure_tracks(**args, runner=rebuild)["built"] == 1
    assert ensure_tracks(**args, mode="require")["reused"] == 1


def test_rebuild_rejects_pair_with_one_unchanged_output(tracking_pair):
    args, track, _, receipt = tracking_pair

    def update_track_only(*_args, **_kwargs):
        track.write_text("new track without a new histogram")

    with pytest.raises(RuntimeError, match="stale output unchanged"):
        ensure_tracks(**args, mode="rebuild", runner=update_track_only)
    assert json.loads(receipt.read_text()) is None
    with pytest.raises(FileNotFoundError, match="missing or stale"):
        ensure_tracks(**args, mode="require")
