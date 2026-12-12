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


def test_relative_roots_resolve_against_the_callers_directory(tmp_path, monkeypatch):
    caller_dir, repo = tmp_path / "caller", tmp_path / "repo"
    caller_dir.mkdir()
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "run_process_tc_track_e3sm.py").write_text("")
    monkeypatch.chdir(caller_dir)
    calls = []

    def fake_cli(cmd, *, cwd, **_kwargs):
        calls.append((cmd, cwd))
        out = Path(cmd[cmd.index("--outdir") + 1])
        if not out.is_absolute():  # how the real CLI would see it, from cwd
            out = Path(cwd) / out
        for path in track_paths(out, "case", "member", "set1"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("tracked")

    report = ensure_tracks(
        repo_root="../repo", track_root="outputs", cases=["case"], members=["member"],
        parsets=["set1"], settings={"sim_dir": Path("sims")}, runner=fake_cli,
    )
    assert report["built"] == 1
    cmd, cwd = calls[0]
    assert Path(cwd) == repo
    assert cmd[cmd.index("--outdir") + 1] == str(caller_dir / "outputs")
    assert cmd[cmd.index("--sim-dir") + 1] == str(caller_dir / "sims")
    assert all(path.is_file() for path in track_paths(caller_dir / "outputs", "case", "member", "set1"))


def test_build_holds_the_case_lock_until_the_receipt_is_published(tracking_pair):
    args, track, hist, receipt = tracking_pair
    lock_dir = args["track_root"] / "case" / ".set1_tc_inputs.lock.d"

    def rebuild(*_args, **_kwargs):
        assert lock_dir.is_dir()
        track.write_text("rebuilt track")
        hist.write_text("rebuilt histogram")

    assert ensure_tracks(**args, mode="rebuild", runner=rebuild)["built"] == 1
    assert json.loads(receipt.read_text()) == WARM_CORE["set1"]
    assert not lock_dir.exists()


def test_diagnostic_cache_is_rebuilt_when_an_output_setting_changes(tmp_path, monkeypatch):
    from workflows.tropical_cyclones import leadtime_diagnostics as diagnostics
    from workflows.tropical_cyclones.track_density import TrackDensityConfig

    monkeypatch.setattr(diagnostics, "ensure_tracks", lambda **_kwargs: None)
    args = dict(
        case_key="E3SM", spec={"case_prefix": "p", "sim_dir": "s", "stream_tag": "h"},
        repo_root=tmp_path, track_root=tmp_path, diag_root=tmp_path,
        year_start=2000, year_end=2000, init_months=[5], members=["EN00"], parset="set1",
        leads=[1], seasons=["NH_JJASON"], basin_defs={},
        track_config=TrackDensityConfig(box_grid_size=30.0), track_settings={},
        ibtracs_file=None,
    )

    assert diagnostics.ensure_experiment_diagnostic(**args)[1] == "built"
    assert diagnostics.ensure_experiment_diagnostic(**args, cache_mode="require")[1] == "reused"
    with pytest.raises(FileNotFoundError, match="stale"):
        diagnostics.ensure_experiment_diagnostic(**args, point_wind_min=20.0, cache_mode="require")
    assert diagnostics.ensure_experiment_diagnostic(**args, point_wind_min=20.0)[1] == "built"
    assert diagnostics.ensure_experiment_diagnostic(**args, input_mode="rebuild")[1] == "built"


def test_diagnostic_cache_follows_the_track_inputs(tmp_path, monkeypatch):
    from workflows.tropical_cyclones import leadtime_diagnostics as diagnostics
    from workflows.tropical_cyclones.track_density import TrackDensityConfig

    monkeypatch.setattr(diagnostics, "ensure_tracks", lambda **_kwargs: None)
    monkeypatch.setattr(diagnostics, "_read_track_frames", lambda *a, **k: [])
    tracks_a = tmp_path / "tracks_a"
    args = dict(
        case_key="E3SM", spec={"case_prefix": "p", "sim_dir": "s", "stream_tag": "h"},
        repo_root=tmp_path, track_root=tracks_a, diag_root=tmp_path / "diag",
        year_start=2000, year_end=2000, init_months=[5], members=["EN00"], parset="set1",
        leads=[1], seasons=["NH_JJASON"], basin_defs={},
        track_config=TrackDensityConfig(box_grid_size=30.0), track_settings={},
        ibtracs_file=None,
    )
    track = diagnostics._track_path(tracks_a, "p_2000050100", "EN00", "set1")
    track.parent.mkdir(parents=True)
    track.write_text("first tracks")

    assert diagnostics.ensure_experiment_diagnostic(**args)[1] == "built"
    assert diagnostics.ensure_experiment_diagnostic(**args, cache_mode="require")[1] == "reused"

    # Tracks rebuilt elsewhere (e.g. by 7a): new receipt and new track contents.
    track.with_suffix(".inputs.json").write_text("{}")
    track.write_text("rebuilt tracks, longer")
    with pytest.raises(FileNotFoundError, match="stale"):
        diagnostics.ensure_experiment_diagnostic(**args, cache_mode="require")
    assert diagnostics.ensure_experiment_diagnostic(**args)[1] == "built"
    assert diagnostics.ensure_experiment_diagnostic(**args, cache_mode="require")[1] == "reused"

    # A different track archive is a different input.
    with pytest.raises(FileNotFoundError, match="stale"):
        diagnostics.ensure_experiment_diagnostic(
            **{**args, "track_root": tmp_path / "tracks_b"}, cache_mode="require"
        )
