import json
import subprocess
from pathlib import Path

import pytest

from workflows.tropical_cyclones.inputs import ensure_tracks, track_paths

# The warm-core table the 7a/7b notebooks pass in their tracking settings.
WARM_CORE = {
    "set1": {"wc1": "Z200", "wc2": "Z500", "wc_mag": -16.0},
    "set2": {"wc1": "T200", "wc2": "T500", "wc_mag": -1.0},
    "set3": {"wc1": "Z300", "wc2": "Z500", "wc_mag": -6.0},
    "set4": {"wc1": "T300", "wc2": "T500", "wc_mag": -0.6},
    "set5": {"wc1": "T400", "wc2": "", "wc_mag": -0.4},
}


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
        "settings": {"warm_core": WARM_CORE},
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
        parsets=["set1"], settings={"sim_dir": Path("sims"), "warm_core": WARM_CORE}, runner=fake_cli,
    )
    assert report["built"] == 1
    cmd, cwd = calls[0]
    assert Path(cwd) == repo
    assert cmd[cmd.index("--outdir") + 1] == str(caller_dir / "outputs")
    assert cmd[cmd.index("--sim-dir") + 1] == str(caller_dir / "sims")
    assert all(path.is_file() for path in track_paths(caller_dir / "outputs", "case", "member", "set1"))


def test_string_path_options_resolve_against_the_callers_directory(tmp_path, monkeypatch):
    caller_dir, repo = tmp_path / "caller", tmp_path / "repo"
    caller_dir.mkdir()
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "run_process_tc_track_e3sm.py").write_text("")
    monkeypatch.chdir(caller_dir)
    calls = []

    def fake_cli(cmd, *, cwd, **_kwargs):
        calls.append(cmd)
        for path in track_paths(caller_dir / "outputs", "case", "member", "set1"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("tracked")

    ensure_tracks(
        repo_root=repo, track_root="outputs", cases=["case"], members=["member"],
        parsets=["set1"], runner=fake_cli,
        settings={"sim_dir": "sims", "te_bin": "", "connect_file": "", "stream_tag": "h2",
                  "warm_core": WARM_CORE},
    )
    cmd = calls[0]
    receipt = track_paths(caller_dir / "outputs", "case", "member", "set1")[0].with_suffix(".inputs.json")
    assert cmd[cmd.index("--sim-dir") + 1] == str(caller_dir / "sims")
    assert json.loads(receipt.read_text())["sim_dir"] == str(caller_dir / "sims")
    # Empty strings keep selecting structured tracking and PATH executables.
    assert cmd[cmd.index("--te-bin") + 1] == ""
    assert cmd[cmd.index("--connect-file") + 1] == ""
    assert cmd[cmd.index("--stream-tag") + 1] == "h2"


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
        track_config=TrackDensityConfig(box_grid_size=30.0), track_settings={"warm_core": WARM_CORE},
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
        track_config=TrackDensityConfig(box_grid_size=30.0), track_settings={"warm_core": WARM_CORE},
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


def test_diagnostic_with_only_one_requested_season_ignores_the_other(tmp_path, monkeypatch):
    import pandas as pd
    import xarray as xr
    from workflows.tropical_cyclones import leadtime_diagnostics as diagnostics
    from workflows.tropical_cyclones.track_density import TrackDensityConfig

    init = pd.Timestamp(2000, 5, 1)
    frame = pd.DataFrame({
        "case": "p_2000050100", "member": "EN00", "storm_id": [0, 0, 1, 1],
        "lon": [140.0, 141.0, 160.0, 161.0], "lat": [15.0, 16.0, -15.0, -16.0],
        "wind": 40.0, "init_time": init,
        "time": [pd.Timestamp(2000, 8, 1), pd.Timestamp(2000, 8, 2),
                 pd.Timestamp(2000, 12, 1), pd.Timestamp(2000, 12, 2)],
    })
    monkeypatch.setattr(diagnostics, "ensure_tracks", lambda **_kwargs: None)
    monkeypatch.setattr(diagnostics, "_read_track_frames", lambda *a, **k: [frame])
    track = diagnostics._track_path(tmp_path, "p_2000050100", "EN00", "set1")
    track.parent.mkdir(parents=True)
    track.write_text("tracks")
    basins = {
        "WNP": {"lon": (100.0, 180.0), "lat": (0.0, 40.0), "season": "NH_JJASON"},
        "SP": {"lon": (150.0, 240.0), "lat": (-40.0, 0.0), "season": "SH_DJFMAM"},
    }

    path, status = diagnostics.ensure_experiment_diagnostic(
        case_key="E3SM", spec={"case_prefix": "p", "sim_dir": "s", "stream_tag": "h"},
        repo_root=tmp_path, track_root=tmp_path, diag_root=tmp_path / "diag",
        year_start=2000, year_end=2000, init_months=[5], members=["EN00"], parset="set1",
        leads=[1, 7], seasons=["NH_JJASON"], basin_defs=basins,
        track_config=TrackDensityConfig(box_grid_size=30.0), track_settings={"warm_core": WARM_CORE},
        ibtracs_file=None,
    )

    assert status == "built"
    with xr.open_dataset(path) as result:
        assert list(result.season.values) == ["NH_JJASON"]
        assert float(result.tc_storm_count.sel(season="NH_JJASON", lead=1, year=2000)) == 1.0
        assert int(result.sample_count.sel(season="NH_JJASON", lead=1, year=2000)) == 1
        assert int(result.basin_mask.sel(basin="SP").sum()) == 0


def test_box_density_wraps_only_a_full_circle_grid():
    from workflows.tropical_cyclones.track_density import compute_track_density_box

    # Regional 100-180E grid: a point at 300E is outside, not counted at 120E.
    regional = compute_track_density_box(
        lat=[10.0, 10.0], lon=[120.0, 300.0], grid_size=20.0,
        lat_min=0.0, lat_max=20.0, lon_min=110.0, lon_max=180.0,
    )
    assert float(regional.sum()) == 1.0
    assert float(regional.sel(lat=0.0, lon=110.0, method="nearest").sum()) == 0.0

    # Global grid: a point just below 360E still lands in the first box.
    full = compute_track_density_box(lat=[0.0], lon=[358.0], grid_size=30.0, lat_min=0.0, lat_max=0.0)
    assert float(full.sel(lon=0.0, lat=0.0)) == 1.0


def test_box_density_counts_points_on_a_negative_longitude_grid():
    from workflows.tropical_cyclones.track_density import compute_track_density_box

    # Grid -80..0: a point at -60 (300E once normalised) is inside; 100E is not.
    density = compute_track_density_box(
        lat=[10.0, 10.0], lon=[-60.0, 100.0], grid_size=20.0,
        lat_min=0.0, lat_max=20.0, lon_min=-80.0, lon_max=0.0,
    )
    assert float(density.sum()) == 1.0
    assert float(density.sel(lat=10.0, lon=-60.0, method="nearest")) == 1.0


NATIVE_TRACK = (
    "start\t2\t2000\t8\t1\t0\n"
    "\t18731\t301.5\t15.0\t9.9e+04\t2.0e+01\t1.0e+01\t2000\t8\t1\t0\n"
    "\t18729\t302.0\t15.5\t9.8e+04\t2.5e+01\t1.0e+01\t2000\t8\t1\t6\n"
)
# Same storm as StitchNodes writes it on a structured lat/lon grid (i j indices).
STRUCTURED_TRACK = (
    "start\t2\t2000\t8\t1\t0\n"
    "\t10\t20\t301.5\t15.0\t9.9e+04\t2.0e+01\t1.0e+01\t2000\t8\t1\t0\n"
    "\t11\t20\t302.0\t15.5\t9.8e+04\t2.5e+01\t1.0e+01\t2000\t8\t1\t6\n"
)


@pytest.mark.parametrize("text", [NATIVE_TRACK, STRUCTURED_TRACK], ids=["native", "structured"])
def test_both_track_readers_parse_native_and_structured_layouts(tmp_path, text):
    import pandas as pd
    from workflows.tropical_cyclones import leadtime_diagnostics as diagnostics
    from workflows.tropical_cyclones.track_density import read_stitch_nodes_tracks

    path = tmp_path / "case_2000050100" / "EN00" / "post" / "atm" / "tc-analysis" / "track.txt"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    expected_time = [pd.Timestamp(2000, 8, 1, 0), pd.Timestamp(2000, 8, 1, 6)]
    for frame in (read_stitch_nodes_tracks([path]),
                  diagnostics._read_track(path, "case_2000050100", "EN00")):
        assert frame.lon.tolist() == [301.5, 302.0]
        assert frame.lat.tolist() == [15.0, 15.5]
        assert frame.wind.tolist() == [20.0, 25.0]
        assert frame.time.tolist() == expected_time


def test_unrecognized_track_layout_raises_instead_of_dropping_storms(tmp_path):
    from workflows.tropical_cyclones import leadtime_diagnostics as diagnostics
    from workflows.tropical_cyclones.track_density import read_stitch_nodes_tracks

    path = tmp_path / "track.txt"
    path.write_text("start\t1\t2000\t8\t1\t0\n\t301.5\t15.0\t9.9e+04\t2000\t8\t1\t0\n")
    with pytest.raises(ValueError, match="track.txt"):
        read_stitch_nodes_tracks([path])
    with pytest.raises(ValueError, match="track.txt"):
        diagnostics._read_track(path, "case_2000050100", "EN00")


def test_tracking_cli_reuses_a_published_zero_storm_track(tmp_path):
    from scripts.run_process_tc_track_e3sm import outputs_complete

    track, hist = tmp_path / "track.txt", tmp_path / "hist.nc"
    assert not outputs_complete(track, hist)
    track.write_text("")  # StitchNodes found no storms
    hist.write_bytes(b"histogram")
    assert outputs_complete(track, hist)
    hist.write_bytes(b"")
    assert not outputs_complete(track, hist)


def test_tracking_needs_the_notebook_warm_core_table(tmp_path):
    with pytest.raises(ValueError, match="warm_core"):
        ensure_tracks(repo_root=tmp_path, track_root=tmp_path, cases=["case"], members=["EN00"],
                      parsets=["set1"], settings={}, runner=lambda *a, **k: None)
    with pytest.raises(ValueError, match="Unknown tracking methods"):
        ensure_tracks(repo_root=tmp_path, track_root=tmp_path, cases=["case"], members=["EN00"],
                      parsets=["set9"], settings={"warm_core": WARM_CORE}, runner=lambda *a, **k: None)
