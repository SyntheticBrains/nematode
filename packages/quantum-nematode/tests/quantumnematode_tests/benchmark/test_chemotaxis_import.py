"""Chemotaxis import against Chen's recordings and the native simulation.

Covers the track-import spec's requirements "Chemotaxis tracks are placed in Chen's field"
(scenarios "A plate-frame track equals the native reading", "A fragment starting late is read" and
"Every family gives D") and "A chemotaxis round trip reproduces Chen's recordings and the native
simulation" (scenarios "A recording reads back as the bands read it" and "A simulated manifest
reuses seeds across families"). Only Chen's standard recordings are read, and only band cohorts of
Scheer's.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from quantumnematode.benchmark import references as refs
from wormbench import cli
from wormbench import data as wdata
from wormbench import grade as wg
from wormbench import track_export as te
from wormbench import track_import as ti
from wormbench.measurement import file_sha256
from wormbench.odour_field import chen_field

_REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_REPO / "scripts" / "analysis"))

# The smallest standard recording: 346 fragments.
RECORDING = "20230613"
# Disjoint from the committed round trip's 9401-9464.
SIMULATED_SEEDS = list(range(9501, 9517))


def _plate_walk(seed: int, seconds: int = ti.CHEMOTAXIS_SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """Return a walk on the plate from near the field's left edge, so it leaves and re-enters."""
    rng = np.random.default_rng(seed)
    origin = chen_field().origin_mm
    x = origin[0] + 1.0 + np.cumsum(rng.normal(0.0, 0.12, seconds))
    y = 50.0 + np.cumsum(rng.normal(0.0, 0.12, seconds))
    return x, y


def _plate_tracks(count: int) -> list[ti.ImportedTrack]:
    tracks = []
    for k in range(count):
        x, y = _plate_walk(k)
        t = np.arange(len(x), dtype=float)
        tracks.append(ti.ImportedTrack(animal=f"w{k}", t_s=t, x_mm=x, y_mm=y))
    return tracks


def _plate_metadata() -> ti.AssayMetadata:
    return ti.AssayMetadata(ti.CHEMOTAXIS, 0.0, None, frame="plate")


def test_a_plate_frame_track_equals_the_native_reading(tmp_path: Path) -> None:
    """Imported plate positions give exactly the native fragments of the same steps."""
    field = chen_field()
    tracks = _plate_tracks(4)
    native = [ti.to_steps(t.x_mm, t.y_mm, None) for t in tracks]
    path = te.write_csv(tmp_path / "plate.csv", tracks, _plate_metadata())
    imported, _ = ti.import_chemotaxis(path)
    expected = wg.chemotaxis_fragments(native, field)
    found = wg.chemotaxis_fragments(imported, field, frame="field")
    assert len(found) == len(expected) > len(tracks)  # every walk leaves the field and returns
    for (ex, ey), (fx, fy) in zip(expected, found, strict=True):
        assert np.array_equal(ex, fx)
        assert np.array_equal(ey, fy)
    counts = wg.outside_field(imported, field)
    assert 0 < counts["outside_field"] < counts["present"]


def test_wcon_grades_as_the_csv(tmp_path: Path) -> None:
    """Both formats of one plate-frame population give the same v4 chemotaxis grading."""
    tracks, gradings = _plate_tracks(6), []
    for writer, name in ((te.write_csv, "p.csv"), (te.write_wcon, "p.wcon")):
        path = writer(tmp_path / name, tracks, _plate_metadata())
        manifest = tmp_path / f"{name}.txt"
        manifest.write_text(f"chemotaxis {path.name}\n")
        graded = wg.grade_track_manifest(manifest, "v4")
        graded.pop("manifest")
        gradings.append(graded)
    assert gradings[0] == gradings[1]
    assert set(gradings[0]["families"]) == {"chemotaxis"}
    assert gradings[0]["chemotaxis_import"]["outside_field"] > 0


def test_a_late_fragment_is_graded_and_an_empty_one_refused(tmp_path: Path) -> None:
    """A track starting inside the window is read from there; one wholly before it is refused."""
    x, y = _plate_walk(1, 400)
    late = ti.ImportedTrack("late", np.arange(1000.0, 1400.0), x, y)
    path = te.write_csv(tmp_path / "late.csv", [late], _plate_metadata())
    (steps,), counts = ti.import_chemotaxis(path)
    assert len(steps) == 400
    assert counts == ti.WindowCounts(400, 0)
    early = ti.ImportedTrack("early", np.arange(0.0, 400.0), x, y)
    metadata = ti.AssayMetadata(ti.CHEMOTAXIS, 500.0, None, frame="plate")
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"chemotaxis {te.write_csv(tmp_path / 'early.csv', [early], metadata)}\n")
    with pytest.raises(ValueError, match="early: no sample in the chemotaxis window"):
        wg.grade_track_manifest(manifest, "v4")


def test_a_chen_recording_reads_back_as_the_bands_read_it(tmp_path: Path) -> None:
    """One standard recording, in the field frame, gives the bands' statistics and presence."""
    import track_import_check as tic  # pyright: ignore[reportMissingImports]

    record = tic.chen_round_trip(tmp_path, dates=(RECORDING,))
    assert set(record) == {RECORDING}
    entry = record[RECORDING]
    assert entry["fragments"] > 1
    for fmt in ("csv", "wcon"):
        assert entry[fmt]["equal"], fmt
        assert entry[fmt]["outside_window"] == 0


@pytest.mark.slow
def test_the_simulated_round_trip_equals_the_native_grading(tmp_path: Path) -> None:
    """Unmeasured plate windows, graded with --simulated, give the native measured grading."""
    import track_import_check as tic  # pyright: ignore[reportMissingImports]

    record = tic.simulated_round_trip(tmp_path, SIMULATED_SEEDS)
    for fmt in ("csv", "wcon"):
        assert record[fmt] == {"steps_equal": True, "grading_equal": True}, fmt
    # Not vacuous: some samples leave the field, so blanking splits animals into fragments, and
    # the reversal share is read from the labels.
    assert record["outside_field"]["outside_field"] > 0
    assert record["fragments"] > record["animals"] == len(SIMULATED_SEEDS)
    assert record["grading"]["reversal_share"] is not None


def _lawn_files(directory: Path, count: int) -> list[str]:
    """Band-cohort Scheer animals on both lawns, and synthetic 45-min search tracks."""
    import benchmark_grade as bg  # pyright: ignore[reportMissingImports]
    import track_import_check as tic  # pyright: ignore[reportMissingImports]

    bands = bg.load_bands()
    scheer = refs.load_scheer_tracks()
    t = np.arange(scheer.x.shape[1], dtype=float)
    lines = []
    for family in ("small_lawn", "uniform_lawn"):
        rows = scheer.arm(bands["arms"][family]["arm"])
        rows = rows[scheer.side[rows] == refs.BANDS][:count]
        tic.refuse_held_out(scheer, rows)
        for i in rows:
            metadata = tic._lawn_metadata(family, scheer.boundary_radius[i])
            path = tic.write_track(
                directory,
                f"{family}-{i}",
                "csv",
                t,
                scheer.x[i],
                scheer.y[i],
                metadata,
            )
            lines.append(f"{family} {path.name}")
    rng = np.random.default_rng(5)
    for k in range(count):
        x, y = np.cumsum(rng.normal(0.0, 0.05, (2, 2700)), axis=1)
        metadata = {"family": "local_search", "analysis_start_s": 0.0}
        path = tic.write_track(directory, f"search-{k}", "csv", np.arange(2700.0), x, y, metadata)
        lines.append(f"local_search {path.name}")
    return lines


def test_every_family_gives_d(tmp_path: Path) -> None:
    """With a chemotaxis file beside the three lawn and search families, D is defined."""
    lines = _lawn_files(tmp_path, 8)
    chen = refs.load_chen_tracks()
    r = chen.recording_date.index(RECORDING)
    assert chen.recording_protocol[r] == "standard"
    tracks = [
        ti.ImportedTrack(f"fragment_{i}", first + np.arange(len(x), dtype=float), x, y)
        for i, (rec, first, x, y) in enumerate(chen.fragments())
        if rec == r
    ]
    field_frame = ti.AssayMetadata(ti.CHEMOTAXIS, 1.0, None, frame="field")
    te.write_csv(tmp_path / "chen.csv", tracks, field_frame)
    (tmp_path / "lawns.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "all.txt").write_text("\n".join([*lines, "chemotaxis chen.csv"]) + "\n")
    out = tmp_path / "all.json"
    assert cli.main(["grade", "--manifest", str(tmp_path / "all.txt"), "--out", str(out)]) == 0
    graded = json.loads(out.read_text())
    lawns = wg.grade_track_manifest(tmp_path / "lawns.txt", "v4")
    assert graded["D"] is not None
    assert lawns["D"] is None
    assert graded["D_fit"] == lawns["D_fit"]
    assert graded["n"]["chemotaxis"] == len(tracks)
    assert graded["chemotaxis_import"] == {
        "unit": "animal ids",
        "outside_window": 0,
        "present": sum(len(t.t_s) for t in tracks),
        "outside_field": 0,
    }
    # The grader's field-frame path reads the recording as the bands do, value for value.
    import benchmark_bands as bb  # pyright: ignore[reportMissingImports]
    from wormbench import chemotaxis as ch

    reading = bb.chemotaxis_recordings(chen, ch.pooled_statistics_v3, dates=(RECORDING,))[RECORDING]
    found = {k: v["value"] for k, v in graded["families"]["chemotaxis"].items()}
    assert found == reading["statistics"]
    lower_bounds = reading["presence"]["lower_bounds"]
    assert graded["chemotaxis_presence"]["lower_bounds"] == lower_bounds
    chen_sha256 = file_sha256(wdata.path("benchmark", "chen2025_tracks.npz"))
    assert graded["wormbench"]["chen_tracks_sha256"] == chen_sha256
    lawns_out = tmp_path / "lawns.json"
    lawns_args = ["grade", "--manifest", str(tmp_path / "lawns.txt"), "--out", str(lawns_out)]
    assert cli.main(lawns_args) == 0
    assert "chen_tracks_sha256" not in json.loads(lawns_out.read_text())["wormbench"]


def test_a_simulated_chemotaxis_file_is_graded_on_chens_rig(tmp_path: Path) -> None:
    """--simulated grading measures a chemotaxis window on the bands' Chen rig, seed by seed."""
    import benchmark_grade as bg  # pyright: ignore[reportMissingImports]
    from wormbench import measurement as wm

    tracks = []
    for k, seed in enumerate((11, 12, 13)):
        x, y = _plate_walk(k)
        t = np.arange(len(x), dtype=float)
        track = ti.ImportedTrack(animal=f"w{k}", t_s=t, x_mm=x, y_mm=y)
        tracks.append(ti.SimulatedTrack(track=track, primitives=("run",) * len(x), seed=seed))
    path = te.write_csv(tmp_path / "sim.csv", tracks, _plate_metadata())
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"chemotaxis {path.name}\n")
    graded = wg.grade_track_manifest(manifest, "v4", simulated=True)
    bands = bg.load_bands_v4()
    model = wm.TrackerModel.from_dict(bands["measurement"]["chemotaxis"])
    origin = np.array(chen_field().origin_mm)
    measured = []
    for simulated in tracks:
        steps = ti.to_steps(simulated.track.x_mm, simulated.track.y_mm, None)
        for step in steps:
            step.primitive = "run"
        measured.append(wm.measure(steps, simulated.seed, model))
    shifted = [
        [dataclasses.replace(s, x=s.x - origin[0], y=s.y - origin[1]) for s in a] for a in measured
    ]
    expected = bg._finite(wg.grade_populations_v4({}, shifted, bands, chemotaxis_frame="field"))
    for key in ("source", "manifest", "bands", "chemotaxis_import"):
        graded.pop(key, None)
    assert json.dumps(bg._finite(graded), sort_keys=True) == json.dumps(expected, sort_keys=True)
    # The rig cut the animals: some seconds are missing after measurement.
    assert sum(np.isnan(s.x) for a in measured for s in a) > 0
