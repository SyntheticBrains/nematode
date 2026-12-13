"""Chemotaxis tracks: their frame and window, the refusals, and both writers, with no Chen file.

Chen's recordings are not in the package, so nothing here reads them: positions are given in the
field frame, or the field's origin is replaced. Covers the track-import spec's requirement
"Chemotaxis tracks are placed in Chen's field" and the benchmark-package spec's requirements "A
command-line grader with the project's output" (scenario "Chemotaxis on v1") and "Tracks written in
the formats the grader reads" (scenario "A chemotaxis file carries its frame").
"""

from __future__ import annotations

import csv
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from wormbench import cli, data, odour_field, references
from wormbench import grade as wg
from wormbench import measurement as mm
from wormbench import track_export as te
from wormbench import track_import as ti

if TYPE_CHECKING:
    from pathlib import Path

WINDOW = ti.CHEMOTAXIS_SAMPLES
ORIGIN = (4.5, 12.25)


def _metadata(frame: str = "field", start: float = 0.0) -> ti.AssayMetadata:
    return ti.parse_metadata({"family": "chemotaxis", "frame": frame, "analysis_start_s": start})


def _track(animal: str, first: int, seconds: int) -> ti.ImportedTrack:
    t = np.arange(first, first + seconds, dtype=float)
    return ti.ImportedTrack(animal=animal, t_s=t, x_mm=10.0 + 0.01 * t, y_mm=20.0 - 0.005 * t)


@pytest.fixture
def origin(monkeypatch: pytest.MonkeyPatch) -> tuple[float, float]:
    """Replace the field's origin on the plate, so the plate frame needs no Chen file."""
    monkeypatch.setattr(ti, "field_origin", lambda: ORIGIN)
    return ORIGIN


@pytest.mark.parametrize("frame", ["field", "plate"])
def test_a_chemotaxis_file_states_its_frame_and_start(frame: str) -> None:
    """The frame and the window's start are read as given, and there is no lawn."""
    metadata = _metadata(frame, 12.0)
    assert (metadata.family, metadata.frame) == ("chemotaxis", frame)
    assert metadata.analysis_start_s == 12.0
    assert metadata.lawn is None


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"analysis_start_s": 0.0}, "needs a frame"),
        ({"frame": "image", "analysis_start_s": 0.0}, "needs a frame"),
        ({"frame": "field", "analysis_start_s": 0.0, "lawn": "uniform"}, "no lawn"),
        ({"frame": "field"}, "needs analysis_start_s"),
        ({"frame": "field", "analysis_start_s": math.nan}, "finite"),
    ],
)
def test_chemotaxis_metadata_is_refused_unless_complete(raw: dict, match: str) -> None:
    """A missing or unknown frame, a lawn, and a missing or non-finite start are refused."""
    with pytest.raises(ValueError, match=match):
        ti.parse_metadata({"family": "chemotaxis", **raw})


def test_the_window_keeps_each_animal_from_its_first_to_its_last_sample_in_it(
    tmp_path: Path,
) -> None:
    """Samples before and after the window are dropped and counted; a late fragment is kept."""
    tracks = [_track("early", 0, 2100), _track("late", 1500, 200)]
    path = te.write_csv(tmp_path / "c.csv", tracks, _metadata(start=100.0))
    animals, counts = ti.import_chemotaxis(path)
    assert [len(a) for a in animals] == [WINDOW, 200]  # 100..1899, and 1500..1699
    assert animals[0][0].x == pytest.approx(10.0 + 0.01 * 100)
    assert animals[1][0].x == pytest.approx(10.0 + 0.01 * 1500)
    assert counts == ti.WindowCounts(WINDOW + 200, 2100 - WINDOW)


def test_positions_in_the_field_frame_are_kept_and_plate_positions_are_moved(
    tmp_path: Path,
    origin: tuple[float, float],
) -> None:
    """A field-frame file is read as given; a plate-frame file loses the field's origin."""
    track = _track("w1", 0, WINDOW)
    read = {}
    for frame in ("field", "plate"):
        path = te.write_csv(tmp_path / f"{frame}.csv", [track], _metadata(frame))
        (animal,), _ = ti.import_chemotaxis(path)
        read[frame] = np.array([(s.x, s.y) for s in animal])
    assert np.array_equal(read["field"], np.column_stack([track.x_mm, track.y_mm]))
    assert np.array_equal(read["plate"], read["field"] - np.array(origin))


def test_an_animal_with_no_sample_in_the_window_is_refused(tmp_path: Path) -> None:
    """An animal tracked only before the window would be graded as nothing, so it is refused."""
    path = te.write_csv(tmp_path / "c.csv", [_track("w1", 0, 50)], _metadata(start=100.0))
    with pytest.raises(ValueError, match="w1: no sample in the chemotaxis window"):
        ti.import_chemotaxis(path)


@pytest.mark.parametrize("frame", ["field", "plate"])
def test_both_writers_carry_the_frame(tmp_path: Path, frame: str) -> None:
    """CSV and WCON read back with the frame, and the command converts one to the other."""
    tracks, metadata = [_track("w1", 0, 300), _track("w2", 50, 300)], _metadata(frame, 25.0)
    csv_path = te.write_csv(tmp_path / "c.csv", tracks, metadata)
    wcon_path = te.write_wcon(tmp_path / "c.wcon", tracks, metadata)
    assert json.loads(csv_path.with_name("c.csv.json").read_text())["frame"] == frame
    for path in (csv_path, wcon_path):
        assert ti.read_tracks(path)[1] == metadata
    out = tmp_path / "converted.wcon"
    assert cli.main(["wcon", "--tracks", str(csv_path), "--out", str(out)]) == 0
    assert ti.read_tracks(out)[1] == metadata


def test_writers_refuse_a_lawn_or_a_frame_where_it_does_not_belong(tmp_path: Path) -> None:
    """Chemotaxis holds no lawn and no lawn flag; a lawn family holds no frame."""
    track = _track("w1", 0, 10)
    with_lawn = ti.AssayMetadata("chemotaxis", 0.0, ti.Lawn(), frame="field")
    with pytest.raises(ValueError, match="lawn"):
        te.write_csv(tmp_path / "a.csv", [track], with_lawn)
    no_frame = ti.AssayMetadata("chemotaxis", 0.0, None, frame=None)
    with pytest.raises(ValueError, match="frame"):
        te.write_wcon(tmp_path / "b.wcon", [track], no_frame)
    lawn_with_frame = ti.AssayMetadata("uniform_lawn", 0.0, ti.Lawn(), frame="field")
    with pytest.raises(ValueError, match="frame"):
        te.write_csv(tmp_path / "c.csv", [track], lawn_with_frame)
    flagged = ti.ImportedTrack(
        animal="w1",
        t_s=track.t_s,
        x_mm=track.x_mm,
        y_mm=track.y_mm,
        on_lawn=np.ones(len(track.t_s), dtype=bool),
    )
    for write in (te.write_csv, te.write_wcon):
        with pytest.raises(ValueError, match="on_lawn"):
            write(tmp_path / "d.out", [flagged], _metadata())


def test_chemotaxis_on_v1_is_refused(tmp_path: Path) -> None:
    """v1 has no chemotaxis bands, so a chemotaxis line is refused before anything is read."""
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("chemotaxis missing.csv\n")
    with pytest.raises(ValueError, match="v1 has no chemotaxis bands"):
        wg.grade_track_manifest(manifest, "v1")


def _simulated_csv(
    path: Path,
    animals: dict[str, int | None],
    metadata: dict,
    *,
    first: int = 0,
    seconds: int = WINDOW + 60,
) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["animal", "t_s", "x", "y", "primitive", "seed"])
        for k, (animal, seed) in enumerate(animals.items()):
            for t in range(first, first + seconds):
                x = 10.0 + 0.01 * t + k
                writer.writerow([animal, float(t), x, 20.0, "run", "" if seed is None else seed])
    path.with_name(path.name + ".json").write_text(json.dumps(metadata))
    return path


SIMULATED = {"family": "chemotaxis", "frame": "field", "analysis_start_s": 30.0, "units": "mm"}
STILL = mm.TrackerModel(jitter_mm=0.0)
CHEN = mm.TrackerModel(jitter_mm=0.0, stream_key=mm.CHEMOTAXIS_STREAM)


@pytest.mark.parametrize("frame", ["field", "plate"])
def test_a_simulated_window_is_cut_measured_and_moved(
    tmp_path: Path,
    origin: tuple[float, float],
    frame: str,
) -> None:
    """Each animal's window is cut at its start, measured on its seed, then put in the field."""
    path = _simulated_csv(tmp_path / "s.csv", {"w1": 3, "w2": 4}, {**SIMULATED, "frame": frame})
    animals, counts = ti.import_simulated_chemotaxis(path, CHEN)
    assert [seed for seed, _ in animals] == [3, 4]
    shift = np.array(origin) if frame == "plate" else np.zeros(2)
    for k, (_, steps) in enumerate(animals):
        t = np.arange(30, 30 + WINDOW, dtype=float)
        expected = np.column_stack([10.0 + 0.01 * t + k, np.full(WINDOW, 20.0)]) - shift
        assert np.array_equal(np.array([(s.x, s.y) for s in steps]), expected)
        assert {s.primitive for s in steps} == {"run"}
    assert counts == ti.WindowCounts(2 * WINDOW, 2 * 60)


def test_the_measurement_is_drawn_on_each_animals_seed(tmp_path: Path) -> None:
    """A noisy rig moves each animal by its own seed's draws, the same as measuring it alone."""
    model = mm.TrackerModel(jitter_mm=0.01, stream_key=mm.CHEMOTAXIS_STREAM)
    path = _simulated_csv(tmp_path / "s.csv", {"w1": 3}, SIMULATED)
    ((seed, steps),), _ = ti.import_simulated_chemotaxis(path, model)
    plain, _ = ti.read_simulated(path)
    window = ti.to_steps(
        np.asarray(plain[0].track.x_mm[30 : 30 + WINDOW]),
        np.asarray(plain[0].track.y_mm[30 : 30 + WINDOW]),
        None,
    )
    for step in window:
        step.primitive = "run"
    alone = mm.measure(window, 3, model)
    assert seed == 3
    assert [(s.x, s.y) for s in steps] == [(s.x, s.y) for s in alone]


@pytest.mark.parametrize(
    ("animals", "first", "seconds", "match"),
    [
        ({"w1": 1}, 0, WINDOW, "does not cover its"),
        ({"w1": 1}, 31, WINDOW + 60, "starts 1 s after its window"),
        ({"w1": None}, 0, WINDOW + 60, "needs a seed"),
    ],
)
def test_a_simulated_window_that_cannot_be_measured_is_refused(
    tmp_path: Path,
    animals: dict[str, int | None],
    first: int,
    seconds: int,
    match: str,
) -> None:
    """A track short of its window, starting after it, or with no seed is refused."""
    path = _simulated_csv(tmp_path / "s.csv", animals, SIMULATED, first=first, seconds=seconds)
    with pytest.raises(ValueError, match=match):
        ti.import_simulated_chemotaxis(path, CHEN)


def test_a_fractional_window_start_is_refused(tmp_path: Path) -> None:
    """A simulated window starts on one of the track's own seconds."""
    metadata = {**SIMULATED, "analysis_start_s": 30.5}
    path = _simulated_csv(tmp_path / "s.csv", {"w1": 1}, metadata)
    with pytest.raises(ValueError, match="own seconds"):
        ti.import_simulated_chemotaxis(path, CHEN)


LAWN = {"family": "uniform_lawn", "analysis_start_s": 0.0, "lawn": "uniform", "units": "mm"}


def test_seeds_are_unique_within_a_family_only(tmp_path: Path) -> None:
    """One animal's assays share its seed across families; two animals of one family may not."""
    lawn = _simulated_csv(tmp_path / "lawn.csv", {"w1": 7}, LAWN, seconds=2400)
    first = _simulated_csv(tmp_path / "a.csv", {"w1": 7}, SIMULATED)
    second = _simulated_csv(tmp_path / "b.csv", {"w2": 7}, SIMULATED)
    shared = tmp_path / "shared.txt"
    shared.write_text(f"uniform_lawn {lawn.name}\nchemotaxis {first.name}\n")
    populations = wg.simulated_track_populations(shared, STILL, chemotaxis_model=CHEN)
    assert {k: len(v) for k, v in populations.items()} == {"uniform_lawn": 1, "chemotaxis": 1}
    repeated = tmp_path / "repeated.txt"
    repeated.write_text(f"chemotaxis {first.name}\nchemotaxis {second.name}\n")
    with pytest.raises(ValueError, match="seed 7 is used twice in chemotaxis"):
        wg.simulated_track_populations(repeated, STILL, chemotaxis_model=CHEN)


def test_a_simulated_chemotaxis_line_needs_chens_rig(tmp_path: Path) -> None:
    """Without Chen's rig, a simulated chemotaxis line is refused, not measured on the lawn's."""
    path = _simulated_csv(tmp_path / "a.csv", {"w1": 7}, SIMULATED)
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"chemotaxis {path.name}\n")
    with pytest.raises(ValueError, match="Chen's rig"):
        wg.simulated_track_populations(manifest, STILL)


def test_a_lawn_only_grading_never_opens_chens_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worked example grades with Chen's recordings unreadable, and records no Chen checksum."""

    def refuse() -> None:
        msg = "Chen's recordings were opened"
        raise AssertionError(msg)

    monkeypatch.setattr(references, "load_chen_tracks", refuse)
    monkeypatch.setattr(odour_field, "load_chen_tracks", refuse)
    data.set_root(None)
    example = tmp_path / "example"
    assert cli.main(["example", "--out", str(example)]) == 0
    out = tmp_path / "graded.json"
    assert cli.main(["grade", "--manifest", str(example / "manifest.txt"), "--out", str(out)]) == 0
    graded = json.loads(out.read_text())
    assert "chemotaxis_import" not in graded
    assert "chen_tracks_sha256" not in graded["wormbench"]


def test_a_simulated_chemotaxis_file_is_measured_only_on_chens_rig(tmp_path: Path) -> None:
    """A tracker model on another stream, such as the lawn's, is refused, as is no model."""
    path = _simulated_csv(tmp_path / "s.csv", {"w1": 3}, SIMULATED)
    with pytest.raises(ValueError, match="Chen's rig, stream 2037"):
        ti.import_simulated_chemotaxis(path, STILL)
    with pytest.raises(ValueError, match="Chen's rig: pass its model"):
        ti.import_simulated_population(path, STILL)
    family, animals = ti.import_simulated_population(path, STILL, chemotaxis_model=CHEN)
    assert (family, [seed for seed, _ in animals]) == ("chemotaxis", [3])


def test_a_lawn_flag_on_a_chemotaxis_track_is_refused(tmp_path: Path) -> None:
    """A chemotaxis worm is off food, so an on_lawn column is refused, not ignored."""
    path = tmp_path / "c.csv"
    path.write_text("animal,t_s,x,y,on_lawn\nw1,0.0,1.0,1.0,1\nw1,1.0,1.0,1.0,1\n")
    path.with_name("c.csv.json").write_text(json.dumps(SIMULATED))
    with pytest.raises(ValueError, match="w1: a chemotaxis track is off food"):
        ti.import_chemotaxis(path)


def test_a_manifest_line_must_name_the_files_family(tmp_path: Path) -> None:
    """A chemotaxis line over a lawn file, and a lawn line over a chemotaxis file, are refused."""
    lawn = _simulated_csv(tmp_path / "lawn.csv", {"w1": 7}, LAWN, seconds=2400)
    chemotaxis = te.write_csv(tmp_path / "c.csv", [_track("w1", 0, 100)], _metadata())
    for line in (f"chemotaxis {lawn.name}", f"uniform_lawn {chemotaxis.name}"):
        manifest = tmp_path / "manifest.txt"
        manifest.write_text(line + "\n")
        with pytest.raises(ValueError, match="declares family"):
            wg.track_populations(manifest)


def test_simulated_chemotaxis_converts_to_wcon_and_grades_the_same(
    tmp_path: Path,
    origin: tuple[float, float],
) -> None:
    """The command carries labels, seeds and the frame, and both files measure identically."""
    source = _simulated_csv(tmp_path / "s.csv", {"w1": 3, "w2": 4}, {**SIMULATED, "frame": "plate"})
    out = tmp_path / "s.wcon"
    assert cli.main(["wcon", "--tracks", str(source), "--out", str(out), "--simulated"]) == 0
    model = mm.TrackerModel(jitter_mm=0.01, stream_key=mm.CHEMOTAXIS_STREAM)
    from_csv, csv_counts = ti.import_simulated_chemotaxis(source, model)
    from_wcon, wcon_counts = ti.import_simulated_chemotaxis(out, model)
    assert ti.read_simulated(out)[1].frame == "plate"
    assert csv_counts == wcon_counts
    for (a_seed, a), (b_seed, b) in zip(from_csv, from_wcon, strict=True):
        assert a_seed == b_seed
        assert [(s.x, s.y, s.primitive) for s in a] == [(s.x, s.y, s.primitive) for s in b]


def test_a_chemotaxis_grading_without_chens_file_is_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where Chen's tracks cannot be found, the command says so in one line."""

    def missing() -> None:
        msg = "benchmark/chen2025_tracks.npz: no source holds it; run `wormbench data fetch`"
        raise data.MissingDataError(msg)

    monkeypatch.setattr(odour_field, "load_chen_tracks", missing)
    monkeypatch.setattr(references, "load_chen_tracks", missing)
    path = te.write_csv(tmp_path / "c.csv", [_track("w1", 0, 100)], _metadata("plate"))
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(f"chemotaxis {path.name}\n")
    with pytest.raises(SystemExit, match="wormbench data fetch"):
        cli.main(["grade", "--manifest", str(manifest), "--out", str(tmp_path / "g.json")])


@pytest.mark.parametrize("start", [None, "soon", [0.0], {"s": 0}])
def test_a_start_that_is_not_a_number_is_refused(start: object) -> None:
    """A window start that cannot be read as seconds is refused with its value, not a traceback."""
    raw = {"family": "chemotaxis", "frame": "field", "analysis_start_s": start}
    with pytest.raises(ValueError, match="analysis_start_s must be a number of seconds"):
        ti.parse_metadata(raw)


def _whole_grid_reading(
    track: ti.ImportedTrack,
    start: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return the window and counts read from the whole 1-s grid, as they were read before."""
    x, y, _ = ti.resample_1s(track)
    keep = ti._window_mask(float(track.t_s[0]) + np.arange(len(x), dtype=float), start)
    present = np.isfinite(x) & np.isfinite(y)
    kept = np.flatnonzero(keep)
    span = slice(int(kept[0]), int(kept[-1]) + 1)
    return x[span], y[span], int((keep & present).sum()), int((~keep & present).sum())


@pytest.mark.parametrize("seed", range(6))
def test_the_window_is_read_exactly_as_from_the_whole_grid(seed: int) -> None:
    """Irregular times, gaps and missing samples: the window and counts match the whole grid's."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.choice([0.25, 0.5, 1.0, 1.0, 1.7, 3.0], size=5000)) + rng.uniform(-50, 50)
    x = np.cumsum(rng.normal(0.0, 0.1, len(t)))
    y = np.cumsum(rng.normal(0.0, 0.1, len(t)))
    x[rng.random(len(t)) < 0.02] = math.nan
    track = ti.ImportedTrack(animal="w", t_s=t, x_mm=x, y_mm=y)
    start = float(rng.uniform(t[0] - 200, t[-1] - 100))
    metadata = ti.AssayMetadata("chemotaxis", start, None, frame="field")
    (steps,), counts = ti._chemotaxis_animals([track], metadata)
    ex, ey, inside, outside = _whole_grid_reading(track, start)
    assert counts == ti.WindowCounts(inside, outside)
    assert outside > 0
    found = np.array([(s.x, s.y) for s in steps])
    assert np.array_equal(found, np.column_stack([ex, ey]), equal_nan=True)


def test_a_stray_far_off_sample_costs_only_the_window() -> None:
    """A sample years after the window adds one present second outside it, and no grid to read."""
    t = np.concatenate([np.arange(0.0, 2000.0), [1e12]])
    track = ti.ImportedTrack(animal="w", t_s=t, x_mm=np.ones(len(t)), y_mm=np.ones(len(t)))
    metadata = ti.AssayMetadata("chemotaxis", 100.0, None, frame="field")
    (steps,), counts = ti._chemotaxis_animals([track], metadata)
    assert len(steps) == WINDOW
    assert counts == ti.WindowCounts(WINDOW, 2000 - WINDOW + 1)
