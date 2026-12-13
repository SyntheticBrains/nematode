#!/usr/bin/env python
"""The track importer's round-trip control: export real tracks, re-import them, match the native path.

- **Lawn families:** the band-cohort Scheer animals of the wild-type small-lawn arm and the
  uniform-well arm (split side ``bands`` only), each written as a CSV with its sidecar and as WCON,
  with its own lawn boundary, re-imported and cut by ``track_import.import_population``. Every
  animal's tally, and the population's statistics, must equal the native path's
  (``real_on_lawn`` and ``animal_windows`` on the same positions). Each animal's kinematic tally,
  the input of B v2's kinematics family, must equal the native path's too.
- **Local search:** Roberts 2016's off-food tracks from the detector's calibration cohorts, written
  and re-imported the same way. Each worm's detector onsets and valid seconds must equal the native
  path's. Roberts' tracks are 10 min, shorter than the local-search window, so the comparison is at
  the detector, the input the family's statistics are computed from.

No held-out animal or cohort is written: the script refuses before writing anything.

With ``--chemotaxis`` it runs the chemotaxis family's two round trips instead, and writes their own
record:

- **Chen's recordings:** each of Chen et al. 2025's six standard-protocol recordings, written in the
  imaged field's frame as CSV and as WCON, one animal per fragment, from 1 s, re-imported and read:
  every v3 statistic and both presence lower bounds must equal the bands' own reading of that
  recording exactly. The two off-protocol recordings are not read.
- **The native simulation:** the constant-hazard negative's chemotaxis animals, their unmeasured
  windows written in the plate's frame with labels and seeds and graded as simulated tracks: each
  animal's measured positions, labels and lost seconds, and the v4 grading, must equal the native
  simulation's exactly, with samples outside the field and animals cut into several fragments.

Usage::

    uv run python scripts/analysis/track_import_check.py --out <roundtrip.json>
    uv run python scripts/analysis/track_import_check.py --chemotaxis --out <chemotaxis.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from quantumnematode.benchmark import grading as g
from quantumnematode.benchmark import readouts as ro
from quantumnematode.benchmark import references as refs
from quantumnematode.benchmark import track_import as ti
from wormbench import track_export as te

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_grade as bg
import reorientation_detector_calibration as rdc

DESCRIPTION = "The track importer's round trip against the native grading path."
_REPO = Path(__file__).resolve().parents[2]
OUT = (
    _REPO
    / "docs"
    / "experiments"
    / "logbooks"
    / "supporting"
    / "114-track-import"
    / "roundtrip.json"
)
FORMATS = ("csv", "wcon")
TOLERANCE = 1e-12
CHEMOTAXIS_OUT = OUT.with_name("chemotaxis_roundtrip.json")
# The simulated round trip's animals: seeds of their own, outside every registered block.
CHEMOTAXIS_SEEDS = list(range(9401, 9465))


def calibration_cohorts() -> list[str]:
    """Return the detector's calibration cohorts, by the calibration script's own split."""
    order = [
        rdc.ROBERTS_COHORTS[i]
        for i in np.random.default_rng(rdc.SPLIT_SEED).permutation(len(rdc.ROBERTS_COHORTS))
    ]
    return order[:3]


def write_track(  # noqa: PLR0913 - one animal's file: where, what and its metadata
    directory: Path,
    name: str,
    fmt: str,
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    metadata: dict[str, Any],
) -> Path:
    """Write one animal as a CSV with its sidecar, or as WCON, with the package's writers."""
    track = ti.ImportedTrack(animal=name, t_s=t, x_mm=x, y_mm=y)
    assay = ti.parse_metadata(metadata)
    if fmt == "csv":
        return te.write_csv(directory / f"{name}.csv", [track], assay)
    return te.write_wcon(directory / f"{name}.wcon", [track], assay)


def _lawn_metadata(family: str, radii: np.ndarray) -> dict[str, Any]:
    if family == "uniform_lawn":
        return {"family": family, "analysis_start_s": 0.0, "lawn": "uniform"}
    return {
        "family": family,
        "analysis_start_s": 0.0,
        "lawn": {"centre": [0.0, 0.0], "radii": [float(r) for r in radii]},
    }


def lawn_round_trip(
    tracks: refs.ScheerTracks,
    arm: str,
    family: str,
    clf: Any,  # noqa: ANN401 - the benchmark's classifier
    directory: Path,
) -> dict[str, Any]:
    """Return one arm's native and imported tallies and statistics, and whether they match."""
    rows = tracks.arm(arm)
    rows = rows[tracks.side[rows] == refs.BANDS]
    refuse_held_out(tracks, rows)
    uniform = family == "uniform_lawn"
    native = []
    native_kin = []
    imported: dict[str, list[np.ndarray]] = {fmt: [] for fmt in FORMATS}
    imported_kin: dict[str, list[np.ndarray]] = {fmt: [] for fmt in FORMATS}
    t = np.arange(tracks.x.shape[1], dtype=float)
    for i in rows:
        lawn = g.real_on_lawn(tracks.x[i], tracks.y[i], tracks.boundary_radius[i], uniform=uniform)
        windows = g.animal_windows(tracks.x[i], tracks.y[i], lawn, clf)
        native.append(g.tally(windows))
        native_kin.append(g.kinematic_tally(windows, tracks.x[i], tracks.y[i], lawn))
        metadata = _lawn_metadata(family, tracks.boundary_radius[i])
        for fmt in FORMATS:
            path = write_track(
                directory,
                f"{family}-{i}",
                fmt,
                t,
                tracks.x[i],
                tracks.y[i],
                metadata,
            )
            found, animals = ti.import_population(path)
            assert found == family  # noqa: S101 - the file was written with this family
            steps = animals[0]
            imported_windows = g.simulated_windows(steps, clf, uniform=uniform)
            imported[fmt].append(g.tally(imported_windows))
            x = np.array([s.x for s in steps], dtype=float)
            y = np.array([s.y for s in steps], dtype=float)
            on = (
                np.ones(len(steps), dtype=bool)
                if uniform
                else np.array([bool(s.on_lawn) for s in steps])
            )
            imported_kin[fmt].append(g.kinematic_tally(imported_windows, x, y, on))
    native_total = np.sum(native, axis=0)
    result: dict[str, Any] = {
        "arm": arm,
        "animals": len(rows),
        "native_statistics": g.lawn_statistics(native_total),
    }
    for fmt in FORMATS:
        tallies = np.vstack(imported[fmt])
        statistics = g.lawn_statistics(tallies.sum(axis=0))
        same_tallies = bool(np.array_equal(tallies, np.vstack(native)))
        same_statistics = all(
            (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOLERANCE
            for a, b in (
                (statistics[k], result["native_statistics"][k]) for k in result["native_statistics"]
            )
        )
        result[fmt] = {
            "statistics": statistics,
            "tallies_equal": same_tallies,
            "statistics_equal": same_statistics,
            # B v2's kinematics: every animal's kinematic tally, through the importer, as native.
            "kinematic_tallies_equal": bool(
                np.array_equal(np.vstack(imported_kin[fmt]), np.vstack(native_kin)),
            ),
            "kinematic_statistics": g.kinematic_statistics(
                np.vstack(imported_kin[fmt]).sum(axis=0),
            ),
        }
    return result


def search_round_trip(directory: Path) -> dict[str, Any]:
    """Return Roberts' calibration worms' native and imported detector output, and whether they match."""
    tracks = refs.load_search_tracks("roberts2016")
    cohorts = calibration_cohorts()
    refuse_held_out_cohorts(cohorts)
    rows = [i for i, c in enumerate(tracks.cohort) if c in cohorts]
    t = np.arange(tracks.x.shape[1], dtype=float)
    detector = g.OFF_FOOD_DETECTOR
    matches = dict.fromkeys(FORMATS, 0)
    onsets = 0
    for i in rows:
        native_onsets = ro.reversal_onsets(tracks.x[i], tracks.y[i], detector)
        native_valid = ro.valid_seconds(tracks.x[i], tracks.y[i])
        onsets += len(native_onsets)
        metadata = {"family": "local_search", "analysis_start_s": 0.0}
        for fmt in FORMATS:
            path = write_track(directory, f"search-{i}", fmt, t, tracks.x[i], tracks.y[i], metadata)
            imported, _ = ti.read_tracks(path)
            x, y, _ = ti.resample_1s(imported[0])
            found = ro.reversal_onsets(x, y, detector)
            valid = ro.valid_seconds(x, y)
            if np.array_equal(found, native_onsets) and np.array_equal(valid, native_valid):
                matches[fmt] += 1
    return {
        "source": "roberts2016",
        "cohorts": cohorts,
        "worms": len(rows),
        "native_onsets": onsets,
        **{
            fmt: {"worms_matching": matches[fmt], "equal": matches[fmt] == len(rows)}
            for fmt in FORMATS
        },
    }


def chen_round_trip(directory: Path, dates: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Write each standard Chen recording in the field's frame, grade it, and match the bands.

    Each recording is graded through ``grade_track_manifest``, as a user's file is. ``dates`` limits the trip to those standard recordings. The off-protocol recordings are never
    read, here or in the bands' reading.
    """
    import benchmark_bands as bb
    from wormbench import chemotaxis as ch
    from wormbench import grade as wg

    chen = refs.load_chen_tracks()
    standard = [
        date
        for date, protocol in zip(chen.recording_date, chen.recording_protocol, strict=True)
        if protocol == "standard" and (dates is None or date in dates)
    ]
    reference = bb.chemotaxis_recordings(chen, ch.pooled_statistics_v3, dates=standard)
    fragments = chen.fragments()
    metadata = ti.AssayMetadata(
        family=ti.CHEMOTAXIS,
        analysis_start_s=1.0,
        lawn=None,
        frame="field",
    )

    out: dict[str, Any] = {}
    for r, date in enumerate(chen.recording_date):
        if date not in standard:
            continue
        tracks = [
            ti.ImportedTrack(
                animal=f"fragment_{i}",
                t_s=first + np.arange(len(x), dtype=float),
                x_mm=x,
                y_mm=y,
            )
            for i, (rec, first, x, y) in enumerate(fragments)
            if rec == r
        ]
        expected = reference[date]
        entry: dict[str, Any] = {"fragments": len(tracks), "bands_reading": expected["statistics"]}
        for fmt in FORMATS:
            name = directory / f"chen_{date}.{fmt}"
            path = (
                te.write_csv(name, tracks, metadata)
                if fmt == "csv"
                else te.write_wcon(name, tracks, metadata)
            )
            manifest = directory / f"chen_{date}_{fmt}.txt"
            manifest.write_text(f"chemotaxis {path.name}\n")
            graded = wg.grade_track_manifest(manifest, "v4")
            statistics = {
                name: reading["value"] for name, reading in graded["families"]["chemotaxis"].items()
            }
            lower = graded["chemotaxis_presence"]["lower_bounds"]
            counts = graded["chemotaxis_import"]
            entry[fmt] = {
                "statistics": statistics,
                "presence_lower_bounds": lower,
                "present": counts["present"],
                "outside_window": counts["outside_window"],
                "outside_field": counts["outside_field"],
                "equal": statistics == expected["statistics"]
                and lower == expected["presence"]["lower_bounds"],
            }
        out[date] = entry
    return out


def native_chemotaxis(
    seeds: list[int],
    bands: dict[str, Any],
) -> tuple[list[list[Any]], list[list[Any]]]:
    """Return the constant-hazard negative's chemotaxis windows, unmeasured and as graded.

    The graded windows are ``benchmark_grade.simulate_v2``'s own; the unmeasured ones come from the
    same run, and are checked to measure to the graded ones.
    """
    from quantumnematode.benchmark import measurement as mm
    from quantumnematode.evaluation.odour_field import chen_field, chen_starts

    controller = bg.BatchedConstantHazards(bg.RUN_SPEED, bg.HAZARDS)
    _, measured = bg.simulate_v2(
        "mlp",
        lambda _path: bg.BatchedConstantHazards(bg.RUN_SPEED, bg.HAZARDS),
        seeds,
        bands,
        assays=("chemotaxis",),
    )
    if measured is None:
        msg = "simulate_v2 returned no chemotaxis population"
        raise RuntimeError(msg)
    path = bg.FORAGING / f"{bg.ARMS['mlp']}_assay_{bg.CHEMOTAXIS_PROTOCOL}.yml"
    field = chen_field()
    trajectories = bg.BatchedEvaluator(
        bg.load_simulation_config(str(path)),
        controller,
        seeds,
        odour_field=field,
        field_starts=chen_starts(seeds, field),
    ).run()
    first, stop = trajectories.assay["analysis_steps"]  # type: ignore[index]
    unmeasured = [trajectories.to_behaviour_steps(i, first, stop) for i in range(len(seeds))]
    model = mm.TrackerModel.from_dict(bands["measurement"]["chemotaxis"])
    again = [mm.measure(steps, seed, model) for steps, seed in zip(unmeasured, seeds, strict=True)]
    if _as_json(again) != _as_json(measured):
        msg = "the unmeasured windows do not measure to simulate_v2's own"
        raise RuntimeError(msg)
    return unmeasured, measured


def _as_json(animals: list[list[Any]]) -> list[list[str]]:
    """Return each step as JSON, so missing positions (NaN) compare equal."""
    import dataclasses

    return [[json.dumps(dataclasses.asdict(s)) for s in steps] for steps in animals]


def _positions(animals: list[list[Any]]) -> list[list[tuple[str, str, Any]]]:
    """Return each step's position and label, as text so missing positions compare equal."""
    return [[(repr(float(s.x)), repr(float(s.y)), s.primitive) for s in steps] for steps in animals]


def simulated_round_trip(directory: Path, seeds: list[int]) -> dict[str, Any]:
    """Grade the native simulation's chemotaxis windows as imported simulated tracks."""
    from wormbench import grade as wg
    from wormbench import measurement as wm
    from wormbench.odour_field import chen_field

    bands = bg.load_bands_v4()
    unmeasured, measured = native_chemotaxis(seeds, bands)
    field = chen_field()
    ox, oy = field.origin_mm
    native_local = [
        [(repr(float(s.x - ox)), repr(float(s.y - oy)), s.primitive) for s in steps]
        for steps in measured
    ]
    tracks = [
        ti.SimulatedTrack(
            track=ti.ImportedTrack(
                animal=f"animal_{seed}",
                t_s=np.arange(len(steps), dtype=float),
                x_mm=np.array([s.x for s in steps], dtype=float),
                y_mm=np.array([s.y for s in steps], dtype=float),
            ),
            primitives=tuple(str(s.primitive) for s in steps),
            seed=seed,
        )
        for seed, steps in zip(seeds, unmeasured, strict=True)
    ]
    metadata = ti.AssayMetadata(
        family=ti.CHEMOTAXIS,
        analysis_start_s=0.0,
        lawn=None,
        frame="plate",
    )
    native = json.dumps(bg._finite(wg.grade_populations_v4({}, measured, bands)), sort_keys=True)
    fragments = wg.chemotaxis_fragments(measured, field)
    out: dict[str, Any] = {
        "seeds": [seeds[0], seeds[-1]],
        "animals": len(seeds),
        "outside_field": wg.outside_field(
            [[_shifted(s, ox, oy) for s in steps] for steps in measured],
            field,
        ),
        "fragments": len(fragments),
    }
    for fmt in FORMATS:
        name = directory / f"simulated.{fmt}"
        path = (
            te.write_csv(name, tracks, metadata)
            if fmt == "csv"
            else te.write_wcon(name, tracks, metadata)
        )
        manifest = directory / f"simulated_{fmt}.txt"
        manifest.write_text(f"chemotaxis {path}\n")
        imported = wg.simulated_track_populations(
            manifest,
            wm.TrackerModel.from_dict(bands["measurement"]["lawn"]),
            chemotaxis_model=wm.TrackerModel.from_dict(bands["measurement"]["chemotaxis"]),
        )["chemotaxis"]
        graded = wg.grade_track_manifest(manifest, "v4", simulated=True)
        for key in ("source", "manifest", "bands", "chemotaxis_import"):
            graded.pop(key, None)
        out[fmt] = {
            "steps_equal": _positions(imported) == native_local,
            "grading_equal": json.dumps(graded, sort_keys=True) == native,
        }
    out["grading"] = json.loads(native)
    return out


def _shifted(step: Any, ox: float, oy: float) -> Any:  # noqa: ANN401 - a BehaviourStep
    import dataclasses

    return dataclasses.replace(step, x=step.x - ox, y=step.y - oy)


def refuse_held_out(tracks: refs.ScheerTracks, rows: np.ndarray) -> None:
    """Stop before anything is written if a row about to be exported is not on the band side."""
    held = [int(i) for i in rows if tracks.side[i] != refs.BANDS]
    if held:
        msg = f"rows {held[:5]} are held out; nothing is written"
        raise RuntimeError(msg)


def refuse_held_out_cohorts(cohorts: list[str]) -> None:
    """Stop if a Roberts cohort outside the detector's calibration split is selected."""
    outside = sorted(set(cohorts) - set(calibration_cohorts()))
    if outside:
        msg = f"cohorts {outside} are held out; nothing is written"
        raise RuntimeError(msg)


def main(argv: list[str] | None = None) -> int:
    """CLI: run both round trips and write the record."""
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--chemotaxis",
        action="store_true",
        help="run the chemotaxis family's round trips instead",
    )
    args = parser.parse_args(argv)
    if args.chemotaxis:
        return _main_chemotaxis(args.out or CHEMOTAXIS_OUT)
    args.out = args.out or OUT
    bands = bg.load_bands()
    clf = bg.classifier(bands)
    tracks = refs.load_scheer_tracks()
    arms = {family: bands["arms"][family]["arm"] for family in ("small_lawn", "uniform_lawn")}
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        record: dict[str, Any] = {
            "description": DESCRIPTION,
            "lawn": {
                family: lawn_round_trip(tracks, arm, family, clf, directory)
                for family, arm in arms.items()
            },
            "local_search": search_round_trip(directory),
        }
    passed = all(
        r[fmt]["tallies_equal"] and r[fmt]["statistics_equal"] and r[fmt]["kinematic_tallies_equal"]
        for r in record["lawn"].values()
        for fmt in FORMATS
    ) and all(record["local_search"][fmt]["equal"] for fmt in FORMATS)
    record["passes"] = passed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bg._finite(record), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passes": passed}, indent=2))
    return 0 if passed else 1


def _main_chemotaxis(out: Path) -> int:
    """Run the chemotaxis round trips and write their record."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        record: dict[str, Any] = {
            "description": "The chemotaxis family's import round trips.",
            "chen": chen_round_trip(directory),
            "simulated": simulated_round_trip(directory, CHEMOTAXIS_SEEDS),
        }
    simulated = record["simulated"]
    passed = (
        all(r[fmt]["equal"] for r in record["chen"].values() for fmt in FORMATS)
        and all(
            simulated[fmt]["steps_equal"] and simulated[fmt]["grading_equal"] for fmt in FORMATS
        )
        and simulated["outside_field"]["outside_field"] > 0
        and simulated["fragments"] > simulated["animals"]
    )
    record["passes"] = passed
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bg._finite(record), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passes": passed}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
