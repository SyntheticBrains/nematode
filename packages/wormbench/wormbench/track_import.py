"""Import worm tracks from outside this repository and cut them for the benchmark's grader.

Two formats are read:

- **CSV**, one row per sample, with columns ``animal``, ``t_s``, ``x``, ``y`` and an optional
  ``on_lawn`` (0/1), and a sidecar ``<file>.json`` holding the metadata;
- **WCON 1.0**'s core: ``units``, ``data`` (one record or a list; records sharing an ``id`` are
  merged in time order) and the metadata in a top-level ``@nematode_benchmark`` object, the form
  WCON gives custom fields. A skeleton per time is reduced to its middle point, since the grader
  reads the midbody; origin offsets (``ox``, ``oy``) are added; ``null`` is a missing sample.

The metadata name the ``family`` (``small_lawn``, ``uniform_lawn``, ``local_search`` or
``chemotaxis``), the ``analysis_start_s`` at which the family's window begins, the length ``units``
and, for a lawn family, the ``lawn``: ``{"centre": [x, y], "radius": r}``,
``{"centre": [x, y], "radii": [...]}`` at equally spaced angles from +x, or ``"uniform"``. Each
track is resampled to 1 s, its lawn membership marked by the column, the boundary or the uniform
well, and converted to the per-second steps the grader reads, cut to its family's window.

A chemotaxis file is placed in Chen et al. 2025's measured butanone field by its ``frame``:
``field``, the imaged field's own frame with its origin at the field's corner, or ``plate``, the
100 mm square plate with the field centred (:func:`wormbench.odour_field.chen_field`). Its
animals are stored in the field frame, a plate position less the field's origin, so the grader reads
either frame the same way. It has no lawn, and its window is the assay's
:data:`CHEMOTAXIS_SAMPLES` seconds from ``analysis_start_s``, which it must state. A real track
keeps its samples in the window and need not cover it, since a tracker loses worms and may give
each fragment its own id.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from wormbench import grading as g
from wormbench.records import BehaviourStep
from wormbench.references import boundary_distance

if TYPE_CHECKING:
    from pathlib import Path

LENGTH_MM: dict[str, float] = {
    "mm": 1.0,
    "millimetre": 1.0,
    "millimeter": 1.0,
    "um": 1e-3,
    "µm": 1e-3,
    "μm": 1e-3,
    "micron": 1e-3,
    "microns": 1e-3,
    "cm": 10.0,
    "m": 1000.0,
    "inch": 25.4,
    "in": 25.4,
}
PIXEL_UNITS = ("px", "pixels")
TIME_S: dict[str, float] = {
    "s": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "min": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}
# The chemotaxis assay's window: the 30 min a simulated worm spends in Chen's field, and the span
# of Chen's recordings.
CHEMOTAXIS_SAMPLES = 1800
CHEMOTAXIS = "chemotaxis"
FAMILY_SAMPLES = {
    "small_lawn": g.LAWN_SAMPLES,
    "uniform_lawn": g.LAWN_SAMPLES,
    "local_search": g.SEARCH_SAMPLES,
    CHEMOTAXIS: CHEMOTAXIS_SAMPLES,
}
# The lawn families, whose samples are marked on or off the lawn.
LAWN_FAMILIES = ("small_lawn", "uniform_lawn")
# A chemotaxis file's frame: Chen's imaged field, or the plate with the field centred.
FRAMES = ("field", "plate")
WCON_CORE = {"units", "data", "metadata"}
WCON_RECORD = {"id", "t", "x", "y", "ox", "oy", "cx", "cy", "head", "ventral", "px", "py", "ptail"}
MAX_GAP_S = 1.0
METADATA_KEY = "@nematode_benchmark"
# Times closer than this are the same instant; the on-lawn flag reads as on above HALF.
TIME_EPS = 1e-9
HALF = 0.5


@dataclass(frozen=True)
class Lawn:
    """A lawn boundary about ``centre``, or a uniform well when ``radii`` is None."""

    centre: tuple[float, float] = (0.0, 0.0)
    radii: tuple[float, ...] | None = None

    @property
    def uniform(self) -> bool:
        """Return whether the well has no boundary: every sample is on the lawn."""
        return self.radii is None


@dataclass(frozen=True)
class AssayMetadata:
    """What a set of tracks needs to be graded: its family, its window's start and its lawn.

    ``frame`` is a chemotaxis file's frame, ``field`` or ``plate``, and None for every other family.
    """

    family: str
    analysis_start_s: float
    lawn: Lawn | None
    frame: str | None = None


@dataclass(frozen=True)
class ImportedTrack:
    """One animal's samples: times in s, positions in mm, and an optional on-lawn flag."""

    animal: str
    t_s: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    on_lawn: np.ndarray | None = None


def _length_scale(units: str, mm_per_px: float | None, *, pixels_allowed: bool) -> float:
    """Return the factor that converts ``units`` to mm."""
    if units in PIXEL_UNITS and pixels_allowed:
        if mm_per_px is None or not mm_per_px > 0:
            msg = f"units {units!r} need a positive mm_per_px"
            raise ValueError(msg)
        return float(mm_per_px)
    if units not in LENGTH_MM:
        msg = f"unknown length unit {units!r}; expected one of {sorted(LENGTH_MM)}"
        raise ValueError(msg)
    return LENGTH_MM[units]


def parse_metadata(raw: dict[str, Any]) -> AssayMetadata:
    """Return the assay metadata from a sidecar or a WCON ``@nematode_benchmark`` object."""
    family = raw.get("family")
    if family not in FAMILY_SAMPLES:
        msg = f"family {family!r}; expected one of {sorted(FAMILY_SAMPLES)}"
        raise ValueError(msg)
    if family == CHEMOTAXIS:
        return _chemotaxis_metadata(raw)
    start = float(raw.get("analysis_start_s", 0.0))
    lawn_raw = raw.get("lawn")
    if family == "local_search":
        lawn = None
    elif lawn_raw == "uniform" or family == "uniform_lawn":
        lawn = Lawn()
    elif isinstance(lawn_raw, dict):
        centre = tuple(float(v) for v in lawn_raw.get("centre", (0.0, 0.0)))
        if "radius" in lawn_raw:
            radii = (float(lawn_raw["radius"]),) * 2
        elif "radii" in lawn_raw:
            radii = tuple(float(v) for v in lawn_raw["radii"])
        else:
            msg = "a lawn needs a radius or radii"
            raise ValueError(msg)
        lawn = Lawn(centre=(centre[0], centre[1]), radii=radii)
    else:
        lawn = None
    return AssayMetadata(family=family, analysis_start_s=start, lawn=lawn)


def _chemotaxis_metadata(raw: dict[str, Any]) -> AssayMetadata:
    """Return a chemotaxis file's metadata: its frame and window start, both stated, and no lawn."""
    frame = raw.get("frame")
    if frame not in FRAMES:
        msg = (
            "a chemotaxis file needs a frame, 'field' (Chen's imaged field) or 'plate' (the "
            f"100 mm plate with the field centred), not {frame!r}"
        )
        raise ValueError(msg)
    if "lawn" in raw:
        msg = "a chemotaxis file is off food in Chen's field: its metadata hold no lawn"
        raise ValueError(msg)
    if "analysis_start_s" not in raw:
        msg = "a chemotaxis file needs analysis_start_s, the second its 1,800-s window begins"
        raise ValueError(msg)
    try:
        start = float(raw["analysis_start_s"])
    except (TypeError, ValueError) as error:
        msg = f"analysis_start_s must be a number of seconds, not {raw['analysis_start_s']!r}"
        raise ValueError(msg) from error
    if not math.isfinite(start):
        msg = "analysis_start_s must be finite"
        raise ValueError(msg)
    return AssayMetadata(family=CHEMOTAXIS, analysis_start_s=start, lawn=None, frame=frame)


def _scale_lawn(lawn: Lawn | None, scale: float) -> Lawn | None:
    if lawn is None or lawn.uniform:
        return lawn
    assert lawn.radii is not None  # noqa: S101 - a non-uniform lawn has radii
    return Lawn(
        centre=(lawn.centre[0] * scale, lawn.centre[1] * scale),
        radii=tuple(r * scale for r in lawn.radii),
    )


def read_csv(path: Path) -> tuple[list[ImportedTrack], AssayMetadata]:
    """Read a CSV of samples and its sidecar ``<file>.json``; return the tracks in mm and s."""
    sidecar = json.loads(path.with_name(path.name + ".json").read_text())
    scale = _length_scale(
        str(sidecar.get("units", "mm")),
        sidecar.get("mm_per_px"),
        pixels_allowed=True,
    )
    metadata = parse_metadata(sidecar)
    metadata = dataclasses.replace(metadata, lawn=_scale_lawn(metadata.lawn, scale))
    rows: dict[str, list[tuple[float, float, float, float | None]]] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = {"animal", "t_s", "x", "y"} - fields
        if missing:
            msg = f"{path} lacks columns {sorted(missing)}"
            raise ValueError(msg)
        has_lawn = "on_lawn" in fields
        for row in reader:
            rows.setdefault(row["animal"], []).append(
                (
                    float(row["t_s"]),
                    _number(row["x"]),
                    _number(row["y"]),
                    float(row["on_lawn"]) if has_lawn and row["on_lawn"] != "" else None,
                ),
            )
    tracks = []
    for animal, samples in rows.items():
        samples.sort(key=lambda s: s[0])
        t, x, y, on = zip(*samples, strict=True)
        tracks.append(
            ImportedTrack(
                animal=animal,
                t_s=np.asarray(t, dtype=float),
                x_mm=np.asarray(x, dtype=float) * scale,
                y_mm=np.asarray(y, dtype=float) * scale,
                on_lawn=np.asarray([math.nan if v is None else v for v in on], dtype=float)
                if has_lawn
                else None,
            ),
        )
    return tracks, metadata


def _number(text: str) -> float:
    return math.nan if text.strip().lower() in ("", "nan", "null") else float(text)


def _midpoint(value: Any) -> float:  # noqa: ANN401 - a WCON coordinate: a number, list or null
    """Return a time's coordinate: the value itself, or a skeleton's middle point by index."""
    if value is None:
        return math.nan
    if isinstance(value, list):
        if not value:
            return math.nan
        middle = value[len(value) // 2]
        return math.nan if middle is None else float(middle)
    return float(value)


def read_wcon(path: Path) -> tuple[list[ImportedTrack], AssayMetadata]:
    """Read WCON 1.0's core and the ``@nematode_benchmark`` metadata; return tracks in mm and s."""
    document = json.loads(path.read_text())
    extra = {k for k in document if k not in WCON_CORE and not k.startswith("@")}
    if extra:
        msg = f"{path}: WCON keys outside the core are not read: {sorted(extra)}"
        raise ValueError(msg)
    if METADATA_KEY not in document:
        msg = f"{path} has no {METADATA_KEY} object"
        raise ValueError(msg)
    units = document["units"]
    t_scale = TIME_S.get(str(units.get("t", "s")))
    if t_scale is None:
        msg = f"unknown time unit {units.get('t')!r}; expected one of {sorted(TIME_S)}"
        raise ValueError(msg)
    x_scale = _length_scale(str(units.get("x", "mm")), None, pixels_allowed=False)
    y_scale = _length_scale(str(units.get("y", "mm")), None, pixels_allowed=False)
    metadata = parse_metadata(document[METADATA_KEY])
    metadata = dataclasses.replace(metadata, lawn=_scale_lawn(metadata.lawn, x_scale))
    records = document["data"] if isinstance(document["data"], list) else [document["data"]]
    merged: dict[str, dict[float, tuple[float, float]]] = {}
    for record in records:
        unknown = {k for k in record if k not in WCON_RECORD and not k.startswith("@")}
        if unknown:
            msg = f"{path}: data fields outside the core are not read: {sorted(unknown)}"
            raise ValueError(msg)
        # With a list of times, x and y hold one coordinate (a number or a skeleton) per time; with
        # a single time, the record's coordinate is that time's.
        timed = isinstance(record["t"], list)
        t = record["t"] if timed else [record["t"]]
        x = record["x"] if timed and isinstance(record["x"], list) else [record["x"]]
        y = record["y"] if timed and isinstance(record["y"], list) else [record["y"]]
        ox = record.get("ox", [0.0] * len(t))
        oy = record.get("oy", [0.0] * len(t))
        ox = ox if isinstance(ox, list) else [ox] * len(t)
        oy = oy if isinstance(oy, list) else [oy] * len(t)
        samples = merged.setdefault(str(record["id"]), {})
        for ti, xi, yi, oxi, oyi in zip(t, x, y, ox, oy, strict=True):
            samples[float(ti) * t_scale] = (
                (_midpoint(xi) + float(oxi or 0.0)) * x_scale,
                (_midpoint(yi) + float(oyi or 0.0)) * y_scale,
            )
    tracks = []
    for animal, samples in merged.items():
        times = sorted(samples)
        tracks.append(
            ImportedTrack(
                animal=animal,
                t_s=np.asarray(times, dtype=float),
                x_mm=np.asarray([samples[t][0] for t in times], dtype=float),
                y_mm=np.asarray([samples[t][1] for t in times], dtype=float),
            ),
        )
    return tracks, metadata


def read_tracks(path: Path) -> tuple[list[ImportedTrack], AssayMetadata]:
    """Read a CSV (with its sidecar) or a WCON file, by its suffix."""
    if path.suffix.lower() == ".csv":
        return read_csv(path)
    return read_wcon(path)


def resample_1s(track: ImportedTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Put a track on 1-s steps from its first sample.

    Positions are interpolated linearly where the neighbouring samples lie at most 1 s apart, and
    are NaN otherwise, so the grader's missing-sample rule excludes any window touching a gap. The
    on-lawn flag takes the nearest sample's. A track already at 1 s passes through unchanged.
    """
    t = np.asarray(track.t_s, dtype=float)
    steps = np.arange(math.floor(t[-1] - t[0] + TIME_EPS) + 1, dtype=float)
    return _resample_at(track, steps)


def _resample_at(
    track: ImportedTrack,
    steps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return :func:`resample_1s`'s values at the given whole seconds from the first sample.

    Each value depends only on its own second and the samples either side of it, so a subset of
    seconds gives exactly the values the whole grid gives there.
    """
    t = np.asarray(track.t_s, dtype=float)
    grid = t[0] + steps
    right = np.minimum(np.searchsorted(t, grid - TIME_EPS, side="left"), len(t) - 1)
    exact = np.abs(t[right] - grid) <= TIME_EPS
    left = np.maximum(right - 1, 0)
    span = t[right] - t[left]
    weight = np.where(span > 0, (grid - t[left]) / np.where(span > 0, span, 1.0), 0.0)
    gap = ~exact & (span > MAX_GAP_S + TIME_EPS)

    def interpolate(values: np.ndarray) -> np.ndarray:
        out = values[left] + weight * (values[right] - values[left])
        out = np.where(exact, values[right], out)
        out[gap] = np.nan
        return out

    x = interpolate(np.asarray(track.x_mm, dtype=float))
    y = interpolate(np.asarray(track.y_mm, dtype=float))
    on = None
    if track.on_lawn is not None:
        flags = np.asarray(track.on_lawn, dtype=float)
        on = np.where(exact | (weight >= HALF), flags[right], flags[left])
        on[gap] = np.nan
    return x, y, on


def lawn_membership(
    x: np.ndarray,
    y: np.ndarray,
    on_column: np.ndarray | None,
    lawn: Lawn | None,
) -> np.ndarray:
    """Return which 1-s samples are on the lawn: by the column, the boundary, or a uniform well.

    A boundary marks a sample on the lawn when its signed distance inside the boundary, about the
    lawn's centre, is positive: the rule the vendored Scheer tracks are cut by.
    """
    if on_column is not None:
        return np.nan_to_num(on_column, nan=0.0) > HALF
    if lawn is None:
        msg = "lawn membership needs an on_lawn column or a lawn in the metadata"
        raise ValueError(msg)
    if lawn.uniform:
        return np.ones(len(x), dtype=bool)
    assert lawn.radii is not None  # noqa: S101 - a non-uniform lawn has radii
    with np.errstate(invalid="ignore"):
        inside = boundary_distance(
            np.asarray(x) - lawn.centre[0],
            np.asarray(y) - lawn.centre[1],
            np.asarray(lawn.radii, dtype=float),
        )
        return inside > 0


def to_steps(x: np.ndarray, y: np.ndarray, on_lawn: np.ndarray | None) -> list[BehaviourStep]:
    """Return one step per second carrying position and lawn membership; the rest is unread."""
    on = np.zeros(len(x), dtype=bool) if on_lawn is None else np.asarray(on_lawn, dtype=bool)
    return [
        BehaviourStep(
            step=i,
            x=float(x[i]),
            y=float(y[i]),
            heading_rad=0.0,
            concentration=0.0,
            dc_dt=0.0,
            grad_dir=0.0,
            grad_strength=0.0,
            on_lawn=bool(on[i]),
        )
        for i in range(len(x))
    ]


@dataclass(frozen=True)
class WindowCounts:
    """A chemotaxis file's present samples: inside its window, and outside it (not graded)."""

    in_window: int = 0
    outside_window: int = 0

    def __add__(self, other: WindowCounts) -> WindowCounts:
        """Return the two files' counts summed."""
        return WindowCounts(
            self.in_window + other.in_window,
            self.outside_window + other.outside_window,
        )


def field_origin() -> tuple[float, float]:
    """Return the measured field's origin on Chen's plate, in mm, as the native grading uses it."""
    from wormbench.odour_field import chen_field

    return chen_field().origin_mm


def _file_origin(frame: str | None) -> tuple[float, float] | None:
    """Return the origin a file's positions lose, read once per file; None in the field frame."""
    return None if frame == "field" else field_origin()


def _to_field_frame(
    x: np.ndarray,
    y: np.ndarray,
    origin: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return positions in the field frame: a plate position less the field's origin."""
    if origin is None:
        return x, y
    return x - origin[0], y - origin[1]


def _window_mask(t: np.ndarray, start: float) -> np.ndarray:
    """Return which 1-s samples fall in the chemotaxis window ``[start, start + 1800)``."""
    relative = t - start
    return (relative > -TIME_EPS) & (relative < CHEMOTAXIS_SAMPLES - TIME_EPS)


def import_chemotaxis(path: Path) -> tuple[list[list[BehaviourStep]], WindowCounts]:
    """Return a real chemotaxis file's animals in the field frame, and its window counts.

    Each animal keeps its 1-s samples in the window, from its first to its last; it need not
    start at the window or cover it.

    Raises
    ------
    ValueError
        If the file is not a chemotaxis file, an animal carries a lawn flag, or an animal has no
        present sample in the window.
    """
    tracks, metadata = read_tracks(path)
    if metadata.family != CHEMOTAXIS:
        msg = f"{path} declares family {metadata.family!r}, not {CHEMOTAXIS!r}"
        raise ValueError(msg)
    return _chemotaxis_animals(tracks, metadata)


def _chemotaxis_animals(
    tracks: list[ImportedTrack],
    metadata: AssayMetadata,
) -> tuple[list[list[BehaviourStep]], WindowCounts]:
    """Return a chemotaxis file's windowed animals in the field frame, and its window counts."""
    origin = _file_origin(metadata.frame)
    animals, counts = [], WindowCounts()
    for track in tracks:
        if track.on_lawn is not None:
            msg = f"{track.animal}: a chemotaxis track is off food and carries no on_lawn flag"
            raise ValueError(msg)
        window = _window_steps(track, metadata.analysis_start_s)
        x, y, _ = _resample_at(track, window)
        inside = int((np.isfinite(x) & np.isfinite(y)).sum())
        if inside == 0:
            msg = (
                f"{track.animal}: no sample in the chemotaxis window, "
                f"{metadata.analysis_start_s:g} s to {metadata.analysis_start_s + 1800:g} s"
            )
            raise ValueError(msg)
        counts += WindowCounts(inside, _present_outside(track, metadata.analysis_start_s))
        fx, fy = _to_field_frame(x, y, origin)
        animals.append(to_steps(fx, fy, None))
    return animals, counts


def _last_step(track: ImportedTrack) -> int:
    t = np.asarray(track.t_s, dtype=float)
    return math.floor(t[-1] - t[0] + TIME_EPS)


def _window_steps(track: ImportedTrack, start: float) -> np.ndarray:
    """Return the track's whole seconds, from its first sample, that fall in the window.

    Only the seconds around the window are considered, so a track whose clock runs far beyond it
    costs no more than the window.
    """
    first = float(track.t_s[0])
    low = max(0, math.floor(start - first) - 1)
    high = min(_last_step(track), math.ceil(start + CHEMOTAXIS_SAMPLES - first) + 1)
    steps = np.arange(low, high + 1, dtype=float)
    return steps[_window_mask(first + steps, start)]


def _present_outside(track: ImportedTrack, start: float) -> int:
    """Return how many of the track's resampled seconds are present and outside the window.

    A present second has a sample within 1 s of it, so only the seconds next to a sample are read.
    """
    t = np.asarray(track.t_s, dtype=float)
    base = np.floor(t - t[0])
    near = np.unique(np.concatenate([base - 1, base, base + 1, base + 2]))
    steps = near[(near >= 0) & (near <= _last_step(track))]
    x, y, _ = _resample_at(track, steps)
    present = np.isfinite(x) & np.isfinite(y)
    return int((present & ~_window_mask(t[0] + steps, start)).sum())


def import_population(path: Path) -> tuple[str, list[list[BehaviourStep]]]:
    """Return a file's family and its animals' steps, each cut to the family's window.

    A chemotaxis file's animals are in the field frame (:func:`import_chemotaxis`).

    Raises
    ------
    ValueError
        If an animal's track starts after the window, or is shorter than the window; for
        chemotaxis, if an animal has no sample in the window.
    """
    tracks, metadata = read_tracks(path)
    if metadata.family == CHEMOTAXIS:
        return CHEMOTAXIS, _chemotaxis_animals(tracks, metadata)[0]
    samples = FAMILY_SAMPLES[metadata.family]
    animals = []
    for track in tracks:
        x, y, on_column = resample_1s(track)
        offset = metadata.analysis_start_s - float(track.t_s[0])
        if offset < -TIME_EPS:
            msg = f"{track.animal}: its track starts after the analysis window"
            raise ValueError(msg)
        start = round(offset)
        if metadata.family == "local_search":
            lawn = np.zeros(len(x), dtype=bool)
        else:
            lawn = lawn_membership(x, y, on_column, metadata.lawn)
        steps = to_steps(x, y, lawn)
        animals.append(g.analysis_steps(steps, (start, len(steps)), samples))
    return metadata.family, animals


# ---------------------------------------------------------------------------------------------
# Simulated tracks: measured before they are graded
# ---------------------------------------------------------------------------------------------

PRIMITIVE_LABELS = ("run", "reversal", "omega", "delta")
# The families recorded on Scheer & Bargmann's rig, whose tracker the lawn model measures.
MEASURED_FAMILIES = ("small_lawn", "uniform_lawn")


@dataclass(frozen=True)
class SimulatedTrack:
    """One simulated animal at 1 s: its track, each second's primitive, and its noise seed."""

    track: ImportedTrack
    primitives: tuple[str, ...]
    seed: int | None


def _primitive_labels(animal: str, labels: list[Any]) -> tuple[str, ...]:
    unknown = sorted({str(v) for v in labels} - set(PRIMITIVE_LABELS))
    if unknown:
        msg = f"{animal}: unknown primitive labels {unknown}; expected one of {PRIMITIVE_LABELS}"
        raise ValueError(msg)
    return tuple(str(v) for v in labels)


def _require_one_second(track: ImportedTrack) -> None:
    t = np.asarray(track.t_s, dtype=float)
    if len(t) > 1 and not np.allclose(np.diff(t), 1.0, rtol=0.0, atol=TIME_EPS):
        msg = f"{track.animal}: a simulated track is sampled every 1 s; labels do not interpolate"
        raise ValueError(msg)


def read_simulated_csv(path: Path) -> tuple[list[SimulatedTrack], AssayMetadata]:
    """Read a simulated CSV: the tracks as :func:`read_csv` reads them, with labels and seeds.

    Each row also carries ``primitive`` (``run``, ``reversal``, ``omega`` or ``delta``) and
    ``seed``, an integer constant within an animal, or empty for an animal that is never measured.
    """
    tracks, metadata = read_csv(path)
    labels: dict[str, list[tuple[float, str]]] = {}
    seeds: dict[str, set[str]] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = {"primitive", "seed"} - fields
        if missing:
            msg = f"{path}: a simulated track needs columns {sorted(missing)}"
            raise ValueError(msg)
        for row in reader:
            labels.setdefault(row["animal"], []).append((float(row["t_s"]), row["primitive"]))
            seeds.setdefault(row["animal"], set()).add(row["seed"].strip())
    out = []
    for track in tracks:
        _require_one_second(track)
        animal_seeds = seeds[track.animal] - {""}
        if len(animal_seeds) > 1:
            msg = f"{track.animal}: needs one seed, found {sorted(animal_seeds)}"
            raise ValueError(msg)
        ordered = [label for _, label in sorted(labels[track.animal], key=lambda s: s[0])]
        out.append(
            SimulatedTrack(
                track=track,
                primitives=_primitive_labels(track.animal, ordered),
                seed=int(next(iter(animal_seeds))) if animal_seeds else None,
            ),
        )
    return out, metadata


def _wcon_seed(animal: str, value: object) -> int | None:
    """Return a WCON record's ``@seed`` as an integer, as the CSV route parses its column.

    An integer, or a string of one, is a seed; anything else, a fraction among them, is refused.
    """
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    msg = f"{animal}: @seed must be an integer, not {value!r}"
    raise ValueError(msg)


def read_simulated_wcon(path: Path) -> tuple[list[SimulatedTrack], AssayMetadata]:
    """Read a simulated WCON file: each record carries ``@primitive`` per time, and ``@seed``.

    ``@seed`` may be absent for an animal that is never measured. Records merged under one ``id``
    must carry the same ``@seed``.
    """
    tracks, metadata = read_wcon(path)
    document = json.loads(path.read_text())
    records = document["data"] if isinstance(document["data"], list) else [document["data"]]
    labels: dict[str, dict[float, str]] = {}
    seeds: dict[str, set[int | None]] = {}
    for record in records:
        animal = str(record["id"])
        timed = isinstance(record["t"], list)
        t = record["t"] if timed else [record["t"]]
        raw = record.get("@primitive")
        if raw is None:
            msg = f"{path}: record {animal} needs @primitive for a simulated track"
            raise ValueError(msg)
        primitive = raw if isinstance(raw, list) else [raw]
        for ti, label in zip(t, primitive, strict=True):
            labels.setdefault(animal, {})[float(ti)] = label
        seeds.setdefault(animal, set()).add(_wcon_seed(animal, record.get("@seed")))
    out = []
    for track in tracks:
        _require_one_second(track)
        animal_seeds = seeds[track.animal]
        if len(animal_seeds) > 1:
            found = sorted(map(str, animal_seeds))
            msg = f"{track.animal}: records merged under one id carry different seeds {found}"
            raise ValueError(msg)
        times = sorted(labels[track.animal])
        out.append(
            SimulatedTrack(
                track=track,
                primitives=_primitive_labels(
                    track.animal,
                    [labels[track.animal][t] for t in times],
                ),
                seed=next(iter(animal_seeds)),
            ),
        )
    return out, metadata


def read_simulated(path: Path) -> tuple[list[SimulatedTrack], AssayMetadata]:
    """Read a simulated CSV (with its sidecar) or WCON file, by its suffix."""
    if path.suffix.lower() == ".csv":
        return read_simulated_csv(path)
    return read_simulated_wcon(path)


def _simulated_window(simulated: SimulatedTrack, start: float) -> tuple[int, int]:
    """Return where a simulated chemotaxis track's window starts, and its seed; or refuse it."""
    track = simulated.track
    if track.on_lawn is not None:
        msg = f"{track.animal}: a chemotaxis track is off food and carries no on_lawn flag"
        raise ValueError(msg)
    offset = start - float(track.t_s[0])
    first = round(offset)
    if offset < -TIME_EPS:
        msg = f"{track.animal}: a simulated track starts {-offset:g} s after its window"
        raise ValueError(msg)
    if abs(offset - first) > TIME_EPS:
        msg = f"{track.animal}: a simulated window must start on one of the track's own seconds"
        raise ValueError(msg)
    if len(track.t_s) - first < CHEMOTAXIS_SAMPLES:
        msg = f"{track.animal}: a simulated track does not cover its {CHEMOTAXIS_SAMPLES}-s window"
        raise ValueError(msg)
    if simulated.seed is None:
        msg = f"{track.animal}: a measured family's simulated track needs a seed"
        raise ValueError(msg)
    return first, simulated.seed


def import_simulated_chemotaxis(
    path: Path,
    model: Any,  # noqa: ANN401 - a measurement.TrackerModel
) -> tuple[list[tuple[int | None, list[BehaviourStep]]], WindowCounts]:
    """Return a simulated chemotaxis file's seeds and measured windows, and its window counts.

    As the project measures its simulated chemotaxis: each animal's window is cut, measured on
    Chen's rig with the animal's own seed, and only then moved into the field frame.

    Raises
    ------
    ValueError
        If ``model`` is not on Chen's rig's stream, an animal carries a lawn flag, does not cover
        the window at 1 s from a whole second, or has no seed.
    """
    from wormbench import measurement as mm

    if model.stream_key != mm.CHEMOTAXIS_STREAM:
        msg = (
            f"simulated chemotaxis is measured on Chen's rig, stream {mm.CHEMOTAXIS_STREAM}; "
            f"this tracker model draws on stream {model.stream_key}"
        )
        raise ValueError(msg)
    tracks, metadata = read_simulated(path)
    if metadata.family != CHEMOTAXIS:
        msg = f"{path} declares family {metadata.family!r}, not {CHEMOTAXIS!r}"
        raise ValueError(msg)
    origin = _file_origin(metadata.frame)
    animals, counts = [], WindowCounts()
    for simulated in tracks:
        track = simulated.track
        first, seed = _simulated_window(simulated, metadata.analysis_start_s)
        span = slice(first, first + CHEMOTAXIS_SAMPLES)
        x, y = np.asarray(track.x_mm, dtype=float), np.asarray(track.y_mm, dtype=float)
        present = np.isfinite(x) & np.isfinite(y)
        inside = int(present[span].sum())
        counts += WindowCounts(inside, int(present.sum()) - inside)
        steps = to_steps(x[span], y[span], None)
        for step, label in zip(steps, simulated.primitives[span], strict=True):
            step.primitive = label
        steps = mm.measure(steps, seed, model)
        if origin is not None:
            for step in steps:
                step.x, step.y = step.x - origin[0], step.y - origin[1]
        animals.append((seed, steps))
    return animals, counts


def import_simulated_population(
    path: Path,
    model: Any,  # noqa: ANN401 - a measurement.TrackerModel
    *,
    chemotaxis_model: Any = None,  # noqa: ANN401 - a measurement.TrackerModel
) -> tuple[str, list[tuple[int | None, list[BehaviourStep]]]]:
    """Return a simulated file's family and each animal's seed and measured, windowed steps.

    As the project grades its own simulated tracks: lawn membership from the exact positions, then
    the whole track measured on its own seed (on Scheer's rig only, ``model``), then the family's
    window. Local search is never measured. A chemotaxis file's windows are measured on
    ``chemotaxis_model``, Chen's rig, which it needs (:func:`import_simulated_chemotaxis`).
    """
    from wormbench import measurement as mm

    tracks, metadata = read_simulated(path)
    if metadata.family == CHEMOTAXIS:
        if chemotaxis_model is None:
            msg = f"{path}: simulated chemotaxis is measured on Chen's rig: pass its model"
            raise ValueError(msg)
        return CHEMOTAXIS, import_simulated_chemotaxis(path, chemotaxis_model)[0]
    samples = FAMILY_SAMPLES[metadata.family]
    measured = metadata.family in MEASURED_FAMILIES
    animals = []
    for simulated in tracks:
        track = simulated.track
        x, y, on_column = track.x_mm, track.y_mm, track.on_lawn
        offset = metadata.analysis_start_s - float(track.t_s[0])
        if offset < -TIME_EPS:
            msg = f"{track.animal}: its track starts after the analysis window"
            raise ValueError(msg)
        if metadata.family == "local_search":
            lawn = np.zeros(len(x), dtype=bool)
        else:
            lawn = lawn_membership(x, y, on_column, metadata.lawn)
        steps = to_steps(x, y, lawn)
        for step, label in zip(steps, simulated.primitives, strict=True):
            step.primitive = label
        if measured:
            if simulated.seed is None:
                msg = f"{track.animal}: a measured family's simulated track needs a seed"
                raise ValueError(msg)
            steps = mm.measure(steps, simulated.seed, model)
        window = g.analysis_steps(steps, (round(offset), len(steps)), samples)
        animals.append((simulated.seed, window))
    return metadata.family, animals
