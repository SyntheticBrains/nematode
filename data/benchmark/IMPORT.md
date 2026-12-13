# Grading external tracks

The benchmark grades any worm track that can be put on a 1-s grid, from a lab's tracker or from another simulator. The tracks go through the same windows, classifier, statistics and bands as the project's own references and simulations (`wormbench.track_import`). Grading imported tracks runs no simulation.

The grader is the standalone package `wormbench` (`packages/wormbench/`: Python 3.10 or later, numpy and scipy only). Its README gives the contract an outside user needs. In this repository both routes call the same function and give the same grading:

```bash
uv run wormbench grade --manifest <manifest.txt> --out <grade.json> [--bands v4] [--simulated]
uv run python scripts/analysis/benchmark_grade.py tracks --manifest <manifest.txt> --out <grade.json>
```

The command adds a `wormbench` block naming the package version and the bands' SHA-256, and Chen's tracks' SHA-256 when it grades a chemotaxis file. It reads a manifest's relative entries against the manifest's directory; the script reads them against the repository root.

Each manifest line is `<family> <file>`. A file is a CSV with its metadata sidecar, or a WCON file. Each animal in a file is one member of the family's population, and the population is graded at its own size.

`wormbench wcon --tracks <tracks.csv> --out <tracks.wcon> [--simulated]` writes a CSV's tracks as WCON with the package's writers (`wormbench.track_export`), and refuses the file unless it reads back unchanged. A lawn family's track whose membership comes from an `on_lawn` column is refused, since WCON's core carries no such flag.

## The benchmark's versions

`benchmark_grade.py --bands v1|v2|v3|v4` picks the rule. v1 (`bands.json`) and v2 (`bands_v2.json`) are frozen for every verdict read on them. v3 (`bands_v3.json`) is frozen too. The default is the newest version whose controls find it VALID: v4 (`bands_v4.json`) since 2026-11-05 (`docs/experiments/logbooks/supporting/124-benchmark-v4/controls_v4.json`).

**What v4 adds for imported tracks:**

- **The activity family**, read on the small-lawn animals from positions alone, over each animal's on-lawn seconds (both samples present and on the lawn):

  - the pause share: 1-s displacements shorter than 0.02 mm;
  - the direction-flip fraction: pairs of 1-s displacements, both at least 0.03 mm, turning more than 135°;
  - the onset rate: reversal onsets per on-lawn minute at the 0.03 mm floor, graded because v4's reachability oracle reached it.

  An imported small-lawn track is tallied the way a real one is, and the round trip is exact (`round_trip.json` in v4's supporting directory).

- **The bar:** z\* over v4's 24 statistics (3.0781).

**What v3 changes for imported tracks:**

- **Local search** is graded on γ and the **log** of the early/late ratio, in place of the linear ratio. Its presence test is unchanged.
- **The bar:** z\* over v3's 21 statistics (3.0381).
- **Chemotaxis's two new statistics** (the onset rate and the direction-flip fraction) sit in the chemotaxis family, which imported tracks reach from v2 (see [The chemotaxis family](#the-chemotaxis-family); until 2026-12-13 it could not be imported).
- **The reversal share** that v3 reports beside a grade needs primitive labels, so imported real tracks report none. Simulated files graded with `--simulated` carry the labels and report it.

**What v2 adds for imported tracks:**

- **The kinematics family**, read on the small-lawn animals:

  - the median and 90th-percentile 10-s window speed in dwelling and in roaming windows;
  - roaming-bout survival at 5 min;
  - the on-lawn reversal rate, read at a 0.03 mm step floor and reported beside the grade, not graded.

  The round trip is exact for these too (`docs/experiments/logbooks/supporting/115-benchmark-v2/import_roundtrip_v2.json`).

- **The bar:** z\* over v2's 19 statistics (3.0078).

**What v2 does not do for imported tracks:**

- **Imported real tracks are never passed through a measurement model.** v2 adds the real tracker's noise and losses to *simulated* tracks only, so they are read the way real tracks are. An imported track is taken as measured unless it is declared simulated: `wormbench grade --simulated` measures each animal on Scheer's rig exactly as the project measures its own captures. Scheer's rig means the small-lawn and uniform-well families. Every simulated file carries each second's primitive (`run`, `reversal`, `omega` or `delta`), as a `primitive` CSV column or a WCON record's `@primitive`. An animal on Scheer's rig also needs one seed, as a `seed` column or `@seed`. A chemotaxis animal is measured on Chen's rig (see [The chemotaxis family](#the-chemotaxis-family)) and needs a seed too. Local-search animals are never measured, so their seed may be left empty or omitted. A seed used twice within a family is refused, and so is `--simulated` on v1. One animal's assays in different families may share its seed, as the project measures every assay of an animal on that animal's seed (until 2026-12-13, a seed used twice anywhere in the manifest was refused).
- **D needs every family of its version.** A manifest without a chemotaxis line is graded on the families it has, and its D is not defined. D_fit is defined only when every family it covers is present: on v4, the small lawn, the uniform well, kinematics and activity. So a population with only small-lawn animals, such as the package's example, has no D_fit either. (Until 2026-12-13 the chemotaxis family could not be imported, so no imported population had a D.)

**Declared non-goals** of v2:

- **Not graded:**
  - the omega rate;
  - the on-lawn reversal rate (no open-loop point worm reaches it through the tracker);
  - local search's rise after removal (a handling artefact).
- **Not modelled:**
  - the tracker's noise while the worm moves (the noise is the real tracker's readings of a still worm);
  - López-Cruz's tracker (local search's simulated tracks stay exact).

## The chemotaxis family

From v2, a manifest's `chemotaxis` line is graded on Chen et al. 2025's naive N2 butanone assay through the same statistics, presence test and bands as the native paths: the drift up the gradient, the log quintile ratio and the weathervane slope, and on v3 and v4 the onset rate and the direction-flip fraction too. Chemotaxis passes only where it is present (drift and the log ratio above 0 at their lower bounds). v1 has no chemotaxis bands and refuses the family.

The grading reads Chen's measured field from `benchmark/chen2025_tracks.npz`. The package does not ship that file: fetch it with `wormbench data fetch` (in this repository it is vendored). A manifest without a chemotaxis line never reads it.

**The frame.** A chemotaxis file must state its `frame`. There is no default, since a wrong frame shifts every position by about 13 mm and changes the statistics without failing anything.

- `field`: Chen's imaged field, with its origin at the field's corner. x runs across 90.112 mm and y across 75.068 mm: 600 × 500 grid points 0.15044 mm apart. Chen's own recordings are in this frame.
- `plate`: the 100 mm square plate with the field centred, as `wormbench.odour_field.chen_field()` places it. The field's corner is at about (4.944, 12.466) mm. A simulation of the assay runs in this frame.

The importer moves a plate position into the field frame by subtracting the field's origin, the subtraction the native grading performs, and keeps a field position as given. A sample outside the field is treated as missing, as a real worm's track ends where it leaves the imaged field. The grading reports, under `chemotaxis_import`, the unit of `n`, the present samples in the graded windows and how many of them lay outside the field, and how many present samples fell outside the window (counted before a simulated window is measured, so not among the present samples).

A track recorded on another plate or with another odour belongs to a different assay. The importer cannot detect one, so only tracks recorded on Chen's assay and placed in one of its frames are graded meaningfully.

**The window** is the 1,800 s from `analysis_start_s`, which a chemotaxis file must state. A real track keeps its 1-s samples in the window and need not start at it or cover it, since trackers lose worms. A track with no sample in the window is refused, naming the animal. Chen's recordings run from t = 1 s, so their window starts at 1.

**Units.** Each animal id is one unit of the presence test, and `n` counts ids. A tracker that joins fragments into animals gives one id per animal. One that cannot gives one id per fragment, as Chen's recordings are read. An id whose present stretches are all shorter than 3 samples contributes no samples and stays an empty unit, as a native simulated animal does.

**One recording per population.** The bands are a prediction interval for one recording. Pooling several recordings into one population averages their spread away and grades the mean against a single-recording band, and the presence test then ignores their clustering. Both make the grade lenient, and the importer cannot tell recordings apart to refuse it, so grade one recording per population.

**Chen's assay, for a simulator.** To grade a simulated worm on this family, run it as the project's assay does (`configs/scenarios/foraging/*_assay_chemotaxis_chen.yml`):

- a 45-min fed phase on a lawn;
- then, with the food gone, 30 min on the 100 mm plate in the measured field, held at its edge value beyond the measured rectangle;
- starting from one of Chen's real starts (`wormbench.odour_field.chen_starts`, drawn from the first positions of fragments that begin in a standard recording's first 30 s).

Write the 30 min in the plate frame, with `analysis_start_s` at their first second.

**Simulated files.** With `--simulated`, each chemotaxis animal must cover its window at 1 s from a whole second of its own clock, and carry its primitive labels and a seed. Its window is measured on Chen's rig before it is moved into the field frame: Gaussian jitter of 0.0087 mm and fragment cuts drawn from Chen's fragment lengths, on the animal's own seed, as the project measures its own simulated chemotaxis. On this rig the labels change no position; they give the reversal share.

**The round trip.** `scripts/analysis/track_import_check.py --chemotaxis` checks both routes (`docs/experiments/logbooks/supporting/114-track-import/chemotaxis_roundtrip.json`):

- **Chen's recordings.** Each of Chen's six standard recordings is written in the field frame as CSV and as WCON, one id per fragment, and re-imported. Each gives the bands' own reading exactly: every v3 statistic and both presence lower bounds. The two off-protocol recordings are not read.
- **A native simulation.** The chemotaxis animals of a native simulation are written unmeasured in the plate frame and graded with `--simulated`. The simulation is 64 animals of a constant-hazard negative controller. They give the native measured positions and the native v4 grading exactly. 24,288 of their 113,664 present samples lie outside the field, and once those are dropped the 64 animals read as 1,330 fragments.

## The input contract

**Metadata.** These go in a CSV's sidecar `<file>.json`, or in a WCON file's top-level `@nematode_benchmark` object:

| Field | Meaning |
|---|---|
| `family` | `small_lawn`, `uniform_lawn`, `local_search` or `chemotaxis` (v2 or later) |
| `analysis_start_s` | when the family's window begins, on the track's own clock; required for `chemotaxis` |
| `frame` | `chemotaxis` only, and required there: `field` or `plate` (see [The chemotaxis family](#the-chemotaxis-family)) |
| `lawn` | `{"centre": [x, y], "radius": r}`, or `{"centre": [x, y], "radii": [...]}` (the boundary's radius at equally spaced angles from +x), or `"uniform"`. Not needed for `local_search`, or when the CSV has an `on_lawn` column; refused for `chemotaxis`. |
| `units` (CSV) | `mm`; `um`, `µm` or `microns`; or `px` or `pixels` with `mm_per_px` |

**CSV.** One row per sample, with columns `animal`, `t_s`, `x` and `y`, and optionally `on_lawn` (0/1; not for `chemotaxis`). Empty or `nan` positions are missing samples.

**WCON 1.0** (Javer et al. 2018a), its core:

- **units:** `units` gives t in s, min or h, and x and y in a physical length unit. WCON has no pixel unit.
- **data:** one record or a list. Records sharing an `id` are merged in time order.
- **positions:**
  - a skeleton at each time is reduced to its middle point, since the benchmark reads the midbody;
  - origin offsets `ox` and `oy` are added;
  - `null` is a missing sample.
- **other fields:** `@`-prefixed keys are ignored. A key outside the core is refused, with its name.

**Resampling.**

- Each animal is put on whole seconds from its first sample, by linear interpolation between samples at most 1 s apart.
- A longer gap is missing data, so no 10-s window touching it is classified.
- A track already at 1 s passes through unchanged.

**Lawn membership.** A sample is on the lawn:

- by the `on_lawn` column, if present;
- otherwise, when its signed distance inside the boundary about the lawn's centre is positive, the rule the vendored Scheer tracks are cut by;
- on a uniform well, always.

**Windows.** A family's window is fixed:

- the lawn families read 40 min (2,400 s) from `analysis_start_s`;
- local search reads 45 min (2,700 s) from food removal;
- chemotaxis reads 30 min (1,800 s) from `analysis_start_s`.

A lawn or local-search track shorter than its window is refused. A real chemotaxis track need not cover its window (see [The chemotaxis family](#the-chemotaxis-family)).

**The round trip.** `scripts/analysis/track_import_check.py` writes the vendored band-cohort Scheer animals out as CSV and as WCON, and re-imports them. The animals are 1,013 on the small lawn and 69 on the uniform well. Their tallies and statistics equal the native path's exactly. Roberts 2016's calibration-cohort worms (78) give the same detector onsets and valid seconds ([Logbook 114](../../docs/experiments/logbooks/114-track-import.md)). The chemotaxis family has its own round trip, below.

## Against Tierpsy and the Open Worm Movement Database

**Tierpsy's 256 features** (Javer et al. 2018b) summarise each track's morphology, posture, path and motion, including its motion modes (forward, backward, paused) and their durations. The benchmark measures something else: behaviour relative to food and its history.

- **what Tierpsy does not define:**

  - roaming and dwelling states and their bout lengths;
  - lawn exits per on-lawn hour and the roaming enrichment before an exit;
  - time on the lawn;
  - the decay of reorientations after food removal.

  None of Tierpsy's features is defined against a lawn boundary or a removal time.

- **the overlap:** speed and angular speed, which the benchmark reads per 10-s window to classify states.

The two are complementary. Tierpsy describes how a worm moves, and the benchmark grades what it does on and off food against batch-matched real-worm bands.

**The Open Worm Movement Database** (Javer et al. 2018a) distributes tracks as WCON. One of its tracks is gradeable here when three conditions hold:

- its metadata give the lawn (a boundary, or uniform) and the analysis start;
- it is long enough for its family's window;
- its positions are in a physical unit.

## References

- Javer A, et al. (2018a). An open-source platform for analyzing and sharing worm-behavior data. *Nature Methods* 15:645–646.
- Javer A, Ripoll-Sánchez L, Brown AEX (2018b). Powerful and interpretable behavioural features for quantitative phenotyping of *Caenorhabditis elegans*. *Phil. Trans. R. Soc. B* 373:20170375.
- WCON specification: `WCON_format.md` in the openworm/tracker-commons repository.
