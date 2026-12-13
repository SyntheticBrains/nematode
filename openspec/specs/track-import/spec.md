# track-import Specification

## Purpose

Grading worm tracks from outside this repository, CSV or WCON, through the benchmark's own windows,
classifier, statistics and bands, with a round trip that reproduces the native path and no call to
the simulator.

## Requirements

### Requirement: External tracks are graded through the benchmark

The benchmark SHALL read tracks as CSV (with a metadata sidecar) or as WCON 1.0's core, resample them to 1 s, mark lawn membership, and grade them on every family of the chosen benchmark version, chemotaxis included from v2, through the same windows, classifier, statistics and bands as the project's own tracks. A WCON field outside the core SHALL be refused with a message naming it.

#### Scenario: A skeleton is reduced to its midpoint

- **WHEN** a WCON record gives a skeleton at each time
- **THEN** the track SHALL use the skeleton's middle point at each time

#### Scenario: A gap is missing data

- **WHEN** neighbouring samples lie more than 1 s apart
- **THEN** the resampled seconds between them SHALL be NaN, and no window touching them SHALL be classified

#### Scenario: Pixels without a scale

- **WHEN** units are pixels and no `mm_per_px` is given
- **THEN** the import SHALL be refused

### Requirement: Lawn membership follows the benchmark's rule

A sample SHALL be on the lawn by the track's on-lawn column if present. Otherwise it SHALL be on the lawn when the boundary distance from the lawn's centre is positive, by the rule Scheer's tracks are cut by. On a uniform well, every sample SHALL be on the lawn.

#### Scenario: A circular lawn

- **WHEN** the metadata give a lawn centre and radius
- **THEN** a sample SHALL be on the lawn exactly when it lies inside that circle

### Requirement: A round trip reproduces the native statistics

Band-cohort Scheer tracks (small lawn and uniform well) and Roberts 2016's off-food tracks from its calibration cohorts, written as CSV and as WCON and re-imported, SHALL reproduce the native path exactly: every lawn tally and statistic, to 1e-12 for floats and exactly for counts, and every off-food worm's detector onsets and valid seconds. No held-out cohort SHALL be written or read.

#### Scenario: A held-out animal is refused

- **WHEN** the check is asked to export an animal whose split side is held out
- **THEN** it SHALL stop before writing anything

### Requirement: Grading imported tracks does not run the simulator

Grading imported tracks SHALL run no simulation, read no simulator config, and call no simulator code. Importing the grader and the track importer SHALL load no `torch` and no brain, agent or environment module, so the benchmark can be used without the optional PyTorch extra.

#### Scenario: Grading with the simulator disabled

- **WHEN** the batched evaluator and the simulation function are replaced by functions that raise, and a small CSV is graded
- **THEN** the grade SHALL complete

#### Scenario: Importing the grader in a fresh interpreter

- **WHEN** a fresh interpreter imports `quantumnematode.benchmark.grading` and `quantumnematode.benchmark.track_import`
- **THEN** no `torch` module, and no `quantumnematode.brain`, `quantumnematode.agent` or `quantumnematode.env` module, SHALL be loaded

### Requirement: Chemotaxis tracks are placed in Chen's field

The importer SHALL read a `chemotaxis` family whose metadata name a `frame`, either `field` (Chen et
al. 2025's imaged field, with its origin at the field's corner) or `plate` (the 100 mm square plate
with the field centred, as `wormbench.odour_field.chen_field()` places it), and an
`analysis_start_s`. It SHALL refuse a chemotaxis file with no frame, an unknown frame, a lawn, an `on_lawn` flag, or no
`analysis_start_s`, and SHALL refuse the family on `--bands v1`.

The importer SHALL store each animal in the field frame. A plate-frame position SHALL be converted by
subtracting the field's origin, as the native grading does. A field-frame position SHALL be kept as
given. The grader SHALL read the population in the field frame and treat samples outside the
measured field as missing. A grading with an imported chemotaxis population SHALL report the samples
it dropped outside the field and outside the window, and its unit of `n`. Every grading of an input
the importer accepted before this change SHALL be byte-identical.

The window SHALL be the 1,800 s from `analysis_start_s`. A real track SHALL keep its samples in the
window and need not cover it. A track with no sample in the window SHALL be refused, naming the
animal. Each animal id SHALL be one unit of the presence test.

With `--simulated`, each animal SHALL cover the window at 1 s and carry its primitive labels and a
seed. It SHALL be measured over the window on Chen's rig with its own seed, as the project measures
its simulated chemotaxis; a tracker model on another stream SHALL be refused.

`track_populations` and `simulated_track_populations` SHALL keep their signatures. The first SHALL
return a chemotaxis population under the key `chemotaxis`. The second SHALL take the chemotaxis
tracker model as a keyword and refuse a chemotaxis line without it. Grading a manifest with no
chemotaxis line SHALL NOT read Chen's tracks.

#### Scenario: The frame is required

- **WHEN** a chemotaxis file's metadata give no `frame`
- **THEN** the import SHALL be refused, naming the field and its two values

#### Scenario: A plate-frame track equals the native reading

- **WHEN** a simulated animal's measured chemotaxis window, in the plate frame, is imported and graded
- **THEN** its fragments SHALL equal `grade.chemotaxis_fragments`' fragments of the same steps,
  exactly

#### Scenario: A fragment starting late is read

- **WHEN** a real chemotaxis track's first sample lies after `analysis_start_s`
- **THEN** it SHALL be graded on its samples within the window, not refused

#### Scenario: Every family gives D

- **WHEN** a v4 manifest supplies small-lawn, uniform-well, local-search and chemotaxis files
- **THEN** the grading's D SHALL be defined

#### Scenario: Lawn-only grading needs no Chen file

- **WHEN** a manifest with no chemotaxis line is graded where Chen's tracks are not available
- **THEN** the grading SHALL complete

### Requirement: A chemotaxis round trip reproduces Chen's recordings and the native simulation

Each of Chen's six standard-protocol recordings SHALL be written in the field frame, as CSV and as
WCON, with one animal per fragment and `analysis_start_s` 1, and re-imported. Each SHALL then
reproduce `benchmark_bands.chemotaxis_recordings`' reading of that recording: every v3 chemotaxis
statistic and every presence lower bound exactly. The off-protocol recordings SHALL NOT be read.

A native simulation's chemotaxis animals SHALL be written unmeasured in the plate frame, with their
labels and seeds, and graded with `--simulated`. Each animal's positions, labels and missing seconds
SHALL equal the native measured window's after the origin's subtraction. The v4 chemotaxis readings,
presence and reversal share SHALL equal the native grading's exactly.

#### Scenario: A recording reads back as the bands read it

- **WHEN** `track_import_check.py --chemotaxis` runs
- **THEN** its record SHALL show every standard recording equal in both formats, and the simulated
  round trip equal, with some samples outside the field and some animals cut into several fragments

#### Scenario: A simulated manifest reuses seeds across families

- **WHEN** one animal's seed appears in its small-lawn, uniform-well and chemotaxis files
- **THEN** the manifest SHALL be graded, each family measured on its own rig, as the native
  simulation measures it
