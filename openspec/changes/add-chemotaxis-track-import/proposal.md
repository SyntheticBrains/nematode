## Why

`wormbench` grades imported tracks on every family but one. Chemotaxis is graded on Chen et al.
2025's measured butanone field, and the importer has no way to place a track in that field, so an
imported population never has a chemotaxis reading and its D is never defined
(`data/benchmark/IMPORT.md`, *What v2 does not do for imported tracks*). The package README and
CONTRIBUTING's *Where help is wanted* name it as the gap.

Two kinds of track can be placed in Chen's field without guessing:

- **Another simulator's worms on Chen's assay.** `wormbench.odour_field.chen_field()` is public, and a
  simulator that runs its worms in it, as this project's batched evaluator does, has positions in
  the field's plate frame and each animal's primitive labels and seed. Today such a simulator can
  grade five families through the package and has to reimplement the sixth.
- **Real tracks recorded in Chen's frame.** Chen's own deposited tracks are in the imaged field's
  frame. Tracks recorded on the same assay and registered to that frame can be read the same way.

A real track from another lab's chemotaxis plate, with its own geometry and odour, is not in Chen's
field, and no importer can make it so. That stays out of scope, and the contract says so.

## What Changes

- **A sixth importable family, `chemotaxis`.** Its metadata name a required `frame`: `field`
  (Chen's imaged field, origin at its corner, the frame Chen's tracks are deposited in) or `plate`
  (the 100 mm square plate with the field centred, the frame `chen_field()` and the project's
  simulations use). A chemotaxis file carries no lawn. Positions outside the measured field are
  missing, as a real worm's track ends when it leaves the imaged field.
- **Its window is the assay's 1,800 s from a required `analysis_start_s`.** A real track need not
  cover it: a tracker that cannot join fragments into animals gives each fragment its own animal id,
  as Chen's recordings are read, and the presence test resamples those units. One population is one
  recording, since the band is a prediction interval for one recording. A simulated track (with
  `--simulated`) must cover the window at 1 s and is measured on Chen's rig, jitter and fragment
  cuts on its own seed, over the window, exactly as the project measures its simulated chemotaxis.
- **The grader reads a chemotaxis population in either frame.** The grading functions gain a
  keyword naming the frame of the chemotaxis population, `plate` by default, so every existing
  caller's output is unchanged. Imported populations are converted to the field frame at import by
  the subtraction the grader already does, so a plate-frame import equals the native path to the
  bit, and a field-frame import of Chen's tracks equals the bands' own reading of them. An imported
  grading reports the samples it dropped outside the field and outside the window.
- **Simulated seeds are unique within each family, not across the manifest.** The project measures
  every assay of an animal on the same seed; the current rule refuses that, so a full simulated
  manifest could not reproduce the native grading. Two animals of one family sharing a seed are
  still refused.
- **D is defined for an imported manifest that supplies every family of its version:** on v4,
  small-lawn, uniform-well, local-search and chemotaxis files, with kinematics and activity read from
  the small lawn. D_fit is unchanged.
- **Public functions keep their signatures.** `track_populations` returns a chemotaxis population
  under its family's key; `simulated_track_populations` gains a keyword `chemotaxis_model`.
- **Chen's tracks are fetched, not shipped.** Grading chemotaxis needs `wormbench data fetch` outside
  this repository; lawn-only grading never opens the file, and a chemotaxis grading's provenance
  block records the file's SHA-256.
- **The writers and `wormbench wcon` carry chemotaxis files** with their frame.
- **`--bands v1` refuses a chemotaxis family**, since v1 has no chemotaxis bands.

## Capabilities

### Modified Capabilities

- `track-import`: modifies "External tracks are graded through the benchmark" (every family of the
  version, chemotaxis included) and adds "Chemotaxis tracks are placed in Chen's field" and "A
  chemotaxis round trip reproduces Chen's recordings and the native simulation".
- `benchmark-package`: modifies "A command-line grader with the project's output" (Chen's rig for
  simulated chemotaxis; seeds unique within a family) and "Tracks written in the formats the grader
  reads" (chemotaxis metadata).

## Impact

- Changed: `packages/wormbench/wormbench/track_import.py`, `grade.py`, `track_export.py`, `cli.py`
  (help text and the provenance block), their tests; tests that read Chen's tracks in
  `packages/quantum-nematode/tests`; `scripts/analysis/track_import_check.py` (a `--chemotaxis`
  option), `wormbench_identity_check.py` (a `simulated_tracks` case), `benchmark_grade.py` (a
  docstring); `data/benchmark/IMPORT.md`, the package README, AGENTS.md, both CHANGELOGs,
  CONTRIBUTING.
- New record: `docs/experiments/logbooks/supporting/114-track-import/chemotaxis_roundtrip.json`,
  with a dated note in Logbook 114.
- No band, statistic, classifier or reference file changes. Every existing grading is byte-identical:
  `wormbench_identity_check.py`, `speedup_identity_check.py`, `wormbench_records.py check` and
  `wormbench_example.py check` run before and after.
- Released later as `wormbench` 1.1.0 (a new capability, no change to any existing grading), by the
  maintainer's decision after merge.
