## 0. Environments and baselines, before any code changes

- [x] 0.1 A main tree and this branch's tree, each synced with all five extras and the logbook LFS
  files the tests read.
- [x] 0.2 `wormbench_identity_check.py`: add the `simulated_tracks` case (design D9.3) on the branch,
  then run the branch's script's `baseline` against main's tree with main's `.venv/bin/python -I`
  and a shared `--build` outside both trees.
- [x] 0.3 `speedup_identity_check.py baseline`, then `check`, on main, with this change's own `--build`
  and `--out` (never the defaults, which are Logbook 118's committed record).

## 1. The grader reads a chemotaxis population in the field frame

- [x] 1.1 `grade.chemotaxis_fragments(..., frame="plate")`: with `"field"`, no subtraction, the
  field's bounds tested on the positions directly, and the samples outside counted.
- [x] 1.2 `chemotaxis_frame="plate"` through `_chemotaxis_reading`, `_grade_measured`,
  `_grade_with_share` and `grade_populations_v2/v3/v4`; the imported block (dropped samples, the
  unit of `n`) only for a field-frame chemotaxis population.

## 2. Import

- [x] 2.1 `track_import`: the `chemotaxis` family; `AssayMetadata` gains `frame`, carried through
  `read_csv`'s and `read_wcon`'s re-wraps; refusals for a missing or unknown frame, a lawn and a
  missing `analysis_start_s`; `CHEMOTAXIS_SAMPLES = 1800`; the origin read lazily from
  `odour_field.chen_field()`; `lawn_membership` not called for chemotaxis.
- [x] 2.2 `import_population`: real chemotaxis tracks kept in the window and converted to the field
  frame; refused with no sample inside; samples dropped outside the window counted.
- [x] 2.3 `import_simulated_population`: chemotaxis tracks must cover the window at 1 s; window cut,
  then measured on Chen's model with the animal's seed, then converted; a chemotaxis line refused
  without the model.
- [x] 2.4 `track_populations` returns chemotaxis under its key; `simulated_track_populations` gains
  `chemotaxis_model=None`; seeds unique within a family.
- [x] 2.5 `grade_track_manifest`: chemotaxis taken out and passed with `chemotaxis_frame="field"`;
  refused on v1; the CLI's provenance block records Chen's SHA256 when it is read; the docstrings of
  `grade_track_manifest` and `benchmark_grade._main_measured` updated.

## 3. Export

- [x] 3.1 `track_export`: chemotaxis metadata with its frame and start, in the sidecar and in WCON's
  `@nematode_benchmark`; `wcon_document` and `_check_metadata` take no lawn for chemotaxis; refusals
  for a missing or unknown frame and for a lawn.
- [x] 3.2 `wormbench wcon` carries chemotaxis files; the CLI help names the family.

## 4. Round trip and records

- [x] 4.1 `track_import_check.py --chemotaxis --out <json>`: Chen's six standard recordings, CSV and
  WCON, field frame, exactly against `benchmark_bands.chemotaxis_recordings`; the native simulation's
  round trip at 64 constant-hazard animals; off-protocol recordings never read. The bare invocation
  unchanged.
- [x] 4.2 Commit `docs/experiments/logbooks/supporting/114-track-import/chemotaxis_roundtrip.json`;
  `roundtrip.json` and `115-benchmark-v2/import_roundtrip_v2.json` regenerate byte-identically.

## 5. Tests

- [x] 5.1 Package tests, no Chen file: frame and start parsing, every refusal, v1 refused, the writers
  in both frames, and a lawn-only grading that never opens Chen's tracks.
- [x] 5.2 Project tests, with Chen's tracks: the plate-frame import equals `chemotaxis_fragments`
  exactly; one Chen recording's field-frame import equals its band reading exactly; a late-starting
  fragment is graded; a track with no sample in the window is refused; WCON grades as the CSV.
- [x] 5.3 The simulated round trip at 16 animals against `simulate_v2(..., assays=("chemotaxis",))`,
  asserting outside-field samples and fragment cuts exist; seeds reused across families accepted,
  within a family refused; the reversal share equal.
- [x] 5.4 A four-file v4 manifest gives D; D_fit unchanged; the imported block reported.
- [x] 5.5 Planted defects (design D9.5), each confirmed to fail a test; record how many the first
  tests missed.

## 6. Identity, after the change

- [x] 6.1 `wormbench_identity_check.py check` in the branch's tree, against 0.2's baseline.
- [x] 6.2 `speedup_identity_check.py check` after the change, against 0.3's baseline.
- [x] 6.3 `wormbench_records.py check` and `wormbench_example.py check`.

## 7. Review

- [x] 7.1 `/nematode-review-impl`, with an independent reviewer subagent given the code and this
  change, not my conclusions.

## 8. Documentation

- [x] 8.1 `data/benchmark/IMPORT.md`: the family; both frames with their extents and origin; Chen's
  assay as a simulator must run it (plate, field and its edge rule, the 45-min fed phase, Chen's real
  starts, 30 min in the field); the window; ids as units; one recording per population; empty units;
  Chen's rig for `--simulated`; `wormbench data fetch`; what cannot be imported. The package README,
  AGENTS.md, the root and `wormbench` CHANGELOGs (Unreleased), CONTRIBUTING's *Where help is wanted*,
  and a dated note in Logbook 114.
- [x] 8.2 `wormbench_records.py build && sync && check` if a shipped text the package records
  changes.

## Notes

- 5.5: each of the design's six planted defects failed a test on the first run. The independent
  review then planted two more, the grader reading imports in the plate frame and the lawn's model
  for chemotaxis, which only the slow simulated round trip caught. A fast simulated-grading test and
  a refusal of a chemotaxis model not on Chen's rig's stream now catch all eight on the fast tier.
- 6.1: 26 outputs compared, none differ. 6.2: 59 of 59 jobs identical on main and on the branch; the
  branch's run reads the stored records the main checkout keeps under `build/`.
- 8.2: no shipped text the package records changed; `wormbench_records.py check` passes.
- 4.2: the bare round trip regenerates `115-benchmark-v2/import_roundtrip_v2.json` byte-identically;
  `114-track-import/roundtrip.json` predates v2's kinematics fields, on main as here.
