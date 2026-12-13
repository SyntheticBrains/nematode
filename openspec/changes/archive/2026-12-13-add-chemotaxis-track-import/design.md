## Context

The chemotaxis family (benchmark v2 onward) is read from 1-s positions and Chen et al. 2025's
measured butanone field (`wormbench.chemotaxis`). Two paths reach it today:

- **The bands** read Chen's eight naive N2 recordings (six on the standard protocol, 4,809
  fragments) in the imaged field's frame: about 90.1 × 75.1 mm, cells of 0.150 mm. Every sample lies
  inside the field, none is missing, the shortest fragment has 10 samples, and times run from 1 s to
  1,800 s. Each recording is one unit: its statistics are pooled over its fragments, its presence
  test resamples its fragments, and the band is the six standard recordings' mean, widened to a
  prediction interval (`scripts/analysis/benchmark_bands.py`, `chemotaxis_recordings`). The bands do
  not depend on n.
- **A simulation** runs its animals on a 100 mm square plate with the measured field centred
  (`odour_field.chen_field()`, origin ≈ (4.94, 12.47) mm, the field held at its edge value beyond
  the measured rectangle), after a 45-min fed phase on a lawn, starting from Chen's real starts
  (`chen_starts`, stream 2038). Its assay window, 1,800 s (steps 2,700 to 4,500 of the 1-s
  primitives worm's assay configs), is measured on Chen's rig (`bands["measurement"]["chemotaxis"]`:
  Gaussian jitter 0.0087 mm, no lost runs, fragment cuts drawn from Chen's fragment lengths, on
  stream 2037, over the window). `grade.chemotaxis_fragments` then subtracts the plate origin, blanks
  samples outside the field and splits the rest into fragments. Presence resamples animals.

`track_import` has three families and no notion of a field. Chen's tracks
(`benchmark/chen2025_tracks.npz`) are not in the wheel (`in_package: false`): a pip user fetches them
with `wormbench data fetch`, and the package's standalone CI job runs its tests with no data.

## Goals / Non-Goals

**Goals:**

- Grade an imported chemotaxis population through the same statistics, presence test and bands as
  the native paths, in either frame, with no change to any existing output or public signature.
- A round trip that reproduces Chen's six standard recordings exactly (field frame) and a native
  simulation's chemotaxis grading exactly (plate frame, `--simulated`).
- Writers and `wormbench wcon` that carry the new family.

**Non-Goals:**

- **A user-supplied odour field.** The bands are Chen's assay; a different plate or odour is a
  different assay, and a band built for it would need its own recordings and controls.
- **Registering a track to Chen's frame.** The importer takes positions as placed. It cannot detect a
  track recorded on another geometry, and the contract says so.
- **New statistics, bands or a benchmark version.** v2–v4 grade imported chemotaxis with their own
  bands; v1 has none and refuses the family.

## Decisions

### D1. A required `frame`; the importer subtracts, the grader masks

`frame: "field" | "plate"` is required for the chemotaxis family, with no default: a wrong frame
shifts every position by about (4.9, 12.5) mm and changes drift, the quintile ratio and the
weathervane slope without failing anything, so it must be stated.

The importer stores every chemotaxis animal in the field frame and masks nothing. A plate-frame
position becomes `xy - origin`, the subtraction `chemotaxis_fragments` performs today, so its floats
equal the native path's. A field-frame position is kept as given, so Chen's tracks are read exactly;
converting them to the plate and back is not exact (152,524 of the standard recordings' 351,126
samples change in x or y).

The grading functions (`grade_populations_v2/v3/v4` and their private callees) gain a keyword
`chemotaxis_frame="plate"`. With `"field"`, `chemotaxis_fragments` skips the subtraction, tests the
field's bounds on the positions directly (the comparison `OdourField.inside` makes after its own
subtraction), blanks samples outside, and counts them. Only a grading that has a chemotaxis
population in the field frame reports the counts, so every existing output is byte-identical.
`grade_track_manifest` passes `"field"`.

### D2. The window: 1,800 s from a required `analysis_start_s`

A chemotaxis file must state `analysis_start_s` (the lawn families' default of 0 would silently drop
Chen's last second). A real track keeps its 1-s samples whose times fall in
`[analysis_start_s, analysis_start_s + 1800)`, on the track's own clock. It need not start at the
window or cover it: real trackers lose worms, and Chen's recordings are fragments. A track with no
sample in the window is refused, naming the animal. A simulated track must cover the window at 1 s,
as a simulation does, since the measurement's draws start at the window's first second. Chen's
tracks run from t = 1 s, so the round trip writes `analysis_start_s: 1`.

### D3. Each animal id is one unit, and one population is one recording

A tracker that joins fragments into animals gives one id per animal; one that cannot gives one id
per fragment, as Chen's recordings are read. Samples pool the same way either way; the presence test
resamples ids, so animals in the first case and fragments in the second, matching the simulated and
the band paths respectively. The output's `n` for chemotaxis counts ids, and the imported block names
the unit as "animal ids".

The band is a prediction interval for **one recording**. Pooling several real recordings into one
population averages their between-recording spread away and grades the mean against a
single-recording band, and fragment-unit presence then ignores the recordings' clustering; both are
lenient. The contract says to grade one recording per population, and the round trip does.

An id whose fragments are all shorter than 3 samples contributes no samples and stays an empty unit
of the presence test, as a native simulated animal does; the bands, which group by fragment, never
see one. The contract states it.

### D4. Simulated chemotaxis is measured on Chen's rig, on the animal's seed, over the window

`--simulated` cuts each chemotaxis animal's window and passes it to `measurement.measure` with the
animal's seed and the chemotaxis tracker model, as `benchmark_grade.simulate_v2` does, then
subtracts the origin. Primitive labels are required, as for every simulated file; with no lost runs
on Chen's rig they change no position, and they are kept on the measured steps so v3's reversal
share reads the chemotaxis window as the native grading does.

### D5. Public functions keep their signatures

`track_populations(manifest, base=None)` and `simulated_track_populations(manifest, model, base=None)`
are public in 1.0.1. The first keeps its signature and returns a chemotaxis population under the key
`"chemotaxis"` (only a manifest the old code refused can contain one). The second gains a keyword
`chemotaxis_model=None`, and refuses a chemotaxis line without it. `grade_track_manifest` takes the
chemotaxis population out of the dict and passes it as the grading's chemotaxis argument.
`chen_field()` is called only when a chemotaxis population is read, so lawn-only grading never
touches Chen's file.

### D6. Seeds unique within a family

The native simulation measures every assay of animal *i* on seed *i*: the small lawn and the uniform
well on the same model and stream, chemotaxis on its own. The manifest-wide rule ("a seed used twice
is refused") forbids that, so a full simulated manifest cannot reproduce a native grading. The rule
becomes: two animals of the same family sharing a seed are refused. Every input the old rule accepted
is still accepted and graded the same.

### D7. Refusals

- the chemotaxis family on v1;
- a chemotaxis file with no `frame` or an unknown one, with a lawn or an `on_lawn` flag, or with no
  `analysis_start_s`;
- pixels, where the format refuses them today;
- a real track with no sample in the window; a simulated track that does not cover the window at 1 s,
  or has no seed;
- a chemotaxis line in `simulated_track_populations`, or a chemotaxis file in
  `import_simulated_population`, with no chemotaxis model, and a chemotaxis model not on Chen's
  rig's stream (2037).

### D8. Provenance

When a grading reads Chen's tracks, the CLI's `wormbench` block adds `chen_tracks_sha256` beside
the bands' SHA-256. Without a chemotaxis population the block is unchanged.

### D9. Verification

1. **Chen's round trip** (`track_import_check.py --chemotaxis --out <json>`; the bare invocation and
   its `roundtrip.json` unchanged): each standard recording written as CSV and as WCON, field frame,
   one id per fragment, re-imported and graded: every v3 statistic and both presence lower bounds
   **exactly** equal to `chemotaxis_recordings`' reading. The off-protocol recordings are not read.
2. **The native simulation's round trip:** a batched constant-hazard controller's chemotaxis animals
   from `simulate_v2(..., assays=("chemotaxis",))`, their unmeasured windows written in the plate
   frame with labels and seeds and graded with `--simulated`: each animal's positions, labels and
   missing seconds equal the native measured window's after the origin's subtraction, and the v4
   chemotaxis readings, presence and reversal share are exactly equal. The test asserts the case is
   not vacuous: some samples fall outside the field and some animals are cut into several fragments.
   A test runs it at 16 animals; the record at 64.
3. **Identity:**
   - `wormbench_identity_check.py` gains a `simulated_tracks` case: a simulated small-lawn and
     local-search manifest, seeds distinct, graded through `grade_track_manifest(simulated=True)` on
     v2–v4. The branch's script runs `baseline` against main's tree (the script binds to its tree's
     modules) and `check` against the branch's.
   - `speedup_identity_check.py`: `baseline`, then `check` on main, then `check` on the branch, with
     the change's own `--build` and `--out`, since the grading change is on C.1's simulation path.
   - `wormbench_records.py check` and `wormbench_example.py check`.
4. **Where the tests run:** tests that read Chen's tracks live in
   `packages/quantum-nematode/tests` (the repository's data resolve there; `simulate_v2` is there
   too). The package's own tests cover parsing, refusals and writers without Chen's file, and one
   asserts that a lawn-only grading never opens it.
5. **Planted defects:** the subtraction applied twice; the bounds test dropped; the window off by one;
   the chemotaxis model swapped for the lawn's; seeds checked across the manifest again; the frame
   dropped when `read_csv` or `read_wcon` re-wraps the metadata. Each must fail a test.

## Risks / Trade-offs

- **A track in the wrong frame grades without error.** Mitigated by the required `frame`, the
  contract's description of both frames with their extents, and the reported share of samples
  outside the field and outside the window.
- **Other labs' real tracks are rarely in Chen's frame.** The feature's practical users are
  simulators; real tracks qualify only when recorded on Chen's assay and registered to its frame.
  IMPORT.md defines Chen's assay for a simulator: the 100 mm square plate, the measured field and its
  edge rule, the 45-min fed phase, starts from Chen's real starts, and 30 min in the field.
- **Pooling recordings is lenient** (D3). Stated in the contract; not refused, since an importer
  cannot tell recordings apart.
- **The seed rule is relaxed** (D6). Reuse within a family is still refused.
