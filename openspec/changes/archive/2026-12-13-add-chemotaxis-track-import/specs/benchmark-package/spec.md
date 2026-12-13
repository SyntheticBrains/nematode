## MODIFIED Requirements

### Requirement: A command-line grader with the project's output

`wormbench grade --manifest <file> --out <json> [--bands v1|v2|v3|v4] [--simulated]` SHALL read the
manifest format of `scripts/analysis/benchmark_grade.py tracks`, resolving relative entries against
the manifest's directory. It SHALL call the same package function as that script. Its output SHALL
add a `wormbench` block holding the package version, the bands version and the bands' SHA256, and,
when the grading reads Chen's tracks, their SHA256 too. The script's output SHALL NOT change.

With `--simulated` it SHALL pass each animal on Scheer's rig through the measurement model before
windowing, as the project measures its simulated tracks: lawn membership from exact positions, then
the whole track measured with the animal's own seed, then the window. Each chemotaxis animal SHALL
be measured on Chen's rig over its window with its own seed. Each measured animal SHALL carry its
own per-second primitive labels and its own integer seed. Local search SHALL NOT be measured, and
its animals SHALL need neither. Two animals of one family SHALL NOT share a seed; animals of
different families MAY, as the native simulation measures every assay of an animal on one seed.

#### Scenario: Same input, same grading

- **WHEN** one manifest of imported tracks, with absolute paths, is graded by `wormbench grade` and
  by `benchmark_grade.py tracks` with the same `--bands`
- **THEN** the two outputs SHALL be byte-identical once the CLI's `wormbench` block is removed

#### Scenario: Simulated tracks are graded as the project grades its own

- **WHEN** one set of simulated steps is graded through `wormbench grade --simulated` and through
  the project's captures path on v4
- **THEN** the two gradings SHALL be byte-identical

#### Scenario: A simulated track without labels, or with a repeated seed

- **WHEN** `--simulated` is given and a measured animal has no primitive labels or no seed, two
  animals of one family share a seed, or WCON records merged under one id carry different seeds
- **THEN** grading SHALL fail, naming the animals and the field

#### Scenario: Measured grading on v1

- **WHEN** `--simulated` is given with `--bands v1`
- **THEN** grading SHALL be refused, since v1's bands carry no measurement model

#### Scenario: Chemotaxis on v1

- **WHEN** a manifest names a chemotaxis family and `--bands v1` is given
- **THEN** grading SHALL be refused, since v1 has no chemotaxis bands

### Requirement: Tracks written in the formats the grader reads

The package SHALL provide writers for both import formats, `wormbench.track_export.write_csv` and
`write_wcon`, whose files the importer reads back to the same samples in mm and s and the same assay
metadata. `wormbench wcon --tracks <tracks.csv> --out <tracks.wcon> [--simulated]` SHALL write a
CSV's tracks, with its sidecar, as one WCON 1.0 file, read it back, and only then replace the output.
Unless every animal's times and positions, the metadata and, with `--simulated`, each animal's
primitive labels and seed read back unchanged, it SHALL fail and leave the output as it was. It SHALL
refuse an output that is its source or the source's sidecar, or whose name the grader would read as a
CSV.

Neither writer SHALL write a file the importer would read differently from the tracks given:

- tracks with no samples, sharing an animal id as the importer reads ids (as strings), with times
  that are not finite or do not increase, or with infinite positions;
- a mix of simulated and plain tracks, and a simulated track with an unknown label, a label count
  unlike its sample count, samples not 1 s apart, or a seed that is not an integer;
- metadata whose lawn the importer would read back otherwise: a uniform well without a uniform lawn,
  local search or chemotaxis with a lawn, or a start that is not finite;
- chemotaxis metadata with no `frame` or an unknown one, a frame on any other family, and a
  chemotaxis track carrying an `on_lawn` flag, in either format;
- in WCON, a lawn family's track carrying an `on_lawn` flag, since WCON's core has none, or a lawn
  family's metadata holding no lawn.

The project's round-trip check and the worked example SHALL be written with these writers, and their
outputs SHALL NOT change.

#### Scenario: A CSV written as WCON grades the same

- **WHEN** the worked example's animals are written as WCON by `wormbench wcon` and graded on v4
- **THEN** the grading SHALL equal the CSVs' grading, apart from the manifest path

#### Scenario: Simulated labels and seeds are carried

- **WHEN** a simulated CSV is written as WCON with `--simulated`
- **THEN** each animal's primitive labels and seed SHALL read back unchanged, and the WCON file SHALL
  be measured and windowed exactly as the CSV is

#### Scenario: A track whose grade WCON cannot hold is refused

- **WHEN** a lawn family's CSV marks lawn membership by an `on_lawn` column
- **THEN** `wormbench wcon` SHALL fail, naming the flag, and SHALL write nothing

#### Scenario: The project's files do not change

- **WHEN** `track_import_check.py` and `wormbench_example.py check` run on the package's writers
- **THEN** the round-trip record SHALL be byte-identical to the committed one, and the check SHALL
  pass

#### Scenario: A chemotaxis file carries its frame

- **WHEN** a chemotaxis CSV, in either frame, is written as WCON by `wormbench wcon`
- **THEN** its frame SHALL read back unchanged, and the WCON file SHALL grade exactly as the CSV does
