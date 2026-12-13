# Changelog

All notable changes to `wormbench` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/). Every 1.x release grades on benchmark v4 by default; only a major release changes the default.

`wormbench` is released on its own, as `wormbench-vX.Y.Z` tags. The project it comes from keeps its own [changelog](../../CHANGELOG.md).

## [Unreleased]

## [1.1.0] - 2026-12-13

Chemotaxis for imported tracks: every family of the benchmark can now be graded from outside the project.

### Added

- `wormbench grade` grades a `chemotaxis` family from `--bands v2`, on Chen et al. 2025's naive N2 butanone assay and its measured field, so a manifest of all four families has a D. A chemotaxis file's metadata name a `frame`, `field` (Chen's imaged field) or `plate` (the 100 mm plate with the field centred), and an `analysis_start_s`; the window is 1,800 s, a real track need not cover it, and samples outside the field are missing. With `--simulated`, each chemotaxis animal is measured on Chen's rig with its own seed. The grading reports the samples left outside the window or the field under `chemotaxis_import`, and the provenance block adds Chen's tracks' SHA-256. Chen's tracks are not in the package: `wormbench data fetch` downloads them. A manifest without a chemotaxis line never reads them.
- `wormbench wcon`, `write_csv` and `write_wcon` carry a chemotaxis file's frame. `simulated_track_populations` and `import_simulated_population` take the chemotaxis tracker model as the keyword `chemotaxis_model`, and refuse a simulated chemotaxis file without it, or with a model not on Chen's rig's stream.

### Changed

- With `--simulated`, a seed is refused only when two animals of the same family share it. One animal's assays in different families may share its seed, as the project measures every assay of an animal on that animal's seed. Every manifest 1.0.1 accepted is graded the same.
- The shipped `benchmark/PROVENANCE.md` names `wormbench.references` as the reader and the Zenodo deposit as the fetched files' home. No checksum, licence or file list changed.

## [1.0.1] - 2026-11-28

The first release on PyPI (`pip install wormbench`).

### Added

- `wormbench grade` grades a manifest of tracks, CSV with a JSON sidecar or WCON 1.0, on benchmark v4 by default: Scheer & Bargmann's small lawn and uniform well, kinematics and activity on the lawn, and López-Cruz et al.'s local search. `--bands v1|v2|v3` reproduces the frozen versions, and `--simulated` measures simulated tracks the way the tracker would. Every grading records the package version, the bands version and the bands' SHA-256.
- `wormbench example` writes 64 real band-cohort animals on the small lawn that grade with no download.
- `wormbench wcon` writes a CSV's tracks as WCON 1.0 and replaces the output only if the file reads back unchanged. From Python, `wormbench.track_export.write_csv` and `write_wcon` write tracks as `wormbench.track_import` reads them.
- `wormbench data fetch` downloads the real-worm tracks from their Zenodo deposit, [doi:10.5281/zenodo.24585652](https://doi.org/10.5281/zenodo.24585652), resuming a transfer the server cuts short, and `wormbench data verify` checks every reference file against its SHA-256. `wormbench info` shows where each file is read from.

### Fixed

- Against 1.0.0: `wormbench grade` and `wormbench example` report a manifest, track or reference file they cannot read, or a grading the inputs do not allow, in one line with exit status 1, instead of a traceback.

## [1.0.0] - 2026-11-28

Uploaded to TestPyPI only. Its check there found the tracebacks that 1.0.1 fixes, and an index never takes the same version twice, so PyPI's first version is 1.0.1.

[1.0.1]: https://github.com/SyntheticBrains/nematode/releases/tag/wormbench-v1.0.1
[1.1.0]: https://github.com/SyntheticBrains/nematode/releases/tag/wormbench-v1.1.0
[unreleased]: https://github.com/SyntheticBrains/nematode/compare/wormbench-v1.1.0...HEAD
