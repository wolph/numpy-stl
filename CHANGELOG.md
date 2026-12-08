# Changelog

All notable changes to numpy-stl are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Loading a binary STL file no longer lets the triangle count in the header
  decide how much memory is requested. `np.fromfile` allocates room for the
  count before it reads, so a file of 84 bytes that claims 99,999,999
  triangles requested 4.7 GB, and more under `python -O`, where the
  `MAX_COUNT` check is gone. The count is now capped by the size of the
  file. A file that is shorter than its header says still loads the
  triangles it holds, and input from memory or a pipe still raises
  `ValueError`. Reported by @hnwg.
- `from_ply_file()` and `read_ply()` no longer size their requests by the
  element counts and list lengths in the file. A PLY file of 161 bytes that
  claims 40,000,000 vertices requested 458 MB, and nothing capped the count.
  The reader now allocates as the data arrives. A count that no file can
  hold, such as `element vertex 1000000000000000000`, raises `ValueError`
  with "Unexpected EOF" like any other short file, where it raised
  `OverflowError` for binary files and a NumPy size error for ASCII files.

### Changed
- `save_ply()` and `write_ply()` deduplicate the vertices in chunks and
  keep the face indices in a NumPy array, contributed by @dexhunter in
  #257. The output is byte for byte the same. The PR measured 75% less peak
  memory on the export of 200,000 triangles that share their vertices,
  from 48 MB to 12 MB.
- `is_convex()` remembers the bound it proved for each normal and skips a
  face whose plane an earlier face with the same normal already covers,
  contributed by @dexhunter in #255. The results are unchanged. The PR
  measured it 97% faster on a mesh whose faces share normals, such as a
  tessellated box. A subclass that overrides `vectors` or `v0` has each
  property read once per call instead of once per face.
- Saving an ASCII file without the speedups extension converts the values
  with `map(float, ...)`, contributed by @dexhunter in #254. The output is
  byte for byte the same. The PR measured it 6.6% faster on a mesh of
  20,000 triangles.

## [4.1.4] - 2026-11-13

### Fixed
- `remove_duplicate_polygons=1` and `=2`, and `RemoveDuplicates.map()` with
  those integers, work on Python 3.10 and 3.11, contributed by @xixihaha-ha
  in #250. 4.1.3 raised `TypeError` there, because enum containment only
  accepts raw values from Python 3.12 on. On 3.10 and 3.11 a value that
  matches no strategy, such as `'SINGLE'` or `3`, now maps to
  `RemoveDuplicates.NONE` instead of raising `TypeError`, as it already did
  on 3.12 and later.

### Changed
- `is_closed(exact=True)`, and with it `check(exact=True)` and the mass
  properties, builds its edge set in one NumPy pass, contributed by
  @dexhunter in #249. The results and warnings are unchanged. The PR
  measured it 19% to 64% faster, depending on the mesh size.

## [4.1.3] - 2026-10-28

### Changed
- `import datetime` is spelled `import datetime as dt` in `stl.stl` and the
  docs configuration, the alias ruff 0.17 expects (ICN001). The lint job in
  the release workflow resolves ruff fresh, so the v4.1.2 tag stopped there
  and never reached PyPI. 4.1.3 is the published release of the 4.1.2 change
  below. No runtime change.

## [4.1.2] - 2026-10-28

### Changed
- The build backend requirement now allows every `uv_build` release below
  1.0 instead of stopping at 0.12, so distributions and build frontends
  that ship a newer uv can build the sdist without waiting for a release.
  Nothing changes for `pip install numpy-stl`, which installs the wheel.

## [4.1.1] - 2026-10-19

### Fixed
- `rotate()` and `rotate_using_matrix()` with a `point` other than the
  origin moved the normals around that point as well as the vertices, so
  a mesh rotated around a pivot carried normals that were no longer
  perpendicular to its faces until you called `update_normals()`. Files
  written with `update_normals=False` kept those wrong normals. Normals
  are now rotated in place and keep their magnitude, and a pivot taken
  from the mesh itself, such as `mesh.normals[0]`, is copied before the
  rotation changes it. A pivot that cannot be broadcast against the
  mesh now raises before anything is written. The vertices come out
  exactly as before.
  Thanks to @antonsoo (#248)

## [4.1.0] - 2026-10-16

### Fixed
- `Mesh.from_3mf_file()` built each mesh from zeros and filled in the
  triangles afterwards, so the normals of a loaded 3MF mesh were all zero
  and `calculate_normals`, `name`, `remove_empty_areas` and the other
  constructor options were ignored. An empty 3MF mesh also failed to load.
  The loader now constructs each mesh from the parsed triangles with the
  options you pass. Thanks to @schlagskill for the report (#247)
- `get_mass_properties()` and `get_mass_properties_with_density()` could
  still lose accuracy on a closed mesh whose connected component holds a
  long thin appendage, on a nearly coplanar solid, or on parts whose
  signed volumes cancel. Each component is now integrated around an
  estimate of its own mass centroid, and poorly conditioned components
  fall back to exact integer arithmetic. That exact path is a plain
  Python loop, so a mesh that needs it, including one whose centre of
  gravity has a coordinate close to zero, takes roughly 1.6 times as
  long as before. Thanks to @antonsoo (#246)
- `get_mass_properties()` and `get_mass_properties_with_density()` returned
  a wrong centre of gravity and inertia tensor, often with negative diagonal
  entries, for closed meshes away from the origin or built from distant
  parts. Both now integrate each connected component in float64 around a
  local reference point and combine the parts with the parallel-axis
  theorem. Thanks to @antonsoo (#245)
- The `save()` and `save_ply()` docstring examples wrote to a fixed path
  under `/tmp`, which does not exist on Windows and left files behind after
  every test run. The doctests now run in a temporary directory with a copy
  of the example data, so the examples read and write plain relative paths.
  Thanks to @schlagskill (#244)

### Changed
- Pull requests now receive automatic Ruff fixes from autofix.ci, and the
  README badges report CI and coverage for master.

## [4.0.1] - 2026-09-07

### Fixed
- Resolved all mypy and basedpyright findings; malformed
  `# type: ignore[ty:...]` suppressions replaced by `typing.cast` or
  restructured code.
- Replaced `argparse.FileType` (deprecated since Python 3.14) in the CLI with
  path arguments opened after parsing; stdin/stdout `-` semantics unchanged.
  This also fixes a latent bug where the output file was truncated at
  argument-parsing time, before the input was validated.
- The optional speedups were silently disabled with `speedups>=2.1.0`,
  which moved `ascii_read`/`ascii_write` to the `speedups.stl`
  submodule. The import now targets that submodule and the `fast`
  extra requires `speedups>=2.1.0`.

### Changed
- CI now enforces all four type checkers (pyrefly, mypy, basedpyright, ty).

### Removed
- Legacy `build.cmd` MSVC build script (the speedups extension it built was
  removed in 4.0.0).

## [4.0.0] - 2026-06-17

### Fixed
- Binary STL triangle count is now read and written as the unsigned 32-bit
  integer the spec requires; counts with the high bit set no longer slip past
  the size check and silently read the whole file
- The `stl`, `stl2ascii` and `stl2bin` commands work with piped stdin/stdout
  again: the std stream defaults now use the underlying binary buffers, and
  non-seekable streams are buffered so format auto-detection can rewind
- ASCII STL output uses `{:.9g}` formatting: float32 values round-trip
  exactly instead of values below 5e-7 being flattened to `0.000000`
- `save()` no longer swallows `OSError`s; write failures (disk full, broken
  pipe) propagate instead of silently producing truncated output
- `transform()` now rotates the stored normals along with the vertices
- `translate()`, `transform()` and `rotate_using_matrix()` invalidate the
  cached `min_`/`max_` bounding box
- `remove_duplicate_polygons` compares full triangles instead of per-axis
  vertex sums; distinct triangles with equal sums are no longer dropped
- PLY reader: elements declared before `vertex` are skipped instead of being
  consumed as vertex data; scalar and extra list face properties around the
  vertex index list are consumed correctly; out-of-range and negative face
  indices raise `ValueError` instead of crashing or wrapping around silently
- PLY reader: vertex elements with list properties raise a descriptive
  `ValueError` instead of `KeyError: 'list'`
- 3MF loader raises descriptive `ValueError`s for missing vertex/triangle
  attributes and out-of-range vertex indices
- The pure-Python ASCII reader no longer hits `RecursionError` on files with
  long runs of blank lines
- `Mesh.from_file()` on an empty file raises a descriptive `ValueError`
  instead of `TypeError`
- `save()`/`load()` accept plain ints for `mode` and validate them as
  `Mode` values
- Speedups are disabled automatically on non-seekable streams for both
  reading and writing (the C extension requires seekable files)

### Changed
- `get_mass_properties()` docs no longer claim a `RuntimeError` is raised
  for open meshes; the actual behavior (warning + unreliable values) is
  documented
- Publishing to PyPI is gated on the full CI test suite
- numpy dependency declares the tested lower bound (`numpy>=1.24`)
- The ASCII speedups are no longer bundled as a compiled Cython extension.
  Install the optional `numpy-stl[fast]` extra (the external
  `speedups>=2.0.0` package) to enable them. Without it, `speedups=True`
  transparently falls back to the pure-Python reader/writer, so existing
  code keeps working — only the C-accelerated path now needs the extra.

### Removed
- Support for Python 3.9 and earlier. The minimum supported version is now
  Python 3.10 (`requires-python = ">=3.10"`); installing on older
  interpreters resolves to the previous release.
- The bundled `stl._speedups` Cython extension and its `_speedups.pyx`
  source. `import stl._speedups` no longer works; the accelerated
  `ascii_read`/`ascii_write` now come from the external `speedups` package
  (see the `numpy-stl[fast]` extra under Changed above).

## [3.2.0] - 2024-11-25

### Fixed
- ASCII STL save compatibility with NumPy 2.x

### Changed
- Test matrix: separate NumPy 1.x and 2.x CI jobs

## [3.1.0] - 2023-11-08

### Fixed
- Minor bug fixes and compatibility improvements

## [3.0.0] - 2022-12-14

### Added
- 3MF file format support (read-only)
- Support for `end solid` keyword variant in ASCII STL

## [2.17.0] - 2022-05-14

### Added
- Mass properties calculation with custom density

## [2.16.0] - 2021-03-28

### Fixed
- Various bug fixes

## [2.14.0] - 2021-01-31

### Added
- `is_convex()` method for convexity checking

## [2.11.0] - 2020-03-25

### Added
- `transform()` method for 4x4 matrix transformations

## [2.9.0] - 2018-12-17

### Added
- Rotation around arbitrary points (point parameter)

## [2.7.0] - 2018-06-25

### Added
- Multi-file loading (`from_files()`)

## [2.0.0] - 2016-08-20

### Added
- Cython speedups for ASCII I/O
- Improved test coverage

[Unreleased]: https://github.com/WoLpH/numpy-stl/compare/v4.1.4...HEAD
[4.1.4]: https://github.com/WoLpH/numpy-stl/compare/v4.1.3...v4.1.4
[4.1.3]: https://github.com/WoLpH/numpy-stl/compare/v4.1.2...v4.1.3
[4.1.2]: https://github.com/WoLpH/numpy-stl/compare/v4.1.1...v4.1.2
[4.1.1]: https://github.com/WoLpH/numpy-stl/compare/v4.1.0...v4.1.1
[4.1.0]: https://github.com/WoLpH/numpy-stl/compare/v4.0.1...v4.1.0
[4.0.1]: https://github.com/WoLpH/numpy-stl/compare/v4.0.0...v4.0.1
[4.0.0]: https://github.com/WoLpH/numpy-stl/compare/v3.2.0...v4.0.0
[3.2.0]: https://github.com/WoLpH/numpy-stl/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/WoLpH/numpy-stl/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/WoLpH/numpy-stl/compare/v2.17.0...v3.0.0
[2.17.0]: https://github.com/WoLpH/numpy-stl/compare/v2.16.0...v2.17.0
[2.16.0]: https://github.com/WoLpH/numpy-stl/compare/v2.14.0...v2.16.0
[2.14.0]: https://github.com/WoLpH/numpy-stl/compare/v2.11.0...v2.14.0
[2.11.0]: https://github.com/WoLpH/numpy-stl/compare/v2.9.0...v2.11.0
[2.9.0]: https://github.com/WoLpH/numpy-stl/compare/v2.7.0...v2.9.0
[2.7.0]: https://github.com/WoLpH/numpy-stl/compare/v2.0.0...v2.7.0
[2.0.0]: https://github.com/WoLpH/numpy-stl/compare/v1.3.8...v2.0.0
