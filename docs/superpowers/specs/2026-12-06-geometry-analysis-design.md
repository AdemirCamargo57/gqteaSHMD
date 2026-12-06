# Geometry analysis of the trajectories: design

**Status:** owner-approved design (2026-12-06), sections 1-3 approved in chat.
**Branch:** `feat/geometry-analysis`.

## 0. Owner decisions (2026-12-06)

1. **Coordinates are listed in the input** (multiple choice): named bond lengths, angles,
   dihedrals and pyramidalisation angles by 1-based atom numbers. Nothing is detected
   automatically.
2. **All four results** (multiple choice): every trajectory over time, the values at each hop
   (with statistics per hop type), the ensemble average over time, the average per active
   state.
3. **Every trajectory with records enters, up to its last record** (lost ones included); the
   ensemble average at each time uses the trajectories still running and writes their number.
4. **Averages of dihedrals (and pyramidalisation) use the absolute value**; the per-trajectory
   and per-hop files keep the signed value.
5. **Approach A:** a new stage `geometry` after `analysis`, enabled by a `[geometry]` table.
6. **Space-delimited tables, not CSV** ("how we used to do it"): `#` header lines and fixed-width
   columns, like `output.dat` and `steps.dat`.
7. Sections 1 (input and definitions), 2 (outputs) and 3 (fingerprint, errors, tests,
   documents) approved.

## 1. Input and definitions

```toml
[geometry]
bond.CC        = [1, 2]          # 2 atoms: length, angstrom
angle.HCC      = [3, 1, 2]       # 3 atoms: angle at the middle atom, degrees
dihedral.twist = [3, 1, 2, 5]    # 4 atoms: signed, (-180, 180] degrees
pyramid.C1     = [1, 2, 3, 4]    # centre atom, then its 3 neighbours, degrees
```

- TOML dotted keys, so the table holds up to four sub-tables `bond`, `angle`, `dihedral`,
  `pyramid`, each mapping a name to a list of atom numbers. Config class
  `config/schema.py:GeometrySection` (`extra="forbid"`), field `ShmdConfig.geometry`
  (`None` without the table).
- **Atom numbers** are 1-based, in the order of the XYZ file (0-based internally).
- **Names** match `[A-Za-z0-9_-]+`; the column name is `<kind>.<name>` (`bond.CC`). The order
  of the columns is bond, angle, dihedral, pyramid, each in input order.
- **Definitions** (positions in angstrom, `r_ij = r_j - r_i`):
  - `bond [a, b]`: `|r_ab|`.
  - `angle [a, b, c]`: the angle between `r_ba` and `r_bc`, in [0, 180] degrees.
  - `dihedral [a, b, c, d]`: the IUPAC torsion angle, signed, in (-180, 180] degrees, from
    `n1 = r_ab x r_bc`, `n2 = r_bc x r_cd`, `atan2(|r_bc| r_ab . n2, n1 . n2)`; 0 for cis,
    180 for trans.
  - `pyramid [a, b, c, d]`: the angle between the bond `r_ab` and the plane through a, c and
    d, signed by the side of the plane b lies on:
    `asin(r_ab . n / (|r_ab| |n|))`, `n = r_ac x r_ad`, in [-90, 90] degrees; 0 when a is
    planar. For ethylene, b is the other carbon.
  - **Undefined values are NaN:** an angle with a zero-length arm; a dihedral with `|n1|` or
    `|n2|` zero (three collinear atoms); a pyramid with `|r_ab|` or `|n|` zero. The test is
    exact zero against `1e-12` angstrom (squared norms below `1e-24`).
- **Input errors (exit 2), all reported at once:**
  - in the schema: a wrong number of atoms for the kind; an atom number below 1; a repeated
    atom within one coordinate; a bad name; an empty `[geometry]` table (no coordinate);
    `[geometry]` without `[dynamics]` (in `ShmdConfig._consistent`);
  - in `GeometryStage.check_config` (it reads the geometry file): an atom number above the
    number of atoms. An unreadable geometry file gives no problem there (validate reports it).

## 2. The stage and its outputs

- `stages/geometry_analysis.py:GeometryStage` (the module name avoids `stages/geometry.py`,
  which holds the stage geometry helpers): `name = "geometry"`, `version = 1`,
  `depends_on = ("selection", "dynamics")`, `config_sections = ("geometry",)`,
  `required_modules = ("h5py>=3.9",)`, `max_failed_fraction = 0.0`;
  `enabled(config)` = `config.dynamics is not None and config.geometry is not None`; one
  task `geometry`. Appended to `stages/registry.py:default_pipeline` after `AnalysisStage`, so
  its directory is `08_geometry/`.
- **The domain code** is `analysis/geometry.py` (NumPy only; the `analysis/` dependency rule:
  imports only `core/` and itself): `Coordinate(kind, name, atoms)` (0-based),
  `coordinate_values(positions_angstrom, coordinates) -> (n_records, n_coordinates)`,
  `ensemble_mean(...)`, `hop_statistics(...)`, `state_statistics(...)`, and the table writers.
- **Reading:** `trajectories.json` through `excite/artifacts.py:read_trajectories_json`; each
  selected `output.h5` through `trajectory/store.py:read_output_h5`. A missing `output.h5` or one
  with no records: the trajectory is **skipped** (listed with the reason). An unreadable file,
  positions whose atom count differs from the first file's, or an atom number above that
  count: a non-retryable `TaskError` naming the file and `--rerun-from dynamics` (or, for the
  atom number, the input key). The state labels come from `state_labels`; with triplets
  `active`, `hop_from`, `hop_to` are the spin-free datasets (schema 2), as everywhere else.
- **No horizon cut:** every record of every `output.h5` is used (lowering `tmax_fs` changes
  nothing here; the stage needs no `reopen_tasks`).
- **Files** in the task directory, copied to `08_geometry/` by `finalize`:
  1. `geometry.dat`: one row per record of every used trajectory: `task`, `time_fs`, `active`
     (label), `active_state` (number), `hop` (`S1->S0` on an accepted hop record, else `-`),
     then one column per coordinate.
  2. `geometry_hops.dat`: one row per accepted hop (`hop_to >= 0`; frustrated hops left out):
     `task`, `time_fs`, `from`, `to`, `outcome` (the trajectory's ending), then the
     coordinates at the hop record. A same-state diagonal hop with triplets (`T1->T1`) is kept,
     as in the analysis hop table.
  3. `geometry_mean.dat`: at each output time `t = m * output_every * dt_fs` (the records with
     `ticks == 0` and `grid_step % output_every == 0`; substep records left out, so a
     trajectory counts once per time): `time_fs`, `n` (trajectories with a record at that time),
     then `mean.<coord>` and `std.<coord>` (population std, ddof 0) per coordinate. NaN values
     are left out per coordinate; a time where a coordinate has no finite value gives `nan`.
  4. `geometry.json` (`schema_version` 1): the coordinate definitions (kind, name, 1-based
     atoms, units), `used` and `skipped` (task and reason), `n_undefined` per coordinate,
     `hops` (per hop type `"S1->S0"`: `n`, and per coordinate `mean`, `std`, `min`, `max`),
     `states` (per active-state label: `n_times`, the number of output-time records spent in
     it, and per coordinate `mean`, `std`), and `averages` = `"dihedral and pyramid averages
     use the absolute value"`. Non-finite values are written as `null` (`analysis/report.py:json_safe`).
  5. `report.md`: the definitions, the hop-type table, the per-state table, the ensemble
     mean at most 25 evenly spaced rows (as the analysis report).
- **Statistics:** lengths in angstrom, angles in degrees. **Means, standard deviations,
  minima and maxima of `dihedral` and `pyramid` coordinates use the absolute value**, in the
  mean file, the hop statistics and the state statistics; the per-record and per-hop files
  keep the signed value. Each file's header says so. The per-state statistics use the
  output-time records (each with equal time weight); the hop statistics use the hop records.
- **Table format** (decision 6), as `output.dat`: lines starting with `#` for the file
  attributes (`gqteashmd` version, project name, units and the averaging rule), then
  `# column <n> <name> [<units>]` per column, then one header line `# <names>`; data rows with
  text fields left-aligned to their column width, integers `%9d`, floats `%18.10e`; a missing
  number is `nan`, a missing text `-`, so every row has the same number of fields
  (`numpy.loadtxt` with `comments="#"` and gnuplot read them; text columns need
  `usecols`/`dtype`). Each file is written atomically.
- **Stops:** with no used trajectory the stage writes `geometry.json` (with `error`) and
  `report.md`, removes stale tables, and `finalize` raises `StageFailedError` (exit 4), the
  message naming the skipped trajectories.

## 3. Fingerprint, pipeline, errors, tests, documents

- **Fingerprint:** `GeometryStage.fingerprint_inputs` = the `[geometry]` table (its dump), plus
  the chained `selection` and `dynamics` fingerprints. Changing a coordinate: stale (exit 3,
  `--rerun-from geometry`). Adding or removing the table: the stage is enabled or skipped
  (a skipped stage with a kept record follows the existing optional-stage rule). **No other
  stage version or fingerprint changes; `config.json` of an input without `[geometry]` is
  byte-identical** (the field is left out of the dump at `None`).
- **Pipeline:** independent of `analysis` (runs with `[analysis] enabled = false`);
  `pause_after = ["analysis"]` now pauses before `geometry` when the table exists (the "a
  stage pauses only if a later stage is enabled" rule); a reopened `dynamics` (raised
  `tmax_fs`) resets `geometry` by the existing dependants rule. `testing/pipelines.py` gains
  `canned_geometry` = `canned_analysis` + `GeometryStage` (stage index 5 there).
- **Tests:**
  - `tests/analysis/test_geometry.py` (no h5py): bond along an axis; a 90 and a 180 degree
    angle; dihedrals 0, +60, -60, 180 on geometries built explicitly (d rotated about the
    b->c axis from the cis position; the sign is that of the formula in section 1, the IUPAC
    convention); a planar centre (pyramid 0) and an ideal tetrahedral centre (pyramid
    54.7356 degrees, `asin(sqrt(2/3))`, since the plane contains the centre atom a) with the
    sign flipping when b is reflected through the plane; each NaN
    case; invariance under rotation and translation (1e-10); the absolute-value rule in the
    statistics; NaN handling in the mean.
  - `tests/config/test_geometry_section.py`: every input rule with its message, several at
    once; `config.json` unchanged without the table.
  - `tests/stages/test_geometry_stage.py` (written `output.h5` files): the files, their
    column counts and headers; hop rows equal the hop records; the mean equals a direct
    recomputation; a skipped trajectory; the stop; the atom-number `TaskError`; the
    fingerprint (stale on a changed coordinate, unchanged otherwise).
  - `tests/stages/test_geometry_pipeline.py` (`canned_geometry`): the stage runs after the
    analysis; a kill and resume give identical files (`slow`); a raised `tmax_fs` recomputes
    it; an input without `[geometry]` runs exactly as before; `pause_after = ["analysis"]`.
  - `tests/test_e2e_dynamics.py` (`pyscf`): the water run with a `[geometry]` table writes the
    files with the O-H bonds and the H-O-H angle.
  - New tests are checked with `OPENBLAS_CORETYPE=SandyBridge`; no bit-for-bit float
    comparison against values from another BLAS.
- **Documents (same branch):** USER_MANUAL §4 (the `[geometry]` table), §6 (the files),
  §7 (the stage in the pipeline), a short ethylene example (the twist, the two
  pyramidalisations, the C=C bond) with the honest note that the example values are not a
  validation; CHANGELOG `Unreleased`; CLAUDE.md (a block, the status, the pipeline line);
  `python tools/site/make_manual.py`; the `init` template gains a commented `[geometry]`
  block. The gqteaWinToga input builder is a separate repository and is not changed here.

## 4. Not in scope

Automatic coordinate detection; plots; distributions or histograms; per-initial-state
groupings; geometry criteria that stop a trajectory; RMSD or clustering; a standalone
command (the stage reruns in seconds with `--rerun-from geometry`).
