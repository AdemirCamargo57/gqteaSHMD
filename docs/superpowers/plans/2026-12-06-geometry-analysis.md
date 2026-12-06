# Geometry Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new `geometry` stage that computes user-listed internal coordinates (bonds, angles, dihedrals, pyramidalisation) of every trajectory and writes them over time, at each hop, as an ensemble mean and per active state, as space-delimited tables.

**Architecture:** Pure NumPy domain code in `src/gqteashmd/analysis/geometry.py` (formulas, statistics, table and report text), a thin stage `src/gqteashmd/stages/geometry_analysis.py` (reads `trajectories.json` and each `output.h5`, writes the files), a `[geometry]` input table (`config/schema.py:GeometrySection`), the stage appended to `default_pipeline` after `analysis` (`08_geometry/`).

**Tech Stack:** Python 3.12, NumPy, pydantic 2, h5py (inside `read_output_h5` only), pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-geometry-analysis-design.md` (owner-approved 2026-12-06; read it with this plan).

## Global Constraints

- Run every command in WSL: `wsl -d OracleLinux_9_5 --exec bash -lc 'source ~/miniforge3/etc/profile.d/conda.sh && conda activate gqteashmd-dev && cd /mnt/c/Users/ajc/OneDrive/gqteaSHMD && <command>'`. Edit files with LF line endings. Commit from WSL (pre-commit hooks run there), never `--no-verify`. Branch `feat/geometry-analysis` (exists; the spec is its first commit).
- End each commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Lint: `ruff format . && ruff check .` (line length 100); `mypy src` clean.
- `analysis/` imports only `core/`, `gqteashmd.__version__` and itself; NumPy only. `import gqteashmd.cli` must not import pyscf, geometric, h5py or scipy.
- Tests run with `-W error`: no NumPy RuntimeWarning (no `np.nanmean` on all-NaN slices; compute over finite masks).
- No test may compare BLAS/LAPACK results bit for bit; check new tests with `OPENBLAS_CORETYPE=SandyBridge`.
- Units in files: lengths angstrom, angles degrees; `output.h5` positions are bohr (`core/units.py:BOHR_IN_ANGSTROM`).
- Averages (mean, std, min, max) of `dihedral` and `pyramid` coordinates use the absolute value; per-record and per-hop files keep the signed value.
- Tables: `#` header lines, `# column <n> <name> [<units>]` per column, one `# <names>` line, then rows; integers `{:9d}`, floats `{:18.10e}`, text left-aligned to the column width; a missing number is `nan`, a missing text `-`.
- No other stage's version or fingerprint changes; `config.json` of an input without `[geometry]` stays byte-identical.
- Update CLAUDE.md and USER_MANUAL.md in the branch; after a USER_MANUAL change run `python tools/site/make_manual.py` and commit `docs/manual.html` and `docs/USER_MANUAL.md`.

## File structure

- Create `src/gqteashmd/analysis/geometry.py`: `Coordinate`, the four formulas, `coordinate_values`, `TrajectoryGeometry`, statistics, `MeanTable`, table formatting, `geometry_markdown`.
- Create `src/gqteashmd/stages/geometry_analysis.py`: `GeometryStage`.
- Modify `src/gqteashmd/config/schema.py`: `GeometrySection`, `ShmdConfig.geometry`, a serializer that leaves `geometry` out at `None`, the `[geometry]`-needs-`[dynamics]` rule.
- Modify `src/gqteashmd/cli.py`: the `init` template's commented `[geometry]` block.
- Modify `src/gqteashmd/stages/registry.py`: append `GeometryStage()`.
- Modify `src/gqteashmd/testing/pipelines.py`: `canned_geometry`.
- Tests: `tests/analysis/test_geometry.py`, `tests/config/test_geometry_section.py`, `tests/stages/test_geometry_stage.py`, `tests/stages/test_geometry_pipeline.py`, `tests/test_e2e_dynamics.py` (extended).
- Documents: `USER_MANUAL.md`, `CHANGELOG.md`, `CLAUDE.md`, `docs/manual.html`, `docs/USER_MANUAL.md`.

---

### Task 1: The coordinate formulas

**Files:**
- Create: `src/gqteashmd/analysis/geometry.py`
- Test: `tests/analysis/test_geometry.py`

**Interfaces:**
- Produces: `KINDS`, `N_ATOMS`, `UNITS`, `ABSOLUTE_KINDS`, `ZERO_SQUARED`, `AVERAGING_RULE`; `Coordinate(kind: str, name: str, atoms: tuple[int, ...])` (0-based atoms) with properties `column -> str` (`"bond.CC"`), `units -> str`, `absolute -> bool`; `coordinates_from_table(table: Mapping[str, Mapping[str, Sequence[int]]]) -> list[Coordinate]` (1-based input, order bond, angle, dihedral, pyramid, each in input order); `coordinate_values(positions_angstrom: np.ndarray, coordinates: Sequence[Coordinate]) -> np.ndarray` of shape `(n_records, n_coordinates)`.

- [ ] **Step 1: Write the failing tests**

`tests/analysis/test_geometry.py`:

```python
"""Internal coordinates (geometry analysis spec 2026-12-06, section 1)."""

import math

import numpy as np
import pytest

from gqteashmd.analysis import geometry
from gqteashmd.analysis.geometry import Coordinate, coordinate_values, coordinates_from_table


def _values(frame, kind, atoms):
    return coordinate_values(np.asarray([frame], dtype=float), [Coordinate(kind, "x", atoms)])[
        0, 0
    ]


def test_bond_along_an_axis():
    assert _values([[0, 0, 0], [0, 0, 1.5]], "bond", (0, 1)) == pytest.approx(1.5, abs=1e-14)


@pytest.mark.parametrize(
    ("c", "expected"), [([1.0, 0.0, 0.0], 90.0), ([0.0, -2.0, 0.0], 180.0), ([0, 1, 1], 45.0)]
)
def test_angle_at_the_middle_atom(c, expected):
    frame = [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], c]
    assert _values(frame, "angle", (0, 1, 2)) == pytest.approx(expected, abs=1e-12)


def _dihedral_frame(phi_deg):
    """a on +x of b, b at the origin, c on +z, d = c + (cos phi, sin phi, 0): torsion phi."""
    phi = math.radians(phi_deg)
    return [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [math.cos(phi), math.sin(phi), 1.0]]


@pytest.mark.parametrize("phi", [0.0, 60.0, -60.0, 120.0, 179.0, -179.0])
def test_dihedral_sign_and_value(phi):
    assert _values(_dihedral_frame(phi), "dihedral", (0, 1, 2, 3)) == pytest.approx(phi, abs=1e-10)


def test_dihedral_of_180_is_positive():
    assert _values(_dihedral_frame(180.0), "dihedral", (0, 1, 2, 3)) == pytest.approx(180.0)


TETRAHEDRAL = 54.73561031724535  # asin(sqrt(2/3)): the plane through the centre and two vertices


def test_pyramid_of_a_tetrahedral_centre_and_its_mirror_image():
    centre, c, d = [0.0, 0.0, 0.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]
    up = _values([centre, [1.0, 1.0, 1.0], c, d], "pyramid", (0, 1, 2, 3))
    down = _values([centre, [-1.0, -1.0, 1.0], c, d], "pyramid", (0, 1, 2, 3))
    assert up == pytest.approx(TETRAHEDRAL, abs=1e-10)
    assert down == pytest.approx(-TETRAHEDRAL, abs=1e-10)
    assert math.degrees(math.asin(math.sqrt(2.0 / 3.0))) == pytest.approx(TETRAHEDRAL)


def test_pyramid_of_a_planar_centre_is_zero():
    frame = [[0.0, 0.0, 0.0], [1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]]
    assert _values(frame, "pyramid", (0, 1, 2, 3)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("kind", "atoms", "frame"),
    [
        ("angle", (0, 1, 2), [[0, 0, 0], [0, 0, 0], [1, 0, 0]]),  # a zero-length arm
        ("dihedral", (0, 1, 2, 3), [[0, 0, -1], [0, 0, 0], [0, 0, 1], [1, 0, 1]]),  # a, b, c line
        ("dihedral", (0, 1, 2, 3), [[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 2]]),  # b, c, d line
        ("pyramid", (0, 1, 2, 3), [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]]),  # b on a
        ("pyramid", (0, 1, 2, 3), [[0, 0, 0], [0, 0, 1], [1, 0, 0], [2, 0, 0]]),  # a, c, d line
    ],
)
def test_undefined_values_are_nan(kind, atoms, frame):
    assert math.isnan(_values(frame, kind, atoms))


def test_values_do_not_change_under_rotation_and_translation():
    rng = np.random.default_rng(3)
    frame = rng.normal(size=(5, 3))
    coords = [
        Coordinate("bond", "b", (0, 1)),
        Coordinate("angle", "a", (0, 1, 2)),
        Coordinate("dihedral", "d", (0, 1, 2, 3)),
        Coordinate("pyramid", "p", (1, 0, 3, 4)),
    ]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:  # a proper rotation keeps the signs of dihedrals and pyramids
        q[:, 0] = -q[:, 0]
    moved = frame @ q.T + np.array([1.0, -2.0, 0.5])
    values = coordinate_values(np.stack([frame, moved]), coords)
    np.testing.assert_allclose(values[1], values[0], rtol=0, atol=1e-10)


def test_coordinates_from_table_order_and_zero_based_atoms():
    table = {
        "pyramid": {"C1": [1, 2, 3, 4]},
        "bond": {"CC": [1, 2], "CH": [1, 3]},
        "dihedral": {"twist": [3, 1, 2, 5]},
    }
    coords = coordinates_from_table(table)
    assert [c.column for c in coords] == ["bond.CC", "bond.CH", "dihedral.twist", "pyramid.C1"]
    assert coords[0].atoms == (0, 1) and coords[2].atoms == (2, 0, 1, 4)
    assert [c.units for c in coords] == ["angstrom", "angstrom", "degree", "degree"]
    assert [c.absolute for c in coords] == [False, False, True, True]


def test_an_atom_beyond_the_frame_is_a_value_error():
    with pytest.raises(ValueError, match="bond.x"):
        coordinate_values(np.zeros((1, 2, 3)), [Coordinate("bond", "x", (0, 2))])


def test_a_wrong_atom_count_is_a_value_error():
    with pytest.raises(ValueError, match="needs 3 atoms"):
        Coordinate("angle", "x", (0, 1))
    with pytest.raises(ValueError, match="unknown"):
        Coordinate("torsion", "x", (0, 1, 2, 3))
    assert geometry.N_ATOMS == {"bond": 2, "angle": 3, "dihedral": 4, "pyramid": 4}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/analysis/test_geometry.py -q -W error`
Expected: collection error, `ModuleNotFoundError: No module named 'gqteashmd.analysis.geometry'`.

- [ ] **Step 3: Write the implementation**

`src/gqteashmd/analysis/geometry.py`:

```python
"""Internal coordinates of trajectories (geometry analysis spec 2026-12-06, sections 1-2).

NumPy only; imports only `core/`, `gqteashmd.__version__` and itself (the `analysis/`
dependency rule). Positions in angstrom; lengths in angstrom, angles in degrees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

KINDS = ("bond", "angle", "dihedral", "pyramid")
N_ATOMS = {"bond": 2, "angle": 3, "dihedral": 4, "pyramid": 4}
UNITS = {"bond": "angstrom", "angle": "degree", "dihedral": "degree", "pyramid": "degree"}
ABSOLUTE_KINDS = ("dihedral", "pyramid")
# a length below 1e-12 angstrom (a squared norm below 1e-24) is zero: the value is undefined
ZERO_SQUARED = 1e-24
AVERAGING_RULE = "dihedral and pyramid averages use the absolute value"


@dataclass(frozen=True)
class Coordinate:
    """One named coordinate; `atoms` are 0-based indices into a frame."""

    kind: str
    name: str
    atoms: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.kind not in N_ATOMS:
            raise ValueError(f"unknown coordinate kind {self.kind!r} (one of {KINDS})")
        if len(self.atoms) != N_ATOMS[self.kind]:
            raise ValueError(
                f"{self.kind}.{self.name} needs {N_ATOMS[self.kind]} atoms, got {len(self.atoms)}"
            )

    @property
    def column(self) -> str:
        return f"{self.kind}.{self.name}"

    @property
    def units(self) -> str:
        return UNITS[self.kind]

    @property
    def absolute(self) -> bool:
        return self.kind in ABSOLUTE_KINDS


def coordinates_from_table(table: Mapping[str, Mapping[str, Sequence[int]]]) -> list[Coordinate]:
    """The `[geometry]` table ({kind: {name: 1-based atoms}}) as coordinates, in the order bond,
    angle, dihedral, pyramid, each kind in input order."""
    return [
        Coordinate(kind, name, tuple(int(a) - 1 for a in atoms))
        for kind in KINDS
        for name, atoms in table.get(kind, {}).items()
    ]


def _dot(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", u, w)


def _bond(p: np.ndarray, a: int, b: int) -> np.ndarray:
    return np.sqrt(_dot(p[:, b] - p[:, a], p[:, b] - p[:, a]))


def _angle(p: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    u, w = p[:, a] - p[:, b], p[:, c] - p[:, b]
    ok = (_dot(u, u) >= ZERO_SQUARED) & (_dot(w, w) >= ZERO_SQUARED)
    cross = np.cross(u, w)
    value = np.degrees(np.arctan2(np.sqrt(_dot(cross, cross)), _dot(u, w)))
    return np.where(ok, value, np.nan)


def _dihedral(p: np.ndarray, a: int, b: int, c: int, d: int) -> np.ndarray:
    b1, b2, b3 = p[:, b] - p[:, a], p[:, c] - p[:, b], p[:, d] - p[:, c]
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    ok = (_dot(n1, n1) >= ZERO_SQUARED) & (_dot(n2, n2) >= ZERO_SQUARED)
    y = np.sqrt(_dot(b2, b2)) * _dot(b1, n2)
    value = np.degrees(np.arctan2(y, _dot(n1, n2)))
    value = np.where(value <= -180.0, value + 360.0, value)  # (-180, 180]
    return np.where(ok, value, np.nan)


def _pyramid(p: np.ndarray, a: int, b: int, c: int, d: int) -> np.ndarray:
    r = p[:, b] - p[:, a]
    n = np.cross(p[:, c] - p[:, a], p[:, d] - p[:, a])
    rr, nn = _dot(r, r), _dot(n, n)
    ok = (rr >= ZERO_SQUARED) & (nn >= ZERO_SQUARED)
    sine = _dot(r, n) / np.sqrt(np.where(ok, rr * nn, 1.0))
    value = np.degrees(np.arcsin(np.clip(sine, -1.0, 1.0)))
    return np.where(ok, value, np.nan)


_FORMULAS = {"bond": _bond, "angle": _angle, "dihedral": _dihedral, "pyramid": _pyramid}


def coordinate_values(
    positions_angstrom: np.ndarray, coordinates: Sequence[Coordinate]
) -> np.ndarray:
    """(n_records, n_coordinates): every coordinate at every frame of (n_records, n_atoms, 3)."""
    p = np.asarray(positions_angstrom, dtype=float)
    if p.ndim != 3 or p.shape[2] != 3:
        raise ValueError(f"positions must have shape (n_records, n_atoms, 3), not {p.shape}")
    for c in coordinates:
        if max(c.atoms) >= p.shape[1] or min(c.atoms) < 0:
            raise ValueError(
                f"{c.column}: atom {max(c.atoms) + 1} does not exist in a frame of "
                f"{p.shape[1]} atoms"
            )
    out = np.empty((p.shape[0], len(coordinates)))
    for j, c in enumerate(coordinates):
        out[:, j] = _FORMULAS[c.kind](p, *c.atoms)
    return out
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/analysis/test_geometry.py -q -W error && OPENBLAS_CORETYPE=SandyBridge pytest tests/analysis/test_geometry.py -q -W error`
Expected: all pass both times.

- [ ] **Step 5: Lint, types, commit**

```bash
ruff format . && ruff check . && mypy src
git add src/gqteashmd/analysis/geometry.py tests/analysis/test_geometry.py
git commit -m "feat: internal coordinate formulas for the geometry analysis" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Statistics, tables and the report text

**Files:**
- Modify: `src/gqteashmd/analysis/geometry.py` (append)
- Test: `tests/analysis/test_geometry.py` (append)

**Interfaces:**
- Consumes: Task 1's `Coordinate`, `AVERAGING_RULE`.
- Produces:
  - `TrajectoryGeometry(task: str, outcome: str, time_fs, grid_step, ticks, active, hop_from, hop_to, values)` (frozen; arrays of one trajectory's records; `values` `(n_records, n_coordinates)`), method `output_rows(output_every: int) -> np.ndarray` (bool mask: `ticks == 0` and `grid_step % output_every == 0`).
  - `averaged(values: np.ndarray, coordinates) -> np.ndarray` (copy, absolute value on dihedral/pyramid columns).
  - `column_statistics(values, coordinates) -> dict[str, dict[str, float]]` (`{column: {"mean", "std", "min", "max"}}`, finite values only, NaN when none).
  - `MeanTable(time_fs, n, mean, std)` and `ensemble_mean(trajectories, coordinates, *, output_every: int, dt_fs: float) -> MeanTable`.
  - `hop_label(labels, i, j) -> str`, `hop_statistics(trajectories, coordinates, labels) -> dict[str, dict]` (`{"S1->S0": {"n": int, "coordinates": {column: stats}}}`, keys sorted).
  - `state_statistics(trajectories, coordinates, labels, *, output_every: int) -> dict[str, dict]` (`{label: {"n_times": int, "coordinates": {column: {"mean", "std"}}}}`, every label in order).
  - `undefined_counts(trajectories, coordinates) -> dict[str, int]`.
  - `format_table(preamble, columns, rows) -> str`; `format_geometry_dat(trajectories, coordinates, labels, preamble) -> str`; `format_hops_dat(...) -> str`; `format_mean_dat(mean: MeanTable, coordinates, preamble) -> str`.
  - `geometry_markdown(summary: Mapping[str, Any], mean: MeanTable | None) -> str`; `TABLE_ROWS = 25`.

- [ ] **Step 1: Write the failing tests** (append to `tests/analysis/test_geometry.py`)

```python
from gqteashmd.analysis.geometry import (  # noqa: E402
    MeanTable,
    TrajectoryGeometry,
    column_statistics,
    ensemble_mean,
    format_geometry_dat,
    format_hops_dat,
    format_mean_dat,
    geometry_markdown,
    hop_statistics,
    state_statistics,
    undefined_counts,
)

LABELS = ["S0", "S1", "S2"]
COORDS = [Coordinate("bond", "b", (0, 1)), Coordinate("dihedral", "d", (0, 1, 2, 3))]


def _traj(task, values, active, *, hops=(), grid=None, ticks=None, outcome="finished"):
    n = len(values)
    grid = np.arange(n) if grid is None else np.asarray(grid)
    ticks = np.zeros(n, dtype=int) if ticks is None else np.asarray(ticks)
    hop_from = np.full(n, -1)
    hop_to = np.full(n, -1)
    for r in hops:
        hop_from[r], hop_to[r] = active[r - 1], active[r]
    return TrajectoryGeometry(
        task=task,
        outcome=outcome,
        time_fs=(grid + ticks / 8) * 0.5,
        grid_step=grid,
        ticks=ticks,
        active=np.asarray(active),
        hop_from=hop_from,
        hop_to=hop_to,
        values=np.asarray(values, dtype=float),
    )


def test_statistics_use_the_absolute_value_of_dihedrals_only():
    stats = column_statistics(np.array([[-1.0, -30.0], [3.0, 90.0]]), COORDS)
    assert stats["bond.b"] == {"mean": 1.0, "std": 2.0, "min": -1.0, "max": 3.0}
    assert stats["dihedral.d"] == {"mean": 60.0, "std": 30.0, "min": 30.0, "max": 90.0}


def test_statistics_leave_out_nan_and_give_nan_without_values():
    stats = column_statistics(np.array([[1.0, np.nan], [3.0, np.nan]]), COORDS)
    assert stats["bond.b"]["mean"] == 2.0
    assert all(math.isnan(v) for v in stats["dihedral.d"].values())
    empty = column_statistics(np.empty((0, 2)), COORDS)
    assert math.isnan(empty["bond.b"]["mean"])


def test_ensemble_mean_counts_the_trajectories_still_running_and_skips_substeps():
    a = _traj("a", [[1.0, 10.0], [2.0, -20.0], [3.0, 30.0]], [1, 1, 0])
    # b: a substep record (grid 0, ticks 4) and a lost end after grid 1
    b = _traj("b", [[5.0, 40.0], [9.0, 99.0], [6.0, -50.0]], [1, 1, 1], grid=[0, 0, 1], ticks=[0, 4, 0])
    table = ensemble_mean([a, b], COORDS, output_every=1, dt_fs=0.5)
    np.testing.assert_array_equal(table.time_fs, [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(table.n, [2, 2, 1])
    np.testing.assert_allclose(table.mean[:, 0], [3.0, 4.0, 3.0])
    np.testing.assert_allclose(table.mean[:, 1], [25.0, 35.0, 30.0])  # |-20| and |-50|
    np.testing.assert_allclose(table.std[:, 0], [2.0, 2.0, 0.0])


def test_ensemble_mean_follows_output_every():
    a = _traj("a", [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], [1, 1, 1])
    table = ensemble_mean([a], COORDS, output_every=2, dt_fs=0.5)
    np.testing.assert_array_equal(table.time_fs, [0.0, 1.0])


def test_hop_and_state_statistics():
    a = _traj("a", [[1.0, 0.0], [2.0, -10.0], [3.0, 20.0]], [2, 1, 0], hops=(1, 2))
    b = _traj("b", [[1.0, 0.0], [4.0, 30.0]], [2, 1], hops=(1,), outcome="overlap_failure")
    hops = hop_statistics([a, b], COORDS, LABELS)
    assert list(hops) == ["S1->S0", "S2->S1"]
    assert hops["S2->S1"]["n"] == 2
    assert hops["S2->S1"]["coordinates"]["bond.b"]["mean"] == 3.0
    assert hops["S2->S1"]["coordinates"]["dihedral.d"]["mean"] == 20.0
    states = state_statistics([a, b], COORDS, LABELS, output_every=1)
    assert list(states) == LABELS
    assert [states[s]["n_times"] for s in LABELS] == [1, 2, 2]
    assert states["S1"]["coordinates"]["bond.b"] == {"mean": 3.0, "std": 1.0}


def test_undefined_counts():
    a = _traj("a", [[1.0, np.nan], [np.nan, np.nan]], [1, 1])
    assert undefined_counts([a], COORDS) == {"bond.b": 1, "dihedral.d": 2}


def _data_rows(text):
    return [line.split() for line in text.splitlines() if not line.startswith("#")]


def test_geometry_dat_columns_and_rows():
    a = _traj("traj_00000", [[1.0, -10.0], [2.0, np.nan]], [2, 1], hops=(1,))
    text = format_geometry_dat([a], COORDS, LABELS, ["test preamble"])
    assert "# test preamble" in text
    assert "# column 6 bond.b [angstrom]" in text and "# column 7 dihedral.d [degree]" in text
    assert "dihedral and pyramid values are signed" in text
    rows = _data_rows(text)
    assert [len(r) for r in rows] == [7, 7]
    assert rows[0][0] == "traj_00000" and rows[0][2] == "S2" and rows[0][4] == "-"
    assert rows[1][4] == "S2->S1" and rows[1][6] == "nan"
    assert float(rows[0][6]) == -10.0 and float(rows[0][3]) == 2.0


def test_hops_and_mean_tables():
    a = _traj("traj_00000", [[1.0, -10.0], [2.0, -40.0]], [2, 1], hops=(1,), outcome="overlap_failure")
    hops = _data_rows(format_hops_dat([a], COORDS, LABELS, []))
    assert hops == [["traj_00000", f"{0.5:18.10e}".strip(), "S2", "S1", "overlap_failure",
                     f"{2.0:18.10e}".strip(), f"{-40.0:18.10e}".strip()]]
    table = ensemble_mean([a], COORDS, output_every=1, dt_fs=0.5)
    text = format_mean_dat(table, COORDS, [])
    assert geometry.AVERAGING_RULE in text
    assert "# column 3 mean.bond.b [angstrom]" in text and "# column 6 std.dihedral.d [degree]" in text
    rows = _data_rows(text)
    assert [len(r) for r in rows] == [6, 6] and rows[1][1] == "1"
    assert float(rows[1][4]) == 40.0  # the absolute value


def test_geometry_markdown_lists_the_sections_and_marks_missing_values():
    a = _traj("a", [[1.0, -10.0], [2.0, np.nan]], [2, 1], hops=(1,))
    table = ensemble_mean([a], COORDS, output_every=1, dt_fs=0.5)
    summary = {
        "coordinates": [
            {"kind": "bond", "name": "b", "atoms": [1, 2], "units": "angstrom"},
            {"kind": "dihedral", "name": "d", "atoms": [1, 2, 3, 4], "units": "degree"},
        ],
        "used": ["a"],
        "skipped": [{"task": "traj_00001", "reason": "no output.h5"}],
        "n_undefined": undefined_counts([a], COORDS),
        "hops": hop_statistics([a], COORDS, LABELS),
        "states": state_statistics([a], COORDS, LABELS, output_every=1),
        "averages": geometry.AVERAGING_RULE,
        "stage_failed": False,
        "error": None,
    }
    text = geometry_markdown(summary, table)
    for heading in ("# Geometry analysis", "## Coordinates", "## Trajectories", "## Hops",
                    "## Active states", "## Ensemble mean"):
        assert heading in text
    assert "traj_00001: no output.h5" in text and "dihedral.d: 1" in text
    assert "| S2->S1 | 1 |" in text and " - " in text


def test_geometry_markdown_of_a_stop():
    summary = {"coordinates": [], "used": [], "skipped": [], "n_undefined": {}, "hops": {},
               "states": {}, "averages": geometry.AVERAGING_RULE, "stage_failed": True,
               "error": "no selected trajectory has records"}
    text = geometry_markdown(summary, None)
    assert "no selected trajectory has records" in text and "## Ensemble mean" not in text


def test_the_ensemble_table_in_the_report_has_at_most_25_rows():
    a = _traj("a", [[float(k), 0.0] for k in range(100)], [1] * 100)
    table = ensemble_mean([a], COORDS, output_every=1, dt_fs=0.5)
    summary = {"coordinates": [], "used": ["a"], "skipped": [], "n_undefined": {}, "hops": {},
               "states": {}, "averages": geometry.AVERAGING_RULE, "stage_failed": False,
               "error": None}
    text = geometry_markdown(summary, table)
    section = text.split("## Ensemble mean")[1]
    rows = [line for line in section.splitlines() if line.startswith("| ") and "time_fs" not in line]
    assert len(rows) == 25 and rows[-1].startswith("| 49.5 |")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/analysis/test_geometry.py -q -W error`
Expected: `ImportError: cannot import name 'MeanTable'`.

- [ ] **Step 3: Append the implementation** to `src/gqteashmd/analysis/geometry.py` (add `import math` and `from typing import Any` to the imports at the top)

```python
TABLE_ROWS = 25
_FLOAT = "{:18.10e}"
_INT = "{:9d}"
_SIGNED = "dihedral and pyramid values are signed"


@dataclass(frozen=True)
class TrajectoryGeometry:
    """The records of one trajectory: its datasets and the coordinate values per record."""

    task: str
    outcome: str
    time_fs: np.ndarray
    grid_step: np.ndarray
    ticks: np.ndarray
    active: np.ndarray
    hop_from: np.ndarray
    hop_to: np.ndarray
    values: np.ndarray

    def output_rows(self, output_every: int) -> np.ndarray:
        """The full-step records at the output times (substep records left out)."""
        mask: np.ndarray = (self.ticks == 0) & (self.grid_step % output_every == 0)
        return mask


def averaged(values: np.ndarray, coordinates: Sequence[Coordinate]) -> np.ndarray:
    """A copy of `values` with the absolute value on the dihedral and pyramid columns."""
    out = np.array(values, dtype=float).reshape(-1, len(coordinates))
    for j, c in enumerate(coordinates):
        if c.absolute:
            out[:, j] = np.abs(out[:, j])
    return out


def _stats(column: np.ndarray) -> dict[str, float]:
    finite = column[np.isfinite(column)]
    if finite.size == 0:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan}
    return {
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def column_statistics(
    values: np.ndarray, coordinates: Sequence[Coordinate]
) -> dict[str, dict[str, float]]:
    """Mean, std (ddof 0), min and max of each coordinate over the finite values (the absolute
    value for dihedrals and pyramids); NaN when a coordinate has no finite value."""
    a = averaged(values, coordinates)
    return {c.column: _stats(a[:, j]) for j, c in enumerate(coordinates)}


@dataclass(frozen=True)
class MeanTable:
    time_fs: np.ndarray  # (G,)
    n: np.ndarray  # (G,) trajectories with a record at that time
    mean: np.ndarray  # (G, k)
    std: np.ndarray  # (G, k)


def ensemble_mean(
    trajectories: Sequence[TrajectoryGeometry],
    coordinates: Sequence[Coordinate],
    *,
    output_every: int,
    dt_fs: float,
) -> MeanTable:
    """At each output time, the mean and std of each coordinate over the trajectories with a
    full-step record there (the last one if a grid step repeats)."""
    per_step: dict[int, list[np.ndarray]] = {}
    for t in trajectories:
        rows = t.output_rows(output_every)
        values = averaged(t.values[rows], coordinates)
        last: dict[int, np.ndarray] = {}
        for step, row in zip(t.grid_step[rows].tolist(), values, strict=True):
            last[int(step)] = row
        for step, row in last.items():
            per_step.setdefault(step, []).append(row)
    steps = sorted(per_step)
    k = len(coordinates)
    mean = np.full((len(steps), k), np.nan)
    std = np.full((len(steps), k), np.nan)
    n = np.zeros(len(steps), dtype=int)
    for g, step in enumerate(steps):
        block = np.stack(per_step[step])
        n[g] = block.shape[0]
        for j in range(k):
            stats = _stats(block[:, j])
            mean[g, j], std[g, j] = stats["mean"], stats["std"]
    return MeanTable(np.asarray(steps, dtype=float) * dt_fs, n, mean, std)


def hop_label(labels: Sequence[str], i: int, j: int) -> str:
    return f"{labels[i]}->{labels[j]}"


def hop_statistics(
    trajectories: Sequence[TrajectoryGeometry],
    coordinates: Sequence[Coordinate],
    labels: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Per hop type, the number of accepted hops and the statistics at the hop records."""
    groups: dict[str, list[np.ndarray]] = {}
    for t in trajectories:
        for r in np.flatnonzero(t.hop_to >= 0):
            key = hop_label(labels, int(t.hop_from[r]), int(t.hop_to[r]))
            groups.setdefault(key, []).append(t.values[r])
    return {
        key: {
            "n": len(groups[key]),
            "coordinates": column_statistics(np.stack(groups[key]), coordinates),
        }
        for key in sorted(groups)
    }


def state_statistics(
    trajectories: Sequence[TrajectoryGeometry],
    coordinates: Sequence[Coordinate],
    labels: Sequence[str],
    *,
    output_every: int,
) -> dict[str, dict[str, Any]]:
    """Per active state, the output times spent in it and the mean and std there."""
    blocks: dict[str, list[np.ndarray]] = {label: [] for label in labels}
    for t in trajectories:
        for r in np.flatnonzero(t.output_rows(output_every)):
            blocks[labels[int(t.active[r])]].append(t.values[r])
    out: dict[str, dict[str, Any]] = {}
    for label in labels:
        rows = blocks[label]
        block = np.stack(rows) if rows else np.empty((0, len(coordinates)))
        stats = column_statistics(block, coordinates)
        out[label] = {
            "n_times": len(rows),
            "coordinates": {c: {"mean": s["mean"], "std": s["std"]} for c, s in stats.items()},
        }
    return out


def undefined_counts(
    trajectories: Sequence[TrajectoryGeometry], coordinates: Sequence[Coordinate]
) -> dict[str, int]:
    """The number of records at which each coordinate is undefined (NaN)."""
    return {
        c.column: int(sum(int(np.count_nonzero(~np.isfinite(t.values[:, j]))) for t in trajectories))
        for j, c in enumerate(coordinates)
    }


def _shown(value: Any) -> str:
    return "-" if value is None or value == "" else str(value)


def format_table(
    preamble: Sequence[str],
    columns: Sequence[tuple[str, str, str]],
    rows: Sequence[Sequence[Any]],
) -> str:
    """A space-delimited table: `columns` are (name, units, kind) with kind "text", "int" or
    "float"; text is left-aligned to its column width, a missing text is `-`."""
    widths = [
        max([len(name)] + [len(_shown(r[i])) for r in rows]) if kind == "text" else 0
        for i, (name, _, kind) in enumerate(columns)
    ]
    lines = [f"# {line}" for line in preamble]
    lines += [f"# column {i} {name} [{units}]" for i, (name, units, _) in enumerate(columns, 1)]
    lines.append("# " + " ".join(name for name, _, _ in columns))
    for row in rows:
        fields = []
        for value, (_, _, kind), width in zip(row, columns, widths, strict=True):
            if kind == "text":
                fields.append(_shown(value).ljust(width))
            elif kind == "int":
                fields.append(_INT.format(int(value)))
            else:
                fields.append(_FLOAT.format(float(value)))
        lines.append(" ".join(fields))
    return "\n".join(lines) + "\n"


def _coordinate_columns(coordinates: Sequence[Coordinate]) -> list[tuple[str, str, str]]:
    return [(c.column, c.units, "float") for c in coordinates]


def format_geometry_dat(
    trajectories: Sequence[TrajectoryGeometry],
    coordinates: Sequence[Coordinate],
    labels: Sequence[str],
    preamble: Sequence[str],
) -> str:
    """geometry.dat: one row per record of every trajectory."""
    columns = [
        ("task", "-", "text"),
        ("time_fs", "fs", "float"),
        ("active", "label", "text"),
        ("active_state", "state index (0 = S0)", "float"),
        ("hop", "from->to", "text"),
        *_coordinate_columns(coordinates),
    ]
    rows = []
    for t in trajectories:
        for r in range(t.values.shape[0]):
            active = int(t.active[r])
            hop = hop_label(labels, int(t.hop_from[r]), int(t.hop_to[r])) if t.hop_to[r] >= 0 else "-"
            rows.append(
                (t.task, t.time_fs[r], labels[active], float(active), hop, *t.values[r].tolist())
            )
    return format_table([*preamble, "one row per record of every trajectory", _SIGNED], columns, rows)


def format_hops_dat(
    trajectories: Sequence[TrajectoryGeometry],
    coordinates: Sequence[Coordinate],
    labels: Sequence[str],
    preamble: Sequence[str],
) -> str:
    """geometry_hops.dat: one row per accepted hop, the coordinates at the hop record."""
    columns = [
        ("task", "-", "text"),
        ("time_fs", "fs", "float"),
        ("from", "label", "text"),
        ("to", "label", "text"),
        ("outcome", "-", "text"),
        *_coordinate_columns(coordinates),
    ]
    rows = [
        (
            t.task,
            t.time_fs[r],
            labels[int(t.hop_from[r])],
            labels[int(t.hop_to[r])],
            t.outcome,
            *t.values[r].tolist(),
        )
        for t in trajectories
        for r in np.flatnonzero(t.hop_to >= 0)
    ]
    text = ["one row per accepted hop: the geometry of the hop record", _SIGNED]
    return format_table([*preamble, *text], columns, rows)


def format_mean_dat(
    mean: MeanTable, coordinates: Sequence[Coordinate], preamble: Sequence[str]
) -> str:
    """geometry_mean.dat: the ensemble mean and std at each output time."""
    columns: list[tuple[str, str, str]] = [("time_fs", "fs", "float"), ("n", "-", "int")]
    for c in coordinates:
        columns += [(f"mean.{c.column}", c.units, "float"), (f"std.{c.column}", c.units, "float")]
    rows = []
    for g in range(mean.time_fs.shape[0]):
        pairs = [x for j in range(len(coordinates)) for x in (mean.mean[g, j], mean.std[g, j])]
        rows.append((mean.time_fs[g], int(mean.n[g]), *pairs))
    text = [
        "n = trajectories with a full-step record at that time; std with ddof 0",
        AVERAGING_RULE,
    ]
    return format_table([*preamble, *text], columns, rows)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    x = float(value)
    return f"{x:.4g}" if math.isfinite(x) else "-"


def _pm(stats: Mapping[str, Any]) -> str:
    return f"{_fmt(stats.get('mean'))} ± {_fmt(stats.get('std'))}"


def geometry_markdown(summary: Mapping[str, Any], mean: MeanTable | None) -> str:
    """report.md of the geometry stage."""
    columns = [f"{c['kind']}.{c['name']}" for c in summary["coordinates"]]
    lines = ["# Geometry analysis", "", "## Coordinates"]
    for c in summary["coordinates"]:
        atoms = ", ".join(str(a) for a in c["atoms"])
        lines.append(f"- {c['kind']}.{c['name']}: atoms {atoms} ({c['units']})")
    if not summary["coordinates"]:
        lines.append("none")
    lines += ["", f"Averages: {summary['averages']}.", "", "## Trajectories"]
    lines.append(f"- used: {len(summary['used'])}")
    skipped = summary["skipped"]
    lines.append("- skipped: " + ("none" if not skipped else str(len(skipped))))
    lines += [f"  - {s['task']}: {s['reason']}" for s in skipped]
    undefined = {k: v for k, v in summary["n_undefined"].items() if v}
    if undefined:
        lines.append("- undefined values: " + ", ".join(f"{k}: {v}" for k, v in undefined.items()))
    if summary["stage_failed"]:
        lines += ["", "## Stopped", str(summary["error"])]
        return "\n".join(lines) + "\n"
    header = "| " + " | ".join(columns) + " |"
    rule = "|" + "---|" * len(columns)
    lines += ["", "## Hops (mean ± std at the hop records)", ""]
    if summary["hops"]:
        lines += ["| hop | n " + header, "|---|---" + rule]
        for key, block in summary["hops"].items():
            cells = " | ".join(_pm(block["coordinates"][c]) for c in columns)
            lines.append(f"| {key} | {block['n']} | {cells} |")
    else:
        lines.append("no hop")
    lines += ["", "## Active states (mean ± std over the output times)", ""]
    lines += ["| state | n_times " + header, "|---|---" + rule]
    for label, block in summary["states"].items():
        cells = " | ".join(_pm(block["coordinates"][c]) for c in columns)
        lines.append(f"| {label} | {block['n_times']} | {cells} |")
    if mean is not None and mean.time_fs.shape[0]:
        size = mean.time_fs.shape[0]
        index = np.unique(np.linspace(0, size - 1, min(size, TABLE_ROWS)).round().astype(int))
        lines += ["", "## Ensemble mean (mean ± std over the running trajectories)", ""]
        lines += ["| time_fs | n " + header, "|---|---" + rule]
        for g in index:
            cells = " | ".join(
                _pm({"mean": mean.mean[g, j], "std": mean.std[g, j]}) for j in range(len(columns))
            )
            lines.append(f"| {_fmt(mean.time_fs[g])} | {int(mean.n[g])} | {cells} |")
    lines += [
        "",
        "Files: geometry.dat, geometry_hops.dat, geometry_mean.dat, geometry.json.",
    ]
    return "\n".join(lines) + "\n"
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/analysis/test_geometry.py -q -W error && OPENBLAS_CORETYPE=SandyBridge pytest tests/analysis/test_geometry.py -q -W error`
Expected: all pass. If `test_hops_and_mean_tables`'s literal comparison of formatted numbers fails only on spacing, compare `float(...)` of the fields instead (the requirement is the values and the field count).

- [ ] **Step 5: Lint, types, commit**

```bash
ruff format . && ruff check . && mypy src
git add src/gqteashmd/analysis/geometry.py tests/analysis/test_geometry.py
git commit -m "feat: geometry statistics, tables and report text" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: The `[geometry]` input table

**Files:**
- Modify: `src/gqteashmd/config/schema.py` (new `GeometrySection` before `class ShmdConfig`; field `geometry`; serializer; rule in `_consistent`)
- Modify: `src/gqteashmd/cli.py` (the `init` template, after the commented `[analysis]` block, before its closing `"""`)
- Test: `tests/config/test_geometry_section.py`

**Interfaces:**
- Produces: `config.schema.GeometrySection` with fields `bond`, `angle`, `dihedral`, `pyramid`: `dict[str, list[StrictInt]]` (default `{}`); `ShmdConfig.geometry: GeometrySection | None = None`; `GeometrySection.model_dump(mode="json")` is `{kind: {name: [1-based atoms]}}` (input order preserved).

- [ ] **Step 1: Write the failing tests**

`tests/config/test_geometry_section.py`:

```python
"""The [geometry] input table (geometry analysis spec 2026-12-06, section 1)."""

import pytest

from gqteashmd.config.loader import load_config, write_snapshot
from gqteashmd.errors import ConfigError

ELECTRONIC = '[electronic]\nmethod = "tda"\nbasis = "sto-3g"\nfunctional = "hf"\nsinglets = 3\n'
DYNAMICS = "[dynamics]\ntmax_fs = 2.0\ndt_fs = 0.5\n"


def _load(tmp_path, write_input, geometry, dynamics=DYNAMICS):
    return load_config(write_input(tmp_path, extra=ELECTRONIC + dynamics + geometry)).config


def test_a_valid_table_keeps_the_input_order(tmp_path, write_input):
    cfg = _load(
        tmp_path,
        write_input,
        "[geometry]\nbond.OH2 = [1, 3]\nbond.OH1 = [1, 2]\nangle.HOH = [2, 1, 3]\n",
    )
    assert cfg.geometry is not None
    assert cfg.geometry.model_dump(mode="json") == {
        "bond": {"OH2": [1, 3], "OH1": [1, 2]},
        "angle": {"HOH": [2, 1, 3]},
        "dihedral": {},
        "pyramid": {},
    }


@pytest.mark.parametrize(
    ("geometry", "message"),
    [
        ("[geometry]\nbond.x = [1, 2, 3]\n", "geometry.bond.x needs 2 atom numbers, got 3"),
        ("[geometry]\nangle.x = [1, 2]\n", "geometry.angle.x needs 3 atom numbers, got 2"),
        ("[geometry]\ndihedral.x = [0, 1, 2, 3]\n", "atom numbers start at 1"),
        ("[geometry]\npyramid.x = [1, 2, 2, 3]\n", "an atom appears twice"),
        ('[geometry]\nbond."C C" = [1, 2]\n', "may contain only letters, digits, _ and -"),
        ("[geometry]\n", "lists no coordinate"),
        ("[geometry]\ntorsion.x = [1, 2, 3, 4]\n", "torsion"),
        ("[geometry]\nbond.x = [1, true]\n", "bond"),
    ],
)
def test_input_errors(tmp_path, write_input, geometry, message):
    with pytest.raises(ConfigError, match=message):
        _load(tmp_path, write_input, geometry)


def test_several_errors_are_reported_at_once(tmp_path, write_input):
    with pytest.raises(ConfigError) as info:
        _load(tmp_path, write_input, "[geometry]\nbond.a = [1]\nangle.b = [1, 1, 2]\n")
    text = str(info.value)
    assert "geometry.bond.a needs 2" in text and "geometry.angle.b: an atom appears twice" in text


def test_geometry_needs_a_dynamics_table(tmp_path, write_input):
    with pytest.raises(ConfigError, match=r"\[geometry\] needs a \[dynamics\] table"):
        _load(tmp_path, write_input, "[geometry]\nbond.x = [1, 2]\n", dynamics="")


def test_the_snapshot_without_geometry_has_no_geometry_key(tmp_path, write_input):
    path = write_input(tmp_path, extra=ELECTRONIC + DYNAMICS)
    loaded = load_config(path)
    write_snapshot(loaded, tmp_path / "config.json")
    assert '"geometry"' not in (tmp_path / "config.json").read_text()


def test_the_snapshot_with_geometry_round_trips(tmp_path, write_input):
    from gqteashmd.config.loader import load_snapshot

    path = write_input(tmp_path, extra=ELECTRONIC + DYNAMICS + "[geometry]\nbond.x = [1, 2]\n")
    loaded = load_config(path)
    write_snapshot(loaded, tmp_path / "config.json")
    again = load_snapshot(tmp_path / "config.json").config
    assert again.geometry == loaded.config.geometry


def test_the_init_template_mentions_geometry():
    from gqteashmd import cli

    assert "# [geometry]" in cli.TEMPLATE
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/config/test_geometry_section.py -q -W error`
Expected: failures (`geometry` is an unknown top-level key: `Extra inputs are not permitted`).

- [ ] **Step 3: Write the implementation**

In `src/gqteashmd/config/schema.py`, add `StrictInt` to the `pydantic` import and `import re` if missing, then before `class ShmdConfig`:

```python
_GEOMETRY_NAME = re.compile(r"[A-Za-z0-9_-]+")
_GEOMETRY_ATOMS = {"bond": 2, "angle": 3, "dihedral": 4, "pyramid": 4}


class GeometrySection(_Section):
    """[geometry] (geometry analysis spec 2026-12-06, section 1): named internal coordinates by
    1-based atom numbers. Meanings: USER_MANUAL.md section 4."""

    bond: dict[str, list[StrictInt]] = Field(default_factory=dict)
    angle: dict[str, list[StrictInt]] = Field(default_factory=dict)
    dihedral: dict[str, list[StrictInt]] = Field(default_factory=dict)
    pyramid: dict[str, list[StrictInt]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _coordinates(self) -> GeometrySection:
        problems: list[str] = []
        total = 0
        for kind, n in _GEOMETRY_ATOMS.items():
            for name, atoms in getattr(self, kind).items():
                total += 1
                label = f"geometry.{kind}.{name}"
                if not _GEOMETRY_NAME.fullmatch(name):
                    problems.append(f"{label}: the name may contain only letters, digits, _ and -")
                if len(atoms) != n:
                    problems.append(f"{label} needs {n} atom numbers, got {len(atoms)}")
                if any(a < 1 for a in atoms):
                    problems.append(f"{label}: atom numbers start at 1 (got {atoms})")
                if len(set(atoms)) != len(atoms):
                    problems.append(f"{label}: an atom appears twice ({atoms})")
        if total == 0:
            problems.append(
                "[geometry] lists no coordinate; add one (e.g. bond.CC = [1, 2]) or remove the table"
            )
        if problems:
            raise ValueError("; ".join(problems))
        return self
```

In `class ShmdConfig`, after `analysis: AnalysisSection = ...`:

```python
    geometry: GeometrySection | None = None

    @model_serializer(mode="wrap")
    def _leave_out_absent_geometry(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """No `geometry` key without the table, so config.json of an input written before the
        table existed stays byte-identical (a missing key loads as None)."""
        dumped: dict[str, Any] = handler(self)
        if self.geometry is None:
            dumped.pop("geometry", None)
        return dumped
```

In `_consistent`, before `if problems:`:

```python
        if self.geometry is not None and self.dynamics is None:
            problems.append(
                "[geometry] needs a [dynamics] table: the geometry analysis reads the trajectories"
            )
```

In `src/gqteashmd/cli.py`, the `init` template ends with the commented `[analysis]` block; insert before the closing `"""` (keep the last line `# exclude_energy_jumps = false` and add):

```text

# [geometry]                         # optional; internal coordinates of every trajectory
# bond.CC        = [1, 2]            # atom numbers as in the XYZ file (1-based)
# angle.HCC      = [3, 1, 2]
# dihedral.twist = [3, 1, 2, 5]      # signed, (-180, 180] degrees
# pyramid.C1     = [1, 2, 3, 4]      # centre atom first, then its three neighbours
```

- [ ] **Step 4: Run the tests**

Run: `pytest tests/config tests/test_cli.py -q -W error -m "not slow and not pyscf"`
Expected: all pass (the existing config and CLI tests unchanged).

- [ ] **Step 5: Lint, types, commit**

```bash
ruff format . && ruff check . && mypy src
git add src/gqteashmd/config/schema.py src/gqteashmd/cli.py tests/config/test_geometry_section.py
git commit -m "feat: the [geometry] input table" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: The `geometry` stage

**Files:**
- Create: `src/gqteashmd/stages/geometry_analysis.py`
- Modify: `src/gqteashmd/stages/registry.py` (append `GeometryStage()` after `AnalysisStage()`)
- Modify: `src/gqteashmd/testing/pipelines.py` (add `canned_geometry`)
- Test: `tests/stages/test_geometry_stage.py`

**Interfaces:**
- Consumes: Task 1/2 `analysis.geometry` (`coordinates_from_table`, `coordinate_values`, `TrajectoryGeometry`, `ensemble_mean`, `hop_statistics`, `state_statistics`, `undefined_counts`, `format_geometry_dat`, `format_hops_dat`, `format_mean_dat`, `geometry_markdown`, `AVERAGING_RULE`); Task 3 `ShmdConfig.geometry`; `excite.artifacts.read_trajectories_json`; `trajectory.store.read_output_h5` (`TrajectoryData`: `labels`, `outcome`, `n_records`, `data[name]`); `analysis.report.json_safe`.
- Produces: `GeometryStage` (`name = "geometry"`, `version = 1`); `TASK = "geometry"`; `FILES = ("geometry.dat", "geometry_hops.dat", "geometry_mean.dat", "geometry.json", "report.md")`; `testing.pipelines.canned_geometry(config) -> list[Stage]`.

- [ ] **Step 1: Write the failing tests**

`tests/stages/test_geometry_stage.py`:

```python
"""GeometryStage on synthetic output.h5 files, called directly (no orchestrator)."""

import json

import numpy as np
import pytest

from gqteashmd.config.loader import load_config
from gqteashmd.core.units import ANGSTROM_TO_BOHR, AU_TIME_IN_FS
from gqteashmd.errors import StageFailedError, TaskError
from gqteashmd.project.layout import ProjectLayout
from gqteashmd.stages.base import StageContext
from gqteashmd.stages.geometry_analysis import GeometryStage
from gqteashmd.testing import canned_lvc
from gqteashmd.trajectory.store import log_dtype, log_row, write_output_h5

ELECTRONIC = '[electronic]\nmethod = "tda"\nbasis = "sto-3g"\nfunctional = "hf"\nsinglets = 2\n'
DYNAMICS = "[dynamics]\ntmax_fs = 2.0\ndt_fs = 0.5\n"
GEOMETRY = "[geometry]\nbond.OH1 = [1, 2]\nangle.HOH = [2, 1, 3]\n"
LABELS = ("S0", "S1")
WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
OH = float(np.linalg.norm(WATER[1] - WATER[0]))  # 0.95777 angstrom, the conftest water


def _frame(stretch):
    """Water with the first O-H bond stretched by `stretch` angstrom along itself."""
    frame = WATER.copy()
    oh = frame[1] - frame[0]
    frame[1] = frame[0] + oh * (1 + stretch / np.linalg.norm(oh))
    return frame


def _write(dyn_dir, task, outcome, records, dt_fs=0.5):
    """records: dicts with grid_step, ticks, active, hop (bool), stretch, rejections."""
    dtype = log_dtype(len(LABELS), 9)
    rows = []
    for k, rec in enumerate(records):
        previous = records[k - 1]["active"] if k else rec["active"]
        rows.append(
            log_row(
                dtype,
                step=k,
                grid_step=rec["grid_step"],
                ticks=rec.get("ticks", 0),
                depth=1 if rec.get("ticks", 0) else 0,
                time_au=(rec["grid_step"] + rec.get("ticks", 0) / 8) * dt_fs / AU_TIME_IN_FS,
                active=rec["active"],
                hop_from=previous if rec.get("hop") else -1,
                hop_to=rec["active"] if rec.get("hop") else -1,
                rejections=rec.get("rejections", 0),
                e_total=-1.0,
                c_real=np.sqrt(np.eye(len(LABELS))[rec["active"]]),
                q=(_frame(rec["stretch"]) * ANGSTROM_TO_BOHR).ravel(),
            )
        )
    task_dir = dyn_dir / "tasks" / task
    task_dir.mkdir(parents=True, exist_ok=True)
    write_output_h5(
        task_dir / "output.h5",
        np.array(rows, dtype=dtype),
        labels=LABELS,
        n_atoms=3,
        output_every=1,
        attrs={
            "dt_fs": dt_fs,
            "outcome": outcome,
            "task": task,
            "initial_state": LABELS[records[0]["active"]] if records else "S1",
            "sample": 1,
            "symbols": ["O", "H", "H"],
        },
    )


def _rec(grid_step, active, stretch, **kw):
    return {"grid_step": grid_step, "active": active, "stretch": stretch, **kw}


FINISHED = [_rec(k, 1 if k < 3 else 0, 0.1 * k, hop=(k == 3)) for k in range(5)]
LOST = [_rec(0, 1, 0.0), _rec(1, 1, 0.2), _rec(2, 0, 0.4, hop=True)]


def _context(tmp_path, write_input, trajs, geometry=GEOMETRY):
    """trajs: list of (outcome, records) or None (no output.h5)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = write_input(tmp_path, extra=ELECTRONIC + DYNAMICS + geometry)
    cfg = load_config(path).config
    layout = ProjectLayout(cfg.project.directory)
    sel_dir, dyn_dir = layout.root / "02_selection", layout.root / "03_dynamics"
    stage_dir = layout.root / "04_geometry"
    for d in (sel_dir, dyn_dir, stage_dir):
        d.mkdir(parents=True)
    canned_lvc.write_canned_trajectories(
        sel_dir, [(k + 1, "S1") for k in range(len(trajs))], cfg.project.seed
    )
    for k, spec in enumerate(trajs):
        if spec is not None:
            _write(dyn_dir, f"traj_{k:05d}", *spec)
    return StageContext(cfg, layout, stage_dir, {"selection": sel_dir, "dynamics": dyn_dir})


def _run(ctx):
    stage = GeometryStage()
    results = {}
    for task in stage.plan(ctx):
        task_dir = ctx.layout.task_dir(ctx.stage_dir, task.task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        results[task.task_id] = stage.run_task(ctx, task, task_dir)
    stage.finalize(ctx, results)
    return ctx.stage_dir


def _rows(path):
    return [line.split() for line in path.read_text().splitlines() if not line.startswith("#")]


def test_the_files_and_their_columns(tmp_path, write_input):
    d = _run(_context(tmp_path, write_input, [("finished", FINISHED), ("overlap_failure", LOST)]))
    for name in ("geometry.dat", "geometry_hops.dat", "geometry_mean.dat", "geometry.json",
                 "report.md"):
        assert (d / name).exists(), name
    rows = _rows(d / "geometry.dat")
    assert len(rows) == 8 and all(len(r) == 7 for r in rows)
    bonds = [float(r[5]) for r in rows[:5]]
    np.testing.assert_allclose(bonds, OH + 0.1 * np.arange(5), rtol=0, atol=1e-9)
    hops = _rows(d / "geometry_hops.dat")
    assert [(r[0], r[2], r[3], r[4]) for r in hops] == [
        ("traj_00000", "S1", "S0", "finished"),
        ("traj_00001", "S1", "S0", "overlap_failure"),
    ]
    assert float(hops[0][1]) == 1.5 and float(hops[1][1]) == 1.0
    mean = _rows(d / "geometry_mean.dat")
    assert [int(r[1]) for r in mean] == [2, 2, 2, 1, 1]
    summary = json.loads((d / "geometry.json").read_text())
    assert summary["used"] == ["traj_00000", "traj_00001"] and summary["skipped"] == []
    assert summary["hops"]["S1->S0"]["n"] == 2
    assert summary["states"]["S1"]["n_times"] == 5 and summary["states"]["S0"]["n_times"] == 3
    assert summary["coordinates"][0] == {
        "kind": "bond", "name": "OH1", "atoms": [1, 2], "units": "angstrom"
    }


def test_the_mean_equals_a_direct_recomputation(tmp_path, write_input):
    d = _run(_context(tmp_path, write_input, [("finished", FINISHED), ("overlap_failure", LOST)]))
    rows = _rows(d / "geometry.dat")
    by_time = {}
    for r in rows:
        by_time.setdefault(float(r[1]), []).append(float(r[5]))
    mean = _rows(d / "geometry_mean.dat")
    for r in mean:
        np.testing.assert_allclose(float(r[2]), np.mean(by_time[float(r[0])]), rtol=1e-9)


def test_substep_records_are_in_the_record_table_but_not_in_the_mean(tmp_path, write_input):
    records = [_rec(0, 1, 0.0), _rec(0, 1, 5.0, ticks=4, rejections=1), _rec(1, 1, 0.1)]
    d = _run(_context(tmp_path, write_input, [("finished", records)]))
    assert len(_rows(d / "geometry.dat")) == 3
    mean = _rows(d / "geometry_mean.dat")
    assert [float(r[0]) for r in mean] == [0.0, 0.5]
    assert float(mean[0][2]) == pytest.approx(OH, abs=1e-9)


def test_a_trajectory_without_output_is_skipped(tmp_path, write_input):
    d = _run(_context(tmp_path, write_input, [("finished", FINISHED), None]))
    summary = json.loads((d / "geometry.json").read_text())
    assert summary["used"] == ["traj_00000"]
    assert summary["skipped"] == [{"task": "traj_00001", "reason": "no output.h5"}]


def test_no_trajectory_with_records_stops_the_stage(tmp_path, write_input):
    ctx = _context(tmp_path, write_input, [None, ("electronic_failure", [])])
    with pytest.raises(StageFailedError, match="no selected trajectory has records"):
        _run(ctx)
    summary = json.loads((ctx.stage_dir / "geometry.json").read_text())
    assert summary["stage_failed"] is True
    assert [s["reason"] for s in summary["skipped"]] == ["no output.h5", "no records"]
    assert not (ctx.stage_dir / "geometry.dat").exists()
    assert (ctx.stage_dir / "report.md").exists()


def test_a_stop_removes_the_tables_of_an_earlier_success(tmp_path, write_input):
    ctx = _context(tmp_path, write_input, [("finished", FINISHED)])
    _run(ctx)
    assert (ctx.stage_dir / "geometry.dat").exists()
    (ctx.layout.root / "03_dynamics" / "tasks" / "traj_00000" / "output.h5").unlink()
    with pytest.raises(StageFailedError):
        _run(ctx)
    assert not (ctx.stage_dir / "geometry.dat").exists()


def test_an_atom_beyond_the_trajectory_is_a_task_error(tmp_path, write_input):
    ctx = _context(tmp_path, write_input, [("finished", FINISHED)], geometry="[geometry]\nbond.x = [1, 4]\n")
    with pytest.raises(TaskError, match="bond.x") as info:
        _run(ctx)
    assert info.value.retryable is False


def test_an_unreadable_output_h5_is_a_task_error(tmp_path, write_input):
    ctx = _context(tmp_path, write_input, [("finished", FINISHED)])
    (ctx.layout.root / "03_dynamics" / "tasks" / "traj_00000" / "output.h5").write_text("junk")
    with pytest.raises(TaskError, match="--rerun-from dynamics"):
        _run(ctx)


def test_check_config_reports_an_atom_above_the_molecule(tmp_path, write_input):
    ctx = _context(tmp_path, write_input, [], geometry="[geometry]\nbond.x = [1, 4]\n")
    problems = GeometryStage().check_config(ctx.config)
    assert problems == ["geometry.bond.x: atom 4 does not exist; water.xyz has 3 atoms"]
    ok = _context(tmp_path / "ok", write_input, [])
    assert GeometryStage().check_config(ok.config) == []


def test_enabled_needs_dynamics_and_geometry(tmp_path, write_input):
    stage = GeometryStage()
    with_table = _context(tmp_path, write_input, [])
    assert stage.enabled(with_table.config)
    (tmp_path / "none").mkdir()
    path = write_input(tmp_path / "none", extra=ELECTRONIC + DYNAMICS)
    assert not stage.enabled(load_config(path).config)


def test_the_fingerprint_follows_the_coordinates_and_their_order(tmp_path, write_input):
    stage = GeometryStage()
    a = _context(tmp_path / "a", write_input, [], geometry="[geometry]\nbond.x = [1, 2]\nbond.y = [1, 3]\n")
    b = _context(tmp_path / "b", write_input, [], geometry="[geometry]\nbond.y = [1, 3]\nbond.x = [1, 2]\n")
    c = _context(tmp_path / "c", write_input, [], geometry="[geometry]\nbond.x = [1, 2]\nbond.y = [1, 3]\n")
    assert stage.fingerprint_inputs(a) == stage.fingerprint_inputs(c)
    assert stage.fingerprint_inputs(a) != stage.fingerprint_inputs(b)
    assert stage.fingerprint_inputs(a) == {"geometry": [["bond", "x", [1, 2]], ["bond", "y", [1, 3]]]}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/stages/test_geometry_stage.py -q -W error`
Expected: collection error, `No module named 'gqteashmd.stages.geometry_analysis'`.

- [ ] **Step 3: Write the stage**

`src/gqteashmd/stages/geometry_analysis.py`:

```python
"""Stage 8: internal coordinates of every trajectory (geometry analysis spec 2026-12-06).

`run_task` reads every selected trajectory's output.h5, computes the `[geometry]` coordinates
from the positions with `gqteashmd.analysis.geometry` and writes the three tables,
geometry.json and report.md in its task directory; `finalize` copies them to the stage
directory and raises when no trajectory had records. The module is not called `geometry.py`
because `stages/geometry.py` holds the stages' geometry helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gqteashmd import __version__
from gqteashmd.analysis import geometry
from gqteashmd.analysis.report import json_safe
from gqteashmd.chem.xyz import parse_xyz
from gqteashmd.config.schema import ShmdConfig
from gqteashmd.core.units import BOHR_IN_ANGSTROM
from gqteashmd.errors import StageFailedError, TaskError
from gqteashmd.excite.artifacts import read_trajectories_json
from gqteashmd.stages.base import Stage, StageContext, TaskSpec
from gqteashmd.trajectory.runner import OUTPUT_FILE
from gqteashmd.trajectory.store import read_output_h5
from gqteashmd.util.fileio import read_json, write_bytes_atomic, write_json_atomic, write_text_atomic

log = logging.getLogger("gqteashmd.stages.geometry")
TASK = "geometry"
TABLES = ("geometry.dat", "geometry_hops.dat", "geometry_mean.dat")
FILES = (*TABLES, "geometry.json", "report.md")
DYNAMICS_ADVICE = "rerun with --rerun-from dynamics"


def _task_error(message: str) -> TaskError:
    return TaskError(message, retryable=False)


def _coordinates(config: ShmdConfig) -> list[geometry.Coordinate]:
    assert config.geometry is not None
    return geometry.coordinates_from_table(config.geometry.model_dump(mode="json"))


class GeometryStage(Stage):
    name = "geometry"
    version = 1
    depends_on = ("selection", "dynamics")
    config_sections = ("geometry",)
    required_modules: tuple[str, ...] = ("h5py>=3.9",)
    max_failed_fraction = 0.0

    def enabled(self, config: ShmdConfig) -> bool:
        return config.dynamics is not None and config.geometry is not None

    def check_config(self, config: ShmdConfig) -> list[str]:
        """An atom number above the molecule's atoms (spec 1); an unreadable geometry file gives
        no problem here (`validate` and `prepare` report it)."""
        if config.geometry is None:
            return []
        path = config.molecule.geometry
        try:
            n_atoms = len(parse_xyz(path.read_text(encoding="utf-8")).symbols)
        except (OSError, UnicodeDecodeError, ValueError):
            return []
        problems = []
        for c in _coordinates(config):
            beyond = [a + 1 for a in c.atoms if a >= n_atoms]
            if beyond:
                problems.append(
                    f"geometry.{c.column}: atom {beyond[0]} does not exist; "
                    f"{path.name} has {n_atoms} atoms"
                )
        return problems

    def fingerprint_inputs(self, ctx: StageContext) -> dict[str, Any]:
        coords = _coordinates(ctx.config)
        return {"geometry": [[c.kind, c.name, [a + 1 for a in c.atoms]] for c in coords]}

    def plan(self, ctx: StageContext) -> list[TaskSpec]:
        return [TaskSpec(TASK)]

    def run_task(self, ctx: StageContext, task: TaskSpec, task_dir: Path) -> dict[str, Any]:
        dyn = ctx.config.dynamics
        assert dyn is not None
        task_dir = Path(task_dir)
        coords = _coordinates(ctx.config)
        try:
            selected = read_trajectories_json(ctx.upstream_dir("selection") / "trajectories.json")
        except ValueError as exc:
            raise _task_error(f"{exc}; rerun with --rerun-from selection") from exc
        dynamics_dir = ctx.upstream_dir("dynamics")
        trajectories: list[geometry.TrajectoryGeometry] = []
        skipped: list[dict[str, str]] = []
        labels: list[str] | None = None
        n_atoms: int | None = None
        for entry in selected:
            path = ctx.layout.task_dir(dynamics_dir, entry.task_id) / OUTPUT_FILE
            if not path.exists():
                skipped.append({"task": entry.task_id, "reason": "no output.h5"})
                continue
            try:
                data = read_output_h5(path)
                if data.n_records == 0:
                    skipped.append({"task": entry.task_id, "reason": "no records"})
                    continue
                positions = data["positions"]
                these_labels, outcome = list(data.labels), data.outcome
            except (ValueError, KeyError, TypeError) as exc:
                raise _task_error(f"{path}: {exc}; {DYNAMICS_ADVICE}") from exc
            if labels is None:
                labels, n_atoms = these_labels, int(positions.shape[1])
            elif these_labels != labels or positions.shape[1] != n_atoms:
                raise _task_error(
                    f"{path}: its state labels or atom count differ from the first trajectory's; "
                    f"{DYNAMICS_ADVICE}"
                )
            try:
                values = geometry.coordinate_values(positions * BOHR_IN_ANGSTROM, coords)
            except ValueError as exc:
                raise _task_error(
                    f"{path}: {exc}; change [geometry] and run with --rerun-from geometry"
                ) from exc
            trajectories.append(
                geometry.TrajectoryGeometry(
                    task=entry.task_id,
                    outcome=outcome,
                    time_fs=data["time_fs"],
                    grid_step=data["grid_step"],
                    ticks=data["ticks"],
                    active=data["active"],
                    hop_from=data["hop_from"],
                    hop_to=data["hop_to"],
                    values=values,
                )
            )

        summary: dict[str, Any] = {
            "schema_version": 1,
            "gqteashmd_version": __version__,
            "coordinates": [
                {
                    "kind": c.kind,
                    "name": c.name,
                    "atoms": [a + 1 for a in c.atoms],
                    "units": c.units,
                }
                for c in coords
            ],
            "averages": geometry.AVERAGING_RULE,
            "used": [t.task for t in trajectories],
            "skipped": skipped,
            "n_undefined": {},
            "hops": {},
            "states": {},
            "stage_failed": False,
            "error": None,
        }
        if not trajectories:
            for name in TABLES:
                (task_dir / name).unlink(missing_ok=True)
            summary["stage_failed"] = True
            summary["error"] = (
                f"no selected trajectory has records ({len(skipped)} skipped, see 'skipped')"
            )
            write_json_atomic(task_dir / "geometry.json", json_safe(summary))
            write_text_atomic(task_dir / "report.md", geometry.geometry_markdown(summary, None))
            return {"n_used": 0, "n_skipped": len(skipped), "stage_failed": True}

        assert labels is not None
        preamble = [
            f"gqteashmd {__version__} geometry analysis",
            f"project = {ctx.config.project.name}",
            "lengths in angstrom, angles in degrees",
        ]
        mean = geometry.ensemble_mean(
            trajectories, coords, output_every=dyn.output_every, dt_fs=dyn.dt_fs
        )
        write_text_atomic(
            task_dir / "geometry.dat",
            geometry.format_geometry_dat(trajectories, coords, labels, preamble),
        )
        write_text_atomic(
            task_dir / "geometry_hops.dat",
            geometry.format_hops_dat(trajectories, coords, labels, preamble),
        )
        write_text_atomic(
            task_dir / "geometry_mean.dat", geometry.format_mean_dat(mean, coords, preamble)
        )
        summary["n_undefined"] = geometry.undefined_counts(trajectories, coords)
        summary["hops"] = geometry.hop_statistics(trajectories, coords, labels)
        summary["states"] = geometry.state_statistics(
            trajectories, coords, labels, output_every=dyn.output_every
        )
        write_text_atomic(task_dir / "report.md", geometry.geometry_markdown(summary, mean))
        write_json_atomic(task_dir / "geometry.json", json_safe(summary))
        return {"n_used": len(trajectories), "n_skipped": len(skipped), "stage_failed": False}

    def finalize(self, ctx: StageContext, results: Mapping[str, Mapping[str, Any]]) -> None:
        task_dir = ctx.layout.task_dir(ctx.stage_dir, TASK)
        summary = read_json(task_dir / "geometry.json")
        for name in FILES:  # the stage directory mirrors the task: no stale copy survives
            source = task_dir / name
            if source.exists():
                write_bytes_atomic(ctx.stage_dir / name, source.read_bytes())
            else:
                (ctx.stage_dir / name).unlink(missing_ok=True)
        for item in summary["skipped"]:
            log.warning("Stage geometry: %s skipped: %s", item["task"], item["reason"])
        if summary["stage_failed"]:
            raise StageFailedError(str(summary["error"]))
```

`src/gqteashmd/stages/registry.py`: import `from gqteashmd.stages.geometry_analysis import GeometryStage` with the other stage imports and append `GeometryStage(),` after `AnalysisStage(),` in `default_pipeline`.

`src/gqteashmd/testing/pipelines.py`, after `canned_analysis`:

```python
def canned_geometry(config: ShmdConfig) -> list[Stage]:
    """`canned_analysis` followed by the real `geometry` stage (stage index 5)."""
    from gqteashmd.stages.geometry_analysis import GeometryStage

    return [*canned_analysis(config), GeometryStage()]
```

- [ ] **Step 4: Run the tests**

Run: `pytest tests/stages/test_geometry_stage.py tests/analysis/test_geometry.py tests/test_orchestrator.py tests/stages/test_base_pipeline.py tests/stages/test_prepare.py -q -W error -m "not slow and not pyscf"` (the last two reference `default_pipeline`).
Expected: all pass. Then `OPENBLAS_CORETYPE=SandyBridge pytest tests/stages/test_geometry_stage.py -q -W error`. Then check that the CLI import stays light: `python -c "import sys, gqteashmd.cli; print([m for m in ('pyscf','h5py','scipy','geometric') if m in sys.modules])"` prints `[]`.

- [ ] **Step 5: Lint, types, commit**

```bash
ruff format . && ruff check . && mypy src
git add src/gqteashmd/stages/geometry_analysis.py src/gqteashmd/stages/registry.py src/gqteashmd/testing/pipelines.py tests/stages/test_geometry_stage.py
git commit -m "feat: the geometry stage" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Pipeline and end-to-end tests

**Files:**
- Create: `tests/stages/test_geometry_pipeline.py`
- Modify: `tests/test_e2e_dynamics.py`

**Interfaces:**
- Consumes: `gqteashmd.testing.pipelines:canned_geometry` (stage dirs `03_dynamics`, `04_analysis`, `05_geometry`); the production pipeline's `08_geometry`.

- [ ] **Step 1: Write the tests**

`tests/stages/test_geometry_pipeline.py`:

```python
"""The geometry stage under the orchestrator: canned LVC upstream, real dynamics, analysis and
geometry (stage index 5)."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gqteashmd.cli import main
from gqteashmd.testing import canned_lvc
from gqteashmd.trajectory.store import read_output_h5

LVC = Path(__file__).resolve().parents[1] / "data" / "lvc" / "lvc_singlets.template"
CANNED = "gqteashmd.testing.pipelines:canned_geometry"
FAST = "poll_interval_s = 0.05\nstop_grace_period_s = 2.0"
ELECTRONIC = '[electronic]\nmethod = "tda"\nbasis = "sto-3g"\nfunctional = "hf"\nsinglets = 3\n'
GEOMETRY = "[geometry]\nbond.OH1 = [1, 2]\nangle.HOH = [2, 1, 3]\n"


@pytest.fixture(autouse=True)
def _template(monkeypatch):
    monkeypatch.setenv(canned_lvc.LVC_TEMPLATE_ENV, str(LVC))


def _input(tmp_path, write_input, tmax="2.0", geometry=GEOMETRY, workflow=""):
    return write_input(
        tmp_path,
        execution=FAST,
        extra=workflow + ELECTRONIC + f"[dynamics]\ntmax_fs = {tmax}\ndt_fs = 0.25\n" + geometry,
    )


def _main(path, *args):
    return main(["run", str(path), "--pipeline", CANNED, *args])


def _geo(tmp_path):
    return tmp_path / "run" / "05_geometry"


def _rows(path):
    return [line.split() for line in path.read_text().splitlines() if not line.startswith("#")]


def test_the_stage_runs_after_the_analysis_and_covers_every_record(tmp_path, write_input):
    assert _main(_input(tmp_path, write_input)) == 0
    assert (tmp_path / "run" / "04_analysis" / "analysis.json").exists()
    summary = json.loads((_geo(tmp_path) / "geometry.json").read_text())
    assert summary["used"] == ["traj_00000", "traj_00001", "traj_00002"]
    files = sorted((tmp_path / "run" / "03_dynamics").glob("tasks/traj_*/output.h5"))
    n_records = sum(read_output_h5(p).n_records for p in files)
    assert len(_rows(_geo(tmp_path) / "geometry.dat")) == n_records
    n_hops = sum(int((read_output_h5(p)["hop_to"] >= 0).sum()) for p in files)
    assert len(_rows(_geo(tmp_path) / "geometry_hops.dat")) == n_hops


def test_without_a_geometry_table_the_stage_is_skipped(tmp_path, write_input):
    assert _main(_input(tmp_path, write_input, geometry="")) == 0
    assert not (_geo(tmp_path) / "geometry.json").exists()


def test_raising_tmax_recomputes_the_geometry(tmp_path, write_input):
    assert _main(_input(tmp_path, write_input, tmax="2.0")) == 0
    assert _main(_input(tmp_path, write_input, tmax="3.0")) == 0
    times = [float(r[0]) for r in _rows(_geo(tmp_path) / "geometry_mean.dat")]
    assert max(times) == pytest.approx(3.0)


def test_a_changed_coordinate_is_stale_and_rerun_from_geometry_recomputes(tmp_path, write_input):
    assert _main(_input(tmp_path, write_input)) == 0
    changed = _input(tmp_path, write_input, geometry="[geometry]\nbond.OH2 = [1, 3]\n")
    assert _main(changed) == 3
    assert _main(changed, "--rerun-from", "geometry") == 0
    assert "bond.OH2" in (_geo(tmp_path) / "geometry.dat").read_text()


def test_pause_after_analysis_pauses_before_the_geometry(tmp_path, write_input):
    path = _input(tmp_path, write_input, workflow='[workflow]\npause_after = ["analysis"]\n')
    assert _main(path) == 5
    assert not (_geo(tmp_path) / "geometry.json").exists()
    assert _main(path) == 0
    assert (_geo(tmp_path) / "geometry.json").exists()


@pytest.mark.slow
def test_a_killed_controller_resumes_through_the_geometry(tmp_path, write_input):
    ref, run = tmp_path / "ref", tmp_path / "kill"
    ref.mkdir()
    run.mkdir()
    assert _main(_input(ref, write_input, tmax="25.0")) == 0
    path = _input(run, write_input, tmax="25.0")
    marker = run / "run" / "03_dynamics" / "tasks" / "traj_00000" / "restart" / "current"
    proc = subprocess.Popen(
        [sys.executable, "-m", "gqteashmd", "run", str(path), "--pipeline", CANNED],
        env=dict(os.environ),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 120
        while not marker.exists():
            if proc.poll() is not None:
                pytest.fail(f"the run ended (exit {proc.returncode}) before {marker} existed")
            if time.monotonic() > deadline:
                pytest.fail(f"{marker} did not appear within 120 s")
            time.sleep(0.01)
        assert proc.poll() is None, "the controller finished before it could be killed"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    assert _main(path) == 0
    for name in ("geometry.dat", "geometry_hops.dat", "geometry_mean.dat"):
        a, b = (r / "run" / "05_geometry" / name for r in (ref, run))
        assert a.read_bytes() == b.read_bytes(), name
```

`write_input` (`tests/conftest.py`) writes no `[workflow]` table, so the `workflow` text goes through `extra`, before `[electronic]`.

In `tests/test_e2e_dynamics.py`, give `_input` a `geometry=""` keyword appended after the `[dynamics]` lines, call it with `geometry="[geometry]\nbond.OH1 = [1, 2]\nbond.OH2 = [1, 3]\nangle.HOH = [2, 1, 3]\n"` in `test_workflow_runs_dynamics_resumes_and_extends` (both calls of that test, so the extension keeps the table), and after the first `main(...) == 0` add:

```python
    geo = layout.stage_dir(8, "geometry")
    summary = json.loads((geo / "geometry.json").read_text())
    assert summary["used"] and summary["stage_failed"] is False
    import numpy as np

    values = np.loadtxt(geo / "geometry.dat", comments="#", usecols=(5, 6, 7), ndmin=2)
    assert values.shape[1] == 3 and np.all(np.isfinite(values))
    assert np.all((values[:, :2] > 0.8) & (values[:, :2] < 1.5)), values[:, :2]  # O-H, angstrom
    assert np.all((values[:, 2] > 70) & (values[:, 2] < 140)), values[:, 2]  # H-O-H, degrees
```

(`layout` is defined in that test after the first run; place the block after its definition. Move `import numpy as np` to the file's imports.)

- [ ] **Step 2: Run them**

Run: `pytest tests/stages/test_geometry_pipeline.py -q -W error` (includes the slow kill test), then `pytest tests/test_e2e_dynamics.py -q -W error -m "not slow"`.
Expected: all pass. If the canned LVC positions make a coordinate undefined (NaN) the tests above still hold (they count rows, not values); do not loosen the e2e water bounds without recording why.

- [ ] **Step 3: Lint, commit**

```bash
ruff format . && ruff check .
git add tests/stages/test_geometry_pipeline.py tests/test_e2e_dynamics.py
git commit -m "test: the geometry stage under the orchestrator and end to end" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Documents

**Files:**
- Modify: `USER_MANUAL.md`, `CHANGELOG.md`, `CLAUDE.md`; regenerate `docs/manual.html`, `docs/USER_MANUAL.md`.

- [ ] **Step 1: USER_MANUAL.md**

1. §4.2 table of keys (the table that has the `analysis.enabled` row): add after the last `analysis.*` row:

```markdown
| `geometry.bond.<name>` | 2 atom numbers | none | 1-based, distinct | A bond length in Å (§4.2 "The `[geometry]` section") |
| `geometry.angle.<name>` | 3 atom numbers | none | 1-based, distinct | An angle at the middle atom, degrees |
| `geometry.dihedral.<name>` | 4 atom numbers | none | 1-based, distinct | A signed torsion angle, (−180°, 180°] |
| `geometry.pyramid.<name>` | 4 atom numbers | none | 1-based, distinct | A pyramidalisation angle: centre atom, then its three neighbours |
```

2. After the `#### The [analysis] section` subsection (it ends before `### 4.3`), add:

```markdown
#### The `[geometry]` section

**[IMPLEMENTED, after 0.4.0]** Optional. With a `[dynamics]` table, a `[geometry]` table turns on the `geometry` stage (`08_geometry/`, §6), which computes the coordinates you list from the positions of every trajectory. Each line names one coordinate by atom numbers, 1-based in the order of the XYZ file:

```toml
[geometry]                     # ethylene, atoms as in tests/data/ethylene.xyz: C1 C2 H3 H4 H5 H6
bond.CC        = [1, 2]        # the C=C length, Å
dihedral.twist = [3, 1, 2, 5]  # H3-C1-C2-H5, 0° at the planar start, ±90° twisted
pyramid.C1     = [1, 2, 3, 4]  # C1 with neighbours C2, H3, H4
pyramid.C2     = [2, 1, 5, 6]
angle.HCH1     = [3, 1, 4]
```

- A **bond** `[a, b]` is the distance in Å; an **angle** `[a, b, c]` the angle at b, 0°–180°; a **dihedral** `[a, b, c, d]` the signed torsion angle in (−180°, 180°] (IUPAC sign, §8.20); a **pyramid** `[a, b, c, d]` the angle between the bond a→b and the plane through a, c, d, signed by the side b lies on: 0° for a planar centre, 54.74° for an ideal tetrahedral one.
- Names use letters, digits, `_` and `-`; the column is `<kind>.<name>`.
- **Input errors (exit 2):** a wrong number of atoms, an atom number below 1 or above the molecule's atoms, an atom repeated within one coordinate, a bad name, an empty table, or `[geometry]` without `[dynamics]`.
- **Fingerprint (§8.3):** the stage depends on the list of coordinates (names, atoms and order) and on the fingerprints of `selection` and `dynamics`. Changing a coordinate after the stage ran is a stale-input stop: run `--rerun-from geometry` (seconds; nothing else is recomputed). Adding the table to a finished project and running `gqteashmd run` computes only this stage. No other stage depends on it.
- The example values of ethylene are a description of the input, not a validation.
```

3. §6, the directory tree: after the `07_analysis/` block add a `08_geometry/  # [IMPLEMENTED, after 0.4.0] with a [geometry] table` block listing `geometry.dat`, `geometry_hops.dat`, `geometry_mean.dat`, `geometry.json`, `report.md`, `tasks/geometry/`. In the sentence "A disabled `optimize` stage still occupies number 01, ..." add "and `geometry` in `08_geometry/`". After the `analysis` file descriptions (after the paragraph that starts `**`report.md`** [IMPLEMENTED, P8]`), add one paragraph per file, following spec section 2 items 1-5 (columns in order, units, the signed/absolute rule, `n` in the mean file, `nan` and `-`), and how to read them: `numpy.loadtxt("geometry_mean.dat", comments="#")` for the mean file; for `geometry.dat` give `usecols` (columns 6 onwards are the coordinates) and a gnuplot line `plot "geometry.dat" using 2:6`.

4. §7.1: append "`geometry` has one task, `geometry`." to the first bullet. §7.5 (changing the input): add one sentence on `[geometry]` (stale on a change, `--rerun-from geometry`). §7.8 (review pauses): one sentence that `pause_after = ["analysis"]` pauses before `geometry` when the table exists.

5. §8: a new `### 8.20 Geometry analysis` after §8.19's last subsection (before `## 9.`): the formulas of spec section 1 (bond, angle via `atan2(|u×w|, u·w)`, dihedral via `atan2(|b₂| b₁·(b₂×b₃), (b₁×b₂)·(b₂×b₃))`, pyramid via `asin`), the undefined cases (squared norms below $10^{-24}$, NaN, counted in `n_undefined`), the statistics (finite values, std with ddof 0, the absolute value for dihedrals and pyramids, output-time records for the mean and the states, hop records for the hops), the validation (the test values of Task 1, asserted), and that the trajectories enter up to their last record with no horizon cut.

6. §10 (known limitations): one bullet: the averages of dihedrals and pyramids use the absolute value (a +90° and a −90° twist both count as 90°); no histograms or plots; the coordinates are not checked to be chemically meaningful. §11 (roadmap): mention the geometry analysis as done after 0.4.0.

7. Contents list at the top: add the §8.20 entry if the list names §8 subsections.

- [ ] **Step 2: CHANGELOG.md**, under `## Unreleased` → `### Added`, append:

```markdown
- **Geometry analysis.** A new `[geometry]` table lists bond lengths, angles, dihedrals and
  pyramidalisation angles by atom numbers; the new `geometry` stage (`08_geometry/`, after the
  analysis) writes them for every record of every trajectory (`geometry.dat`), at each hop
  (`geometry_hops.dat`, with statistics per hop type), as an ensemble mean over time
  (`geometry_mean.dat`) and per active state (`geometry.json`, `report.md`). The tables are
  space-delimited. Add the table to a finished project and run it again: only the new stage
  runs.
```

and under `### Upgrade notes` add: "The `geometry` stage runs only with a `[geometry]` table; projects without one are unchanged."

- [ ] **Step 3: CLAUDE.md**

- In "Read first when resuming", add a bullet for the spec and plan of the geometry analysis (`docs/superpowers/specs/2026-12-06-geometry-analysis-design.md`, `docs/superpowers/plans/2026-12-06-geometry-analysis.md`, ledger `.superpowers/sdd/2026-12-06-geometry-analysis/`).
- In the Architecture tree, after the `analysis/` line add `analysis/geometry.py` and `stages/geometry_analysis.py` (the `geometry` stage).
- Add a block "**Geometry analysis (branch `feat/geometry-analysis`)**" after the "dynamics with triplets and SOC" block: the modules and functions of Tasks 1-4, the rules (spec sections 1-3: input, formulas, absolute-value averages, no horizon cut, skipped trajectories, the stop, the fingerprint as the ordered coordinate list, `config.json` unchanged without the table), the tests, and the test counts measured in Task 5 and Step 5 below.
- The production pipeline sentence: `... → analysis → geometry (with dynamics and a [geometry] table)`.
- The Config bullet: the `[geometry]` section.
- The preflight list: `geometry` needs `h5py>=3.9` (only when enabled).
- A status bullet before "Implemented features", and "geometry analysis" in "Implemented features"; remove "geometry analysis" from "Not implemented yet".

- [ ] **Step 4: Regenerate and check the manual**

Run: `python tools/site/make_manual.py && python tools/site/make_manual.py --check && pytest tests/site -q -W error`
Expected: both files written, `--check` reports up to date, the site tests pass (a renamed heading breaks a site link; keep existing headings).

- [ ] **Step 5: Fast tier and commit**

Run: `pytest -m "not slow and not pyscf" -W error -q` (about 20 min) and record the counts in CLAUDE.md's block.

```bash
git add USER_MANUAL.md CHANGELOG.md CLAUDE.md docs/manual.html docs/USER_MANUAL.md
git commit -m "docs: the geometry analysis" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
