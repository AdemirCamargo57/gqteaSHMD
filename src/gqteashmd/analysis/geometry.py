"""Internal coordinates of trajectories (geometry analysis spec 2026-12-06, sections 1-2).

NumPy only; imports only `core/`, `gqteashmd.__version__` and itself (the `analysis/`
dependency rule). Positions in angstrom; lengths in angstrom, angles in degrees.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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
    return np.asarray(np.einsum("...i,...i->...", u, w), dtype=float)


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


_FORMULAS: dict[str, Callable[..., np.ndarray]] = {
    "bond": _bond,
    "angle": _angle,
    "dihedral": _dihedral,
    "pyramid": _pyramid,
}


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
    values: np.ndarray  # (n_records, n_coordinates)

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
    n: np.ndarray  # (G,) trajectories with a full-step record at that time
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
        c.column: sum(int(np.count_nonzero(~np.isfinite(t.values[:, j]))) for t in trajectories)
        for j, c in enumerate(coordinates)
    }


def _shown(value: Any) -> str:
    return "-" if value is None or value == "" else str(value)


def format_table(
    preamble: Sequence[str],
    columns: Sequence[tuple[str, str, str]],
    rows: Sequence[Sequence[Any]],
) -> str:
    """A space-delimited table with `#` comment lines. `columns` are (name, units, kind) with
    kind "text", "int" or "float"; text is left-aligned to its column width, a missing text
    is `-`."""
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
            hop = (
                hop_label(labels, int(t.hop_from[r]), int(t.hop_to[r])) if t.hop_to[r] >= 0 else "-"
            )
            rows.append(
                (t.task, t.time_fs[r], labels[active], float(active), hop, *t.values[r].tolist())
            )
    text = ["one row per record of every trajectory", _SIGNED]
    return format_table([*preamble, *text], columns, rows)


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
    """report.md of the geometry stage (sections: coordinates, trajectories, hops, active
    states, ensemble mean; the ensemble mean is shown at no more than TABLE_ROWS times)."""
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
    lines += ["", "Files: geometry.dat, geometry_hops.dat, geometry_mean.dat, geometry.json."]
    return "\n".join(lines) + "\n"
