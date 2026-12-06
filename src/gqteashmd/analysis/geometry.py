"""Internal coordinates of trajectories (geometry analysis spec 2026-12-06, sections 1-2).

NumPy only; imports only `core/`, `gqteashmd.__version__` and itself (the `analysis/`
dependency rule). Positions in angstrom; lengths in angstrom, angles in degrees.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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
