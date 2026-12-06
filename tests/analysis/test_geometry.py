"""Internal coordinates (geometry analysis spec 2026-12-06, section 1)."""

import math

import numpy as np
import pytest

from gqteashmd.analysis import geometry
from gqteashmd.analysis.geometry import Coordinate, coordinate_values, coordinates_from_table


def _values(frame, kind, atoms):
    return coordinate_values(np.asarray([frame], dtype=float), [Coordinate(kind, "x", atoms)])[0, 0]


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
