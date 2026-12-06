"""Internal coordinates (geometry analysis spec 2026-12-06, section 1)."""

import math

import numpy as np
import pytest

from gqteashmd.analysis import geometry
from gqteashmd.analysis.geometry import (
    Coordinate,
    TrajectoryGeometry,
    column_statistics,
    coordinate_values,
    coordinates_from_table,
    ensemble_mean,
    format_geometry_dat,
    format_hops_dat,
    format_mean_dat,
    geometry_markdown,
    hop_statistics,
    state_statistics,
    undefined_counts,
)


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
    b = _traj(
        "b", [[5.0, 40.0], [9.0, 99.0], [6.0, -50.0]], [1, 1, 1], grid=[0, 0, 1], ticks=[0, 4, 0]
    )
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
    a = _traj(
        "traj_00000", [[1.0, -10.0], [2.0, -40.0]], [2, 1], hops=(1,), outcome="overlap_failure"
    )
    hops = _data_rows(format_hops_dat([a], COORDS, LABELS, []))
    assert hops == [
        [
            "traj_00000",
            f"{0.5:18.10e}".strip(),
            "S2",
            "S1",
            "overlap_failure",
            f"{2.0:18.10e}".strip(),
            f"{-40.0:18.10e}".strip(),
        ]
    ]
    table = ensemble_mean([a], COORDS, output_every=1, dt_fs=0.5)
    text = format_mean_dat(table, COORDS, [])
    assert geometry.AVERAGING_RULE in text
    assert "# column 3 mean.bond.b [angstrom]" in text
    assert "# column 6 std.dihedral.d [degree]" in text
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
    for heading in (
        "# Geometry analysis",
        "## Coordinates",
        "## Trajectories",
        "## Hops",
        "## Active states",
        "## Ensemble mean",
    ):
        assert heading in text
    assert "traj_00001: no output.h5" in text and "dihedral.d: 1" in text
    assert "| S2->S1 | 1 |" in text and " - " in text


def test_geometry_markdown_of_a_stop():
    summary = {
        "coordinates": [],
        "used": [],
        "skipped": [],
        "n_undefined": {},
        "hops": {},
        "states": {},
        "averages": geometry.AVERAGING_RULE,
        "stage_failed": True,
        "error": "no selected trajectory has records",
    }
    text = geometry_markdown(summary, None)
    assert "no selected trajectory has records" in text and "## Ensemble mean" not in text


def test_the_ensemble_table_in_the_report_has_at_most_25_rows():
    a = _traj("a", [[float(k), 0.0] for k in range(100)], [1] * 100)
    table = ensemble_mean([a], COORDS, output_every=1, dt_fs=0.5)
    summary = {
        "coordinates": [],
        "used": ["a"],
        "skipped": [],
        "n_undefined": {},
        "hops": {},
        "states": {},
        "averages": geometry.AVERAGING_RULE,
        "stage_failed": False,
        "error": None,
    }
    text = geometry_markdown(summary, table)
    section = text.split("## Ensemble mean")[1]
    rows = [
        line for line in section.splitlines() if line.startswith("| ") and "time_fs" not in line
    ]
    assert len(rows) == 25 and rows[-1].startswith("| 49.5 |")
