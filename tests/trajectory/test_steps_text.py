"""steps.dat: the live, readable view of steps.log (USER_MANUAL section 6)."""

import math

import numpy as np
import pytest

from gqteashmd.core.units import AU_TIME_IN_FS, HARTREE_IN_EV
from gqteashmd.trajectory.store import log_dtype, log_row
from gqteashmd.trajectory.text_output import (
    STEPS_TEXT_FILE,
    append_steps_line,
    format_steps_line,
    steps_header,
    write_steps_dat,
)

LABELS = ["S0", "S1", "S2"]


def _row(dtype, step, *, active=1, hop=None, frustrated=False, sv=0.97, rejections=0):
    return log_row(
        dtype,
        step=step,
        grid_step=step,
        time_au=20.67068666 * step,
        active=active,
        hop_from=-1 if hop is None else hop[0],
        hop_to=-1 if hop is None else hop[1],
        frustrated=int(frustrated),
        rejections=rejections,
        min_singular_value=sv,
        e_total=-78.1 + 1e-4 * step,
        e_kinetic=0.02 + 1e-3 * step,
        energies=[-78.47, -78.17 - 0.001 * step, -78.15],
        c_real=[0.0, 0.6, 0.8],
        c_imag=[0.0, 0.0, 0.0],
    )


def _fields(line):
    return line.split()


def test_the_header_names_every_column():
    header = steps_header(LABELS)
    assert header.startswith("#")
    names = header.splitlines()[-1].lstrip("#").split()
    assert names == [
        "step",
        "time_fs",
        "active",
        "E_tot_eV",
        "E_kin_eV",
        "drift_eV",
        "min_sv",
        "hop",
        "rej",
        "E_S0_eV",
        "E_S1_eV",
        "E_S2_eV",
        "P_S0",
        "P_S1",
        "P_S2",
        "state",
        "E_act_eV",
    ]
    assert STEPS_TEXT_FILE == "steps.dat"


def test_a_line_holds_the_step_in_ev():
    dtype = log_dtype(3, 6)
    row = _row(dtype, 3, rejections=2)
    f = _fields(format_steps_line(row, LABELS, e_total0=-78.1, spin_free=False, previous=1))
    assert f[0] == "3" and float(f[1]) == pytest.approx(3 * 20.67068666 * AU_TIME_IN_FS, abs=1e-4)
    assert f[2] == "S1"
    assert float(f[3]) == pytest.approx(row["e_total"] * HARTREE_IN_EV, abs=1e-5)
    assert float(f[4]) == pytest.approx(row["e_kinetic"] * HARTREE_IN_EV, abs=1e-5)
    assert float(f[5]) == pytest.approx(3e-4 * HARTREE_IN_EV, abs=1e-5)
    assert (float(f[6]), f[7], f[8]) == (0.97, "-", "2")
    assert [float(x) for x in f[9:12]] == pytest.approx(
        [e * HARTREE_IN_EV for e in row["energies"]], abs=1e-5
    )
    assert [float(x) for x in f[12:15]] == pytest.approx([0.0, 0.36, 0.64], abs=1e-6)
    # the active state as a number (S1 = 1.0) and its energy, for plotting
    assert f[15] == "1.0"
    assert float(f[16]) == pytest.approx(row["energies"][1] * HARTREE_IN_EV, abs=1e-5)
    assert len(f) == 17


def test_hops_frustrated_hops_and_the_first_record():
    dtype = log_dtype(3, 6)
    hop = format_steps_line(
        _row(dtype, 4, active=0, hop=(1, 0)), LABELS, e_total0=-78.1, spin_free=False, previous=1
    )
    assert _fields(hop)[2] == "S0" and _fields(hop)[7] == "S1->S0"
    frustrated = format_steps_line(
        _row(dtype, 5, frustrated=True), LABELS, e_total0=-78.1, spin_free=False, previous=1
    )
    assert _fields(frustrated)[7] == "frustr"
    first = format_steps_line(
        _row(dtype, 0, sv=math.nan), LABELS, e_total0=-78.1, spin_free=False, previous=None
    )
    assert _fields(first)[6] == "-" and float(_fields(first)[5]) == 0.0


def test_a_triplet_run_shows_the_spin_free_states():
    labels = ["S0", "S1", "T1"]  # 2 singlets + 1 triplet: 5 diagonal states
    dtype = log_dtype(5, 6, n_spin_free=3)
    row = log_row(
        dtype,
        step=7,
        time_au=100.0,
        active=4,  # a diagonal index
        hop_from=1,
        hop_to=4,
        min_singular_value=0.9,
        e_total=-78.0,
        e_kinetic=0.01,
        energies=[-78.4, -78.2, -78.25, -78.25, -78.25],
        energies_diag=[-78.41, -78.21, -78.26, -78.25, -78.24],
        active_mch=2,
        energies_sf=[-78.4, -78.2, -78.25],
        populations_mch=[0.0, 0.3, 0.7],
    )
    header = steps_header(labels).splitlines()[-1]
    assert "E_T1_eV" in header and "P_T1" in header
    f = _fields(format_steps_line(row, labels, e_total0=-78.0, spin_free=True, previous=1))
    assert (f[2], f[7]) == ("T1", "S1->T1")
    assert [float(x) for x in f[9:12]] == pytest.approx(
        [-78.4 * HARTREE_IN_EV, -78.2 * HARTREE_IN_EV, -78.25 * HARTREE_IN_EV], abs=1e-5
    )
    assert [float(x) for x in f[12:15]] == pytest.approx([0.0, 0.3, 0.7])
    # the spin-free state number (T1 = 2.0); the energy of the diagonal surface it follows
    assert f[15] == "2.0"
    assert float(f[16]) == pytest.approx(-78.24 * HARTREE_IN_EV, abs=1e-5)


def test_write_and_append_build_the_same_file(tmp_path):
    dtype = log_dtype(3, 6)
    rows = np.stack(
        [
            _row(dtype, 0, active=2, sv=math.nan),
            _row(dtype, 1, active=1, hop=(2, 1)),
            _row(dtype, 2),
        ]
    )
    whole = tmp_path / "whole.dat"
    write_steps_dat(whole, rows, LABELS, spin_free=False)
    pieces = tmp_path / "pieces.dat"
    write_steps_dat(pieces, rows[:1], LABELS, spin_free=False)
    for k in (1, 2):
        append_steps_line(
            pieces,
            format_steps_line(
                rows[k],
                LABELS,
                e_total0=float(rows[0]["e_total"]),
                spin_free=False,
                previous=int(rows[k - 1]["active"]),
            ),
        )
    assert pieces.read_text() == whole.read_text()
    lines = [x for x in whole.read_text().splitlines() if not x.startswith("#")]
    assert len(lines) == 3 and _fields(lines[1])[7] == "S2->S1"


def test_an_empty_log_writes_only_the_header(tmp_path):
    path = tmp_path / "steps.dat"
    write_steps_dat(path, np.zeros(0, dtype=log_dtype(3, 6)), LABELS, spin_free=False)
    assert all(x.startswith("#") for x in path.read_text().splitlines())
