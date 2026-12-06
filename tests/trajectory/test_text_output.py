"""The text copies of output.h5: output.dat, TRAJEC.xyz, VELOC.xyz (USER_MANUAL section 6)."""

import numpy as np
import pytest

from gqteashmd.core.units import BOHR_IN_ANGSTROM
from gqteashmd.trajectory.store import log_dtype, log_row, write_output_h5
from gqteashmd.trajectory.text_output import (
    OUTPUT_TEXT_FILE,
    TRAJECTORY_XYZ_FILE,
    VELOCITY_XYZ_FILE,
    write_text_outputs,
)

h5py = pytest.importorskip("h5py")


def _row(dtype, step, *, hop_to=-1, active=1):
    rng = np.random.default_rng(step)
    return log_row(
        dtype,
        step=step,
        grid_step=step,
        time_au=20.67068666 * step,
        active=active,
        hop_from=-1 if hop_to < 0 else 2,
        hop_to=hop_to,
        random_number=rng.random(),
        min_singular_value=0.99 - 0.01 * step,
        e_total=-78.1 + 1e-5 * step,
        e_kinetic=0.02 + 1e-4 * step,
        energies=[-78.47, -78.17 - 0.001 * step, -78.15],
        c_real=[0.0, 0.6, 0.8],
        c_imag=[0.0, 0.0, 0.0],
        probabilities=[0.0, 0.0, 1e-3 * step],
        q=rng.normal(size=6),
        v=rng.normal(size=6) * 1e-4,
    )


def _singlet_h5(tmp_path, attrs=None):
    dtype = log_dtype(3, 6)
    rows = np.stack([_row(dtype, 0, active=2), _row(dtype, 1, hop_to=1), _row(dtype, 2)])
    path = tmp_path / "output.h5"
    write_output_h5(
        path,
        rows,
        labels=["S0", "S1", "S2"],
        n_atoms=2,
        output_every=1,
        attrs={
            "symbols": ["C", "H"],
            "task": "traj_00000",
            "sample": 4,
            "initial_state": "S2",
            "outcome": "overlap_failure",
            "message": "t = 1.0 fs: smallest singular value\nis below 0.5",
            "dt_fs": 0.5,
        }
        if attrs is None
        else attrs,
    )
    return path


def _columns(text):
    """{column name: 1-based number} from the numbered '# column' header lines."""
    columns = {}
    for line in text.splitlines():
        if line.startswith("# column "):
            number, name = line[len("# column ") :].split()[:2]
            columns[name] = int(number)
    return columns


def _xyz_frames(text):
    lines = text.splitlines()
    frames, comments, i = [], [], 0
    while i < len(lines):
        n = int(lines[i])
        comments.append(lines[i + 1])
        frames.append([line.split() for line in lines[i + 2 : i + 2 + n]])
        i += 2 + n
    return frames, comments


def test_output_dat_holds_every_dataset_of_output_h5(tmp_path):
    path = _singlet_h5(tmp_path)
    written = write_text_outputs(path)
    assert [p.name for p in written] == [OUTPUT_TEXT_FILE, TRAJECTORY_XYZ_FILE, VELOCITY_XYZ_FILE]
    assert all(p.parent == tmp_path for p in written)
    text = (tmp_path / OUTPUT_TEXT_FILE).read_text()
    table = np.loadtxt(tmp_path / OUTPUT_TEXT_FILE, ndmin=2)
    columns = _columns(text)
    with h5py.File(path, "r") as f:
        assert table.shape == (3, len(columns))
        for name, dataset in f.items():
            if name in ("positions", "velocities"):
                assert not any(c.startswith(name) for c in columns)
                continue
            data = dataset[()]
            if data.ndim == 1:
                got = table[:, columns[name] - 1]
                np.testing.assert_allclose(got, data, rtol=1e-9, atol=1e-300, err_msg=name)
            else:
                for k, label in enumerate(["S0", "S1", "S2"]):
                    got = table[:, columns[f"{name}[{label}]"] - 1]
                    np.testing.assert_allclose(got, data[:, k], rtol=1e-9, err_msg=name)


def test_output_dat_header_states_the_run_and_the_units(tmp_path):
    write_text_outputs(_singlet_h5(tmp_path))
    text = (tmp_path / OUTPUT_TEXT_FILE).read_text()
    header = [line for line in text.splitlines() if line.startswith("#")]
    assert header[0].startswith("# gqteashmd trajectory")
    assert "# task = traj_00000" in header
    assert "# outcome = overlap_failure" in header
    assert "# state_labels = S0 S1 S2" in header
    assert "# symbols = C H" in header
    # a newline in the message must not break the header
    assert "# message = t = 1.0 fs: smallest singular value is below 0.5" in header
    assert "# column 1 time_fs [fs]" in header
    assert "# column 2 step [-]" in header
    energies = [line for line in header if "energies[S1]" in line]
    assert energies == ["# column 15 energies[S1] [Eh]"]
    # every data line has as many fields as there are columns
    n = len(_columns(text))
    assert all(len(line.split()) == n for line in text.splitlines() if not line.startswith("#"))


def test_integer_columns_are_written_as_integers(tmp_path):
    write_text_outputs(_singlet_h5(tmp_path))
    text = (tmp_path / OUTPUT_TEXT_FILE).read_text()
    columns = _columns(text)
    rows = [line.split() for line in text.splitlines() if not line.startswith("#")]
    assert [r[columns["active"] - 1] for r in rows] == ["2", "1", "1"]
    assert [r[columns["hop_to"] - 1] for r in rows] == ["-1", "1", "-1"]


def test_output_dat_ends_with_the_active_state_and_its_energy(tmp_path):
    path = _singlet_h5(tmp_path)
    write_text_outputs(path)
    text = (tmp_path / OUTPUT_TEXT_FILE).read_text()
    header = [line for line in text.splitlines() if line.startswith("# column ")]
    n = len(header)
    assert header[-2:] == [
        f"# column {n - 1} active_state [state index (0 = S0)]",
        f"# column {n} e_active [Eh]",
    ]
    rows = [line.split() for line in text.splitlines() if not line.startswith("#")]
    # a floating-point number, so that a plotting program reads it as a value
    assert [r[n - 2] for r in rows] == ["2.0000000000e+00", "1.0000000000e+00", "1.0000000000e+00"]
    table = np.loadtxt(tmp_path / OUTPUT_TEXT_FILE, ndmin=2)
    with h5py.File(path, "r") as f:
        active, energies = f["active"][()], f["energies"][()]
    np.testing.assert_array_equal(table[:, n - 2], active)
    np.testing.assert_allclose(table[:, n - 1], energies[np.arange(3), active], rtol=1e-10)


def test_trajec_xyz_holds_the_geometries_in_angstrom(tmp_path):
    path = _singlet_h5(tmp_path)
    write_text_outputs(path)
    frames, comments = _xyz_frames((tmp_path / TRAJECTORY_XYZ_FILE).read_text())
    with h5py.File(path, "r") as f:
        positions = f["positions"][()] * BOHR_IN_ANGSTROM
        times = f["time_fs"][()]
        e_total = f["e_total"][()]
    assert len(frames) == 3
    for i, frame in enumerate(frames):
        assert [atom[0] for atom in frame] == ["C", "H"]
        got = np.array([[float(x) for x in atom[1:]] for atom in frame])
        np.testing.assert_allclose(got, positions[i], atol=1e-9)
        assert comments[i].startswith(f"t = {times[i]:.4f} fs")
        assert f"E_tot = {e_total[i]:.10f} Eh" in comments[i]
    assert "active = S2" in comments[0] and "active = S1" in comments[1]


def test_veloc_xyz_holds_the_velocities_in_atomic_units(tmp_path):
    path = _singlet_h5(tmp_path)
    write_text_outputs(path)
    frames, comments = _xyz_frames((tmp_path / VELOCITY_XYZ_FILE).read_text())
    with h5py.File(path, "r") as f:
        velocities = f["velocities"][()]
    assert len(frames) == 3
    for i, frame in enumerate(frames):
        got = np.array([[float(x) for x in atom[1:]] for atom in frame])
        np.testing.assert_allclose(got, velocities[i], rtol=1e-9)
    assert "bohr per atomic unit of time" in comments[0]


def test_atoms_without_symbols_are_written_as_x(tmp_path):
    write_text_outputs(_singlet_h5(tmp_path, attrs={"outcome": "finished"}))
    frames, _ = _xyz_frames((tmp_path / TRAJECTORY_XYZ_FILE).read_text())
    assert [atom[0] for atom in frames[0]] == ["X", "X"]


def test_an_empty_trajectory_gives_files_without_records(tmp_path):
    path = tmp_path / "output.h5"
    write_output_h5(
        path,
        np.zeros(0, log_dtype(3, 6)),
        labels=["S0", "S1", "S2"],
        n_atoms=2,
        output_every=1,
        attrs={"outcome": "electronic_failure"},
    )
    write_text_outputs(path)
    text = (tmp_path / OUTPUT_TEXT_FILE).read_text()
    assert all(line.startswith("#") for line in text.splitlines())
    assert (tmp_path / TRAJECTORY_XYZ_FILE).read_text() == ""
    assert (tmp_path / VELOCITY_XYZ_FILE).read_text() == ""


def test_no_temporary_file_is_left(tmp_path):
    write_text_outputs(_singlet_h5(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["output.h5", OUTPUT_TEXT_FILE, TRAJECTORY_XYZ_FILE, VELOCITY_XYZ_FILE]
    )


def test_an_unreadable_output_h5_is_a_value_error(tmp_path):
    bad = tmp_path / "output.h5"
    bad.write_bytes(b"not hdf5")
    with pytest.raises(ValueError, match="output.h5"):
        write_text_outputs(bad)
    with pytest.raises(ValueError, match="does not exist"):
        write_text_outputs(tmp_path / "missing" / "output.h5")


# ------------------------------------------------------------------- triplets (schema 2)


def _soc_row(dtype, step, *, active_mch):
    c = np.zeros(8)
    c[step % 8] = 1.0
    return log_row(
        dtype,
        step=step,
        grid_step=step,
        time_au=10.0 * step,
        active=step % 8,
        energies=np.arange(8.0),
        c_real=c,
        q=np.arange(6.0) + step,
        v=np.ones(6),
        energies_diag=np.arange(8.0) + 0.5,
        active_mch=active_mch,
        energies_sf=[0.0, 0.1, 0.2, 0.3],
        populations_mch=[0.1, 0.2, 0.3, 0.4],
    )


def test_a_triplet_trajectory_names_diagonal_columns_by_index(tmp_path):
    dtype = log_dtype(8, 6, n_spin_free=4)
    rows = np.stack([_soc_row(dtype, 0, active_mch=1), _soc_row(dtype, 1, active_mch=2)])
    path = tmp_path / "output.h5"
    write_output_h5(
        path,
        rows,
        labels=["S0", "S1", "T1", "T2"],
        n_atoms=2,
        output_every=1,
        attrs={"outcome": "finished", "symbols": ["C", "S"]},
        n_singlets=2,
        n_triplets=2,
    )
    write_text_outputs(path)
    text = (tmp_path / OUTPUT_TEXT_FILE).read_text()
    columns = _columns(text)
    table = np.loadtxt(tmp_path / OUTPUT_TEXT_FILE, ndmin=2)
    with h5py.File(path, "r") as f:
        for name in ("energies", "populations"):  # spin-free: by label
            for k, label in enumerate(["S0", "S1", "T1", "T2"]):
                np.testing.assert_allclose(
                    table[:, columns[f"{name}[{label}]"] - 1], f[name][()][:, k]
                )
        for name in ("energies_diag", "populations_diag", "coefficients_real"):  # 8 diagonal
            for k in range(8):
                np.testing.assert_allclose(table[:, columns[f"{name}[{k}]"] - 1], f[name][()][:, k])
        for name in ("active_diag", "hop_from_diag", "hop_to_diag"):
            np.testing.assert_array_equal(table[:, columns[name] - 1], f[name][()])
        # the active state is the spin-free one, its energy that of the diagonal surface
        np.testing.assert_array_equal(table[:, columns["active_state"] - 1], f["active"][()])
        diag, energies_diag = f["active_diag"][()], f["energies_diag"][()]
        np.testing.assert_allclose(
            table[:, columns["e_active"] - 1], energies_diag[np.arange(2), diag], rtol=1e-10
        )
    assert list(columns)[-2:] == ["active_state", "e_active"]
    _, comments = _xyz_frames((tmp_path / TRAJECTORY_XYZ_FILE).read_text())
    assert "active = S1" in comments[0] and "active = T1" in comments[1]
