"""gqteashmd export-text: the text copies of output.h5 for a finished project."""

import numpy as np
import pytest

from gqteashmd.cli import main
from gqteashmd.trajectory.store import log_dtype, log_row, write_output_h5

pytest.importorskip("h5py")

TEXT_FILES = ("output.dat", "TRAJEC.xyz", "VELOC.xyz")


def _output_h5(directory, n_records=3):
    directory.mkdir(parents=True)
    dtype = log_dtype(2, 6)
    rows = np.stack(
        [
            log_row(
                dtype,
                step=k,
                grid_step=k,
                time_au=10.0 * k,
                energies=[0.0, 0.1],
                c_real=[0.0, 1.0],
                q=np.arange(6.0) + k,
                v=np.ones(6),
            )
            for k in range(n_records)
        ]
    )
    write_output_h5(
        directory / "output.h5",
        rows,
        labels=["S0", "S1"],
        n_atoms=2,
        output_every=1,
        attrs={"outcome": "finished", "symbols": ["H", "H"], "task": directory.name},
    )


def _project(tmp_path):
    root = tmp_path / "run"
    for name in ("traj_00000", "traj_00001"):
        _output_h5(root / "06_dynamics" / "tasks" / name)
    (root / "05_selection" / "tasks" / "select").mkdir(parents=True)  # no output.h5 there
    return root


def test_export_text_writes_the_files_of_every_trajectory(tmp_path, capsys):
    root = _project(tmp_path)
    assert main(["export-text", str(root)]) == 0
    for name in ("traj_00000", "traj_00001"):
        task = root / "06_dynamics" / "tasks" / name
        assert all((task / f).is_file() for f in TEXT_FILES), name
    out = capsys.readouterr().out
    assert "traj_00000" in out and "traj_00001" in out
    assert "2 trajectories" in out


def test_export_text_takes_one_trajectory_directory(tmp_path):
    task = tmp_path / "traj_00007"
    _output_h5(task)
    assert main(["export-text", str(task)]) == 0
    assert all((task / f).is_file() for f in TEXT_FILES)


def test_export_text_takes_the_input_file(tmp_path, write_input):
    root = _project(tmp_path)  # the fixture's input says directory = "run"
    path = write_input(tmp_path)
    assert main(["export-text", str(path)]) == 0
    assert (root / "06_dynamics" / "tasks" / "traj_00001" / "TRAJEC.xyz").is_file()


def test_export_text_without_any_output_h5_is_an_input_error(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert main(["export-text", str(tmp_path / "empty")]) == 2
    assert "no output.h5" in capsys.readouterr().err


def test_export_text_of_a_missing_path_is_an_input_error(tmp_path, capsys):
    assert main(["export-text", str(tmp_path / "nowhere")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_an_unreadable_output_h5_is_a_project_error(tmp_path, capsys):
    root = _project(tmp_path)
    (root / "06_dynamics" / "tasks" / "traj_00001" / "output.h5").write_bytes(b"broken")
    assert main(["export-text", str(root)]) == 3
    err = capsys.readouterr().err
    assert "traj_00001" in err and "output.h5" in err
