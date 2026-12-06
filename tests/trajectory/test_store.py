"""Files of one trajectory (spec section 6)."""

import os
from pathlib import Path

import numpy as np
import pytest

from gqteashmd.trajectory.store import RestartStore, StepLog, log_dtype, log_row, write_output_h5


def _row(dtype, step, *, grid_step=None, ticks=0, hop_to=-1, rejections=0):
    return log_row(
        dtype,
        step=step,
        grid_step=step if grid_step is None else grid_step,
        ticks=ticks,
        time_au=10.0 * step,
        hop_from=-1,
        hop_to=hop_to,
        rejections=rejections,
        energies=[0.0, 0.1],
        c_real=[1.0, 0.0],
        q=np.arange(6.0) + step,
        v=np.ones(6),
    )


def test_log_append_read_and_truncate(tmp_path):
    log = StepLog(tmp_path / "steps.log", 2, 6)
    assert len(log) == 0
    for k in range(4):
        log.append(_row(log.dtype, k))
    assert len(log) == 4
    rows = log.read()
    assert list(rows["step"]) == [0, 1, 2, 3]
    np.testing.assert_array_equal(rows["q"][2], np.arange(6.0) + 2)
    with open(log.path, "ab") as fh:  # a record cut by a kill
        fh.write(b"\x01" * 5)
    assert len(log) == 4
    log.truncate(3)
    assert len(log) == 3 and log.path.stat().st_size == 3 * log.dtype.itemsize
    with pytest.raises(ValueError, match="records"):
        log.truncate(4)


def test_append_refuses_a_log_with_a_cut_record(tmp_path):
    log = StepLog(tmp_path / "steps.log", 2, 6)
    for k in range(2):
        log.append(_row(log.dtype, k))
    with open(log.path, "ab") as fh:  # a record cut by a kill
        fh.write(b"\x01" * 5)
    size = log.path.stat().st_size
    with pytest.raises(ValueError, match="truncate"):
        log.append(_row(log.dtype, 2))
    assert log.path.stat().st_size == size
    log.truncate(2)
    log.append(_row(log.dtype, 2))
    assert len(log.read()) == 3
    assert list(log.read()["step"]) == [0, 1, 2]


def test_dtype_fields():
    dtype = log_dtype(3, 9)
    assert dtype["energies"].shape == (3,) and dtype["q"].shape == (9,)
    assert dtype.names[:4] == ("step", "grid_step", "ticks", "depth")


def test_restart_generations(tmp_path):
    store = RestartStore(tmp_path / "restart")
    assert store.current() is None
    first = store.write(lambda d: (d / "a.txt").write_text("1"))
    second = store.write(lambda d: (d / "a.txt").write_text("2"))
    assert first.name == "gen_00000000" and second.name == "gen_00000001"
    assert store.current() == second and not first.exists()
    assert (second / "a.txt").read_text() == "2"


def test_a_kill_inside_a_generation_keeps_the_previous_one(tmp_path):
    store = RestartStore(tmp_path / "restart")
    good = store.write(lambda d: (d / "a.txt").write_text("1"))

    def broken(directory):
        (directory / "a.txt").write_text("half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.write(broken)
    assert store.current() == good and (good / "a.txt").read_text() == "1"
    assert list(store.directory.glob(".gen_*.tmp"))
    store.clean_temporary()
    assert not list(store.directory.glob(".gen_*.tmp"))
    (store.directory / "gen_00000001").mkdir()  # renamed, but `current` was never updated
    again = store.write(lambda d: (d / "a.txt").write_text("3"))
    assert again.name == "gen_00000001" and (again / "a.txt").read_text() == "3"


def _record_syncs(monkeypatch):
    """Record every os.fsync (as the synced path) and os.replace, in order."""
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        events.append(("fsync", Path(os.readlink(f"/proc/self/fd/{fd}"))))
        real_fsync(fd)

    def replace(src, dst):
        events.append(("replace", Path(src).resolve(), Path(dst).resolve()))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    return events


def test_a_generation_is_on_disk_before_current_names_it(tmp_path, monkeypatch):
    """A power loss must not leave `current` naming a generation whose files or directory
    entries never reached the disk: every file and directory of the generation is synced before
    its rename, the restart directory after the rename and again after `current` is written."""
    store = RestartStore(tmp_path / "restart")
    store.write(lambda d: (d / "a.txt").write_text("0"))
    events = _record_syncs(monkeypatch)

    def fill(directory):
        (directory / "a.txt").write_text("1")
        (directory / "sub").mkdir()
        (directory / "sub" / "b.txt").write_text("2")

    final = store.write(fill).resolve()
    restart = store.directory.resolve()
    tmp = restart / f".{final.name}.tmp"
    rename = events.index(("replace", tmp, final))
    marker = next(
        i for i, e in enumerate(events) if e[0] == "replace" and e[2] == restart / "current"
    )
    before = {e[1] for e in events[:rename] if e[0] == "fsync"}
    assert {tmp / "a.txt", tmp / "sub" / "b.txt", tmp / "sub", tmp} <= before
    assert ("fsync", restart) in events[rename + 1 : marker]
    assert ("fsync", restart) in events[marker + 1 :]


def test_clean_temporary_removes_a_cut_current_marker(tmp_path):
    store = RestartStore(tmp_path / "restart")
    store.write(lambda d: (d / "a.txt").write_text("1"))
    (store.directory / ".current.4242.tmp").write_text("gen_000")  # a kill inside the write
    store.clean_temporary()
    assert not list(store.directory.glob(".current.*.tmp"))
    assert store.current().name == "gen_00000000"


def test_a_truncated_log_is_synced(tmp_path, monkeypatch):
    dtype = log_dtype(2, 6)
    log = StepLog(tmp_path / "steps.log", 2, 6)
    for k in range(3):
        log.append(_row(dtype, k))
    events = _record_syncs(monkeypatch)
    log.truncate(1)
    assert len(log) == 1
    assert events == [("fsync", (tmp_path / "steps.log").resolve())]


def test_a_bad_current_marker_is_an_error(tmp_path):
    store = RestartStore(tmp_path / "restart")
    store.directory.mkdir()
    (store.directory / "current").write_text("gen_00000009\n")
    with pytest.raises(ValueError, match="restart generation"):
        store.current()


def test_output_h5_selection_and_units(tmp_path):
    h5py = pytest.importorskip("h5py")
    dtype = log_dtype(2, 6)
    rows = np.stack(
        [
            _row(dtype, 0),
            _row(dtype, 1),
            _row(dtype, 2, hop_to=1),
            _row(dtype, 3, grid_step=2, ticks=4, rejections=1),
            _row(dtype, 4, grid_step=3),
            _row(dtype, 5, grid_step=4),
            _row(dtype, 6, grid_step=5),
        ]
    )
    path = tmp_path / "output.h5"
    write_output_h5(
        path, rows, labels=["S0", "S1"], n_atoms=2, output_every=2, attrs={"outcome": "finished"}
    )
    with h5py.File(path, "r") as f:
        # grid points 0, 2, 4 kept; the hop (step 2) and the rejected interval (step 3) kept;
        # the last record (step 6) kept
        assert list(f["step"][()]) == [0, 2, 3, 5, 6]
        assert f["positions"].shape == (5, 2, 3)
        for name, dataset in f.items():
            assert "units" in dataset.attrs, name
        assert f["time_fs"].attrs["units"] == "fs"
        assert f.attrs["outcome"] == "finished"
        assert list(f.attrs["state_labels"]) == ["S0", "S1"]
        np.testing.assert_allclose(f["populations"][0], [1.0, 0.0])


def test_output_h5_of_an_empty_log(tmp_path):
    h5py = pytest.importorskip("h5py")
    write_output_h5(
        tmp_path / "o.h5",
        np.zeros(0, log_dtype(2, 6)),
        labels=["S0", "S1"],
        n_atoms=2,
        output_every=1,
        attrs={},
    )
    with h5py.File(tmp_path / "o.h5", "r") as f:
        assert f["step"].shape == (0,) and f["positions"].shape == (0, 2, 3)


# ---------------------------------------------------------------- triplets (spec 4.1-4.2, PR1)

TODAY = [
    ("step", "<i8", ()),
    ("grid_step", "<i8", ()),
    ("ticks", "<i8", ()),
    ("depth", "<i8", ()),
    ("time_au", "<f8", ()),
    ("active", "<i8", ()),
    ("hop_from", "<i8", ()),
    ("hop_to", "<i8", ()),
    ("frustrated", "i1", ()),
    ("rung_changed", "i1", ()),
    ("rejections", "<i8", ()),
    ("random_number", "<f8", ()),
    ("min_singular_value", "<f8", ()),
    ("e_total", "<f8", ()),
    ("e_kinetic", "<f8", ()),
    ("energies", "<f8", (4,)),
    ("c_real", "<f8", (4,)),
    ("c_imag", "<f8", (4,)),
    ("probabilities", "<f8", (4,)),
    ("q", "<f8", (6,)),
    ("v", "<f8", (6,)),
]


def _fields(dtype):
    return [(name, dtype[name].base.str, dtype[name].shape) for name in dtype.names]


def test_the_singlet_log_dtype_is_unchanged():
    dtype = log_dtype(4, 6)
    assert _fields(dtype) == [(n, np.dtype(t).str, s) for n, t, s in TODAY]
    assert log_dtype(4, 6, n_spin_free=None) == dtype


def test_the_triplet_log_dtype_adds_four_columns_at_the_end():
    dtype = log_dtype(8, 6, n_spin_free=4)
    expected = [(n, np.dtype(t).str, (8,) if s == (4,) else s) for n, t, s in TODAY]
    expected += [
        ("energies_diag", "<f8", (8,)),
        ("active_mch", "<i8", ()),
        ("energies_sf", "<f8", (4,)),
        ("populations_mch", "<f8", (4,)),
    ]
    assert _fields(dtype) == expected
    log = StepLog(Path("unused.log"), 8, 6, n_spin_free=4)
    assert log.dtype == dtype


def _soc_row(dtype, step, *, active_mch, hop_from=-1, hop_to=-1, frustrated=0):
    c = np.zeros(8)
    c[step % 8] = 1.0
    return log_row(
        dtype,
        step=step,
        grid_step=step,
        time_au=10.0 * step,
        active=step % 8,
        hop_from=hop_from,
        hop_to=hop_to,
        frustrated=frustrated,
        energies=np.arange(8.0),
        c_real=c,
        q=np.arange(6.0) + step,
        v=np.ones(6),
        energies_diag=np.arange(8.0) + 0.5,
        active_mch=active_mch,
        energies_sf=[0.0, 0.1, 0.2, 0.3],
        populations_mch=[0.1, 0.2, 0.3, 0.4],
    )


def test_output_h5_schema_2_with_triplets(tmp_path):
    h5py = pytest.importorskip("h5py")
    dtype = log_dtype(8, 6, n_spin_free=4)
    rows = np.stack(
        [
            _soc_row(dtype, 0, active_mch=1),
            # kept although output_every = 2: the spin-free state changes (Task 7 fix ruling)
            _soc_row(dtype, 1, active_mch=3),
            _soc_row(dtype, 2, active_mch=2, hop_from=4, hop_to=3),  # T2 -> T1: from row 1
            _soc_row(dtype, 3, active_mch=2),  # not kept
            _soc_row(dtype, 4, active_mch=2),
            _soc_row(dtype, 5, active_mch=0, hop_from=3, hop_to=0),  # T1 -> S0: from row 4
            _soc_row(dtype, 6, active_mch=0, frustrated=1),
            _soc_row(dtype, 7, active_mch=0),
        ]
    )
    path = tmp_path / "output.h5"
    write_output_h5(
        path,
        rows,
        labels=["S0", "S1", "T1", "T2"],
        n_atoms=2,
        output_every=2,
        attrs={"outcome": "finished", "soc_operator": "somf"},
        n_singlets=2,
        n_triplets=2,
    )
    with h5py.File(path, "r") as f:
        assert f.attrs["schema_version"] == 2
        assert (f.attrs["n_singlets"], f.attrs["n_triplets"]) == (2, 2)
        assert f.attrs["soc_operator"] == "somf"
        assert list(f.attrs["state_labels"]) == ["S0", "S1", "T1", "T2"]
        index = [0, 1, 2, 4, 5, 6, 7]
        assert list(f["step"][()]) == index
        kept = rows[index]
        np.testing.assert_array_equal(f["active"][()], kept["active_mch"])
        np.testing.assert_array_equal(f["populations"][()], kept["populations_mch"])
        np.testing.assert_array_equal(f["energies"][()], kept["energies_sf"])
        # spin-free hops (PR1): the active spin-free state of the previous log row and of
        # this one
        assert list(f["hop_from"][()]) == [-1, -1, 3, -1, 2, -1, -1]
        assert list(f["hop_to"][()]) == [-1, -1, 2, -1, 0, -1, -1]
        assert list(f["hop_from_diag"][()]) == [-1, -1, 4, -1, 3, -1, -1]
        assert list(f["hop_to_diag"][()]) == [-1, -1, 3, -1, 0, -1, -1]
        np.testing.assert_array_equal(f["active_diag"][()], kept["active"])
        np.testing.assert_array_equal(f["energies_diag"][()], kept["energies_diag"])
        np.testing.assert_array_equal(
            f["populations_diag"][()], kept["c_real"] ** 2 + kept["c_imag"] ** 2
        )
        assert f["populations_diag"].shape == (7, 8) and f["populations"].shape == (7, 4)
        assert f["coefficients_real"].shape == (7, 8) and f["frustrated"][5] == 1
        for name, dataset in f.items():
            assert "units" in dataset.attrs, name


def _substep_row(dtype, step, ticks, *, active_mch, hop_to=-1):
    row = _soc_row(dtype, step, active_mch=active_mch, hop_to=hop_to)
    row["grid_step"], row["ticks"] = step, ticks
    return row


def test_output_h5_keeps_a_spin_free_change_on_a_substep_row(tmp_path):
    # Task 7 fix ruling: a substep row of a halved interval with no event is dropped, unless
    # the active spin-free state changes there; so at every hop record of output.h5 hop_from
    # is the previous record's active state, also before a hop within T1
    h5py = pytest.importorskip("h5py")
    dtype = log_dtype(8, 6, n_spin_free=4)
    rows = np.stack(
        [
            _soc_row(dtype, 0, active_mch=1),  # S1
            _substep_row(dtype, 0, 1, active_mch=2),  # S1 -> T1 without a hop: kept
            _substep_row(dtype, 0, 2, active_mch=2),  # no change, no event: dropped
            _soc_row(dtype, 1, active_mch=0, hop_to=0),  # T1 -> S0 at a hop
            _substep_row(dtype, 1, 1, active_mch=2),  # S0 -> T1 without a hop: kept
            _soc_row(dtype, 2, active_mch=2, hop_to=5),  # a hop within T1
            _soc_row(dtype, 3, active_mch=2),
        ]
    )
    path = tmp_path / "output.h5"
    write_output_h5(
        path,
        rows,
        labels=["S0", "S1", "T1", "T2"],
        n_atoms=2,
        output_every=1,
        attrs={"outcome": "finished"},
        n_singlets=2,
        n_triplets=2,
    )
    with h5py.File(path, "r") as f:
        assert list(f["ticks"][()]) == [0, 1, 0, 1, 0, 0]
        active, hop_from, hop_to = f["active"][()], f["hop_from"][()], f["hop_to"][()]
    assert list(active) == [1, 2, 0, 2, 2, 2]
    assert list(hop_from) == [-1, -1, 2, -1, 2, -1]
    assert list(hop_to) == [-1, -1, 0, -1, 2, -1]
    hops = np.flatnonzero(hop_to >= 0)
    np.testing.assert_array_equal(hop_from[hops], active[hops - 1])


def test_the_singlet_output_h5_keeps_the_rows_it_kept_before(tmp_path):
    # schema 1 is unchanged: a substep row without an event is dropped whatever its `active`
    h5py = pytest.importorskip("h5py")
    dtype = log_dtype(2, 6)
    first, sub, last = _row(dtype, 0), _row(dtype, 0), _row(dtype, 1)
    sub["ticks"], sub["active"] = 1, 1
    path = tmp_path / "output.h5"
    write_output_h5(
        path,
        np.stack([first, sub, last]),
        labels=["S0", "S1"],
        n_atoms=2,
        output_every=1,
        attrs={},
    )
    with h5py.File(path, "r") as f:
        assert list(f["ticks"][()]) == [0, 0] and list(f["grid_step"][()]) == [0, 1]


def test_output_h5_without_triplets_keeps_schema_1(tmp_path):
    h5py = pytest.importorskip("h5py")
    dtype = log_dtype(2, 6)
    rows = np.stack([_row(dtype, 0), _row(dtype, 1, hop_to=1)])
    for counts in ({}, {"n_singlets": 2, "n_triplets": 0}):
        path = tmp_path / f"o{len(counts)}.h5"
        write_output_h5(
            path, rows, labels=["S0", "S1"], n_atoms=2, output_every=1, attrs={}, **counts
        )
        with h5py.File(path, "r") as f:
            assert f.attrs["schema_version"] == 1
            assert "n_triplets" not in f.attrs and "active_diag" not in f
