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
    for name in (
        "geometry.dat",
        "geometry_hops.dat",
        "geometry_mean.dat",
        "geometry.json",
        "report.md",
    ):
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
    # the coordinates are those of the hop record: the stretch is 0.3 at k == 3 and 0.4 at k == 2
    assert float(hops[0][5]) == pytest.approx(OH + 0.3, abs=1e-9)
    assert float(hops[1][5]) == pytest.approx(OH + 0.4, abs=1e-9)
    mean = _rows(d / "geometry_mean.dat")
    assert [int(r[1]) for r in mean] == [2, 2, 2, 1, 1]
    summary = json.loads((d / "geometry.json").read_text())
    assert summary["used"] == ["traj_00000", "traj_00001"] and summary["skipped"] == []
    assert summary["hops"]["S1->S0"]["n"] == 2
    assert summary["states"]["S1"]["n_times"] == 5 and summary["states"]["S0"]["n_times"] == 3
    assert summary["coordinates"][0] == {
        "kind": "bond",
        "name": "OH1",
        "atoms": [1, 2],
        "units": "angstrom",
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
    with pytest.raises(StageFailedError, match="no selected trajectory has records") as caught:
        _run(ctx)
    message = str(caught.value)
    assert "traj_00000 (no output.h5)" in message and "traj_00001 (no records)" in message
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
    ctx = _context(
        tmp_path, write_input, [("finished", FINISHED)], geometry="[geometry]\nbond.x = [1, 4]\n"
    )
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
    a = _context(
        tmp_path / "a", write_input, [], geometry="[geometry]\nbond.x = [1, 2]\nbond.y = [1, 3]\n"
    )
    b = _context(
        tmp_path / "b", write_input, [], geometry="[geometry]\nbond.y = [1, 3]\nbond.x = [1, 2]\n"
    )
    c = _context(
        tmp_path / "c", write_input, [], geometry="[geometry]\nbond.x = [1, 2]\nbond.y = [1, 3]\n"
    )
    assert stage.fingerprint_inputs(a) == stage.fingerprint_inputs(c)
    assert stage.fingerprint_inputs(a) != stage.fingerprint_inputs(b)
    assert stage.fingerprint_inputs(a) == {
        "geometry": [["bond", "x", [1, 2]], ["bond", "y", [1, 3]]]
    }
