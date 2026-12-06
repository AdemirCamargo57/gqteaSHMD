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
