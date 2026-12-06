"""The trajectory runner on the fake backend (fast tier; spec sections 3.2-6)."""

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gqteashmd.core.units import AU_TIME_IN_FS, HARTREE_IN_EV
from gqteashmd.dynamics.driver import initial_state, kinetic_energy, step
from gqteashmd.dynamics.lvc import LVCModel, lvc_wigner_samples
from gqteashmd.dynamics.options import DynamicsOptions
from gqteashmd.dynamics.randomness import GeneratorSource, ReplaySource
from gqteashmd.dynamics.representation import diagonal_energies, mch_coefficients, mch_state
from gqteashmd.dynamics.restart import load_state
from gqteashmd.errors import ElectronicStructureError
from gqteashmd.testing.fake_backend import ModelBackend, SimulatedCrash
from gqteashmd.trajectory import runner as runner_module
from gqteashmd.trajectory.model import BackendModel
from gqteashmd.trajectory.runner import (
    InitialConditions,
    Progress,
    RestartError,
    RunSettings,
    TrajectoryRunner,
)
from gqteashmd.trajectory.spin_expansion import spin_free_index, spin_free_populations
from gqteashmd.trajectory.store import RestartStore, StepLog

LVC = Path(__file__).resolve().parents[1] / "data" / "lvc" / "lvc_singlets.template"
DT = 10.0
N = 30


def _model():
    return LVCModel.from_template(LVC, spin_orbit=False)


def _initial(model, active=2):
    q, v = lvc_wigner_samples(model, 1, np.random.default_rng(11))
    return InitialConditions(q=q[0], v=v[0], active=active)


def _settings(n=N, **kwargs):
    options = DynamicsOptions(dt_au=DT, coupling="overlap", **kwargs.pop("options", {}))
    return RunSettings(options, tmax_au=n * DT, **kwargs)


def _run(tmp_path, *, name="a", settings=None, faults=None, calls=0, source=None, active=2):
    model = _model()
    adapter = BackendModel(
        ModelBackend(model, faults=faults, calls=calls), model.masses, coupling="overlap"
    )
    runner = TrajectoryRunner(adapter, settings or _settings(), tmp_path / name)
    if source is None:
        source = GeneratorSource(np.random.default_rng(5))
    return runner.run(_initial(model, active), source), tmp_path / name


def _log(directory):
    return StepLog(directory / "steps.log", 3, 9).read()


def test_a_run_finishes_and_writes_its_files(tmp_path):
    h5py = pytest.importorskip("h5py")
    result, d = _run(tmp_path)
    assert result["outcome"] == "finished" and result["n_grid_steps"] == N
    assert result["t_final_fs"] == pytest.approx(N * DT * AU_TIME_IN_FS)
    rows = _log(d)
    assert len(rows) == N + 1 and list(rows["grid_step"]) == list(range(N + 1))
    with h5py.File(d / "output.h5", "r") as f:
        assert f["step"].shape == (N + 1,)
    assert json.loads((d / "progress.json").read_text())["outcome"] == "finished"


def test_a_run_writes_the_text_copies_next_to_output_h5(tmp_path):
    pytest.importorskip("h5py")
    _, d = _run(tmp_path)
    records = [
        line for line in (d / "output.dat").read_text().splitlines() if not line.startswith("#")
    ]
    assert len(records) == N + 1
    frames = (d / "TRAJEC.xyz").read_text().splitlines()
    assert len(frames) == (N + 1) * (2 + 3)  # 9 coordinates = 3 atoms per frame
    assert len((d / "VELOC.xyz").read_text().splitlines()) == len(frames)


def _steps_lines(directory):
    return [x for x in (directory / "steps.dat").read_text().splitlines() if not x.startswith("#")]


def _check_active_columns(directory):
    """output.dat's and steps.dat's active-state columns: the state number and E_tot - E_kin.

    Returns steps.dat's state numbers, one per steps.log record.
    """
    _, data, _ = _h5(directory / "output.h5")
    active = data["active"]
    text = (directory / "output.dat").read_text()
    names = [line.split()[3] for line in text.splitlines() if line.startswith("# column ")]
    table = np.loadtxt(directory / "output.dat", ndmin=2)
    column = {name: table[:, k] for k, name in enumerate(names)}
    np.testing.assert_array_equal(column["active_state"], active)
    np.testing.assert_allclose(
        column["e_active"], column["e_total"] - column["e_kinetic"], rtol=0, atol=1e-9
    )
    lines = [line.split() for line in _steps_lines(directory)]
    for f in lines:
        assert float(f[-1]) == pytest.approx(float(f[3]) - float(f[4]), abs=2e-5)
    return [float(f[-2]) for f in lines]


def test_the_text_files_carry_the_active_state_and_its_energy(tmp_path):
    pytest.importorskip("h5py")
    _, d = _run(tmp_path, source=ReplaySource([0.0] * 200))  # every allowed hop is taken
    rows = _log(d)
    assert (rows["hop_to"] >= 0).any()
    states = _check_active_columns(d)
    assert states == [float(a) for a in rows["active"]]


def test_steps_dat_grows_with_the_log_while_the_run_goes_on(tmp_path, monkeypatch):
    original = RestartStore.write
    seen = []

    def watching(self, fill):  # a restart is written after every accepted (sub)step
        directory = self.directory.parent
        seen.append((len(_log(directory)), len(_steps_lines(directory))))
        return original(self, fill)

    monkeypatch.setattr(RestartStore, "write", watching)
    _, d = _run(tmp_path)
    assert len(seen) > N and all(n_log == n_dat for n_log, n_dat in seen)
    rows = _log(d)
    lines = _steps_lines(d)
    assert len(lines) == len(rows) == N + 1
    for row, line in zip(rows, lines, strict=True):
        f = line.split()
        assert int(f[0]) == row["step"] and f[2] == f"S{row['active']}"
        assert float(f[1]) == pytest.approx(row["time_au"] * AU_TIME_IN_FS, abs=1e-4)
        assert float(f[3]) == pytest.approx(row["e_total"] * HARTREE_IN_EV, abs=1e-5)
        drift = (row["e_total"] - rows[0]["e_total"]) * HARTREE_IN_EV
        assert float(f[5]) == pytest.approx(drift, abs=1e-5)
        populations = row["c_real"] ** 2 + row["c_imag"] ** 2
        assert [float(x) for x in f[12:15]] == pytest.approx(list(populations), abs=1e-6)


@pytest.mark.parametrize("kill", ["in_a_step", "after_the_log_record"])
def test_steps_dat_after_a_resume_equals_an_uninterrupted_run(tmp_path, monkeypatch, kill):
    _, reference = _run(tmp_path, name="ref")
    if kill == "in_a_step":
        with pytest.raises(SimulatedCrash):
            _run(tmp_path, name="b", faults={11: "crash"})
        calls = 10
    else:  # steps.log and steps.dat hold a record the restart does not
        original = RestartStore.write
        count = {"n": 0}

        def flaky(self, fill):
            count["n"] += 1
            if count["n"] == 10:
                raise SimulatedCrash("killed after the log record, before the restart")
            return original(self, fill)

        monkeypatch.setattr(RestartStore, "write", flaky)
        with pytest.raises(SimulatedCrash):
            _run(tmp_path, name="b")
        monkeypatch.setattr(RestartStore, "write", original)
        assert len(_steps_lines(tmp_path / "b")) == len(_log(tmp_path / "b")) == 10
        calls = 10
    result, d = _run(tmp_path, name="b", calls=calls)
    assert result["outcome"] == "finished" and result["resumes"]
    assert (d / "steps.dat").read_text() == (reference / "steps.dat").read_text()


def test_the_runner_equals_the_manual_core_loop(tmp_path):
    model = _model()
    adapter = BackendModel(ModelBackend(model), model.masses, coupling="overlap")
    init = _initial(model)
    options = _settings().options
    adapter.active = init.active
    state = initial_state(adapter, init.q, init.v, init.active, options=options)
    source = GeneratorSource(np.random.default_rng(5))
    expected = []
    for _ in range(N):
        adapter.active = state.active
        state, record = step(adapter, state, options, source)
        if record.hop_to is not None:
            state = adapter.refresh_active_gradient(state)
        expected.append(record)
    _, d = _run(tmp_path)
    rows = _log(d)[1:]
    for row, record in zip(rows, expected, strict=True):
        np.testing.assert_array_equal(row["q"], record.q)
        np.testing.assert_array_equal(row["c_real"] + 1j * row["c_imag"], record.c)
        assert (row["active"], row["e_total"], row["random_number"]) == (
            record.active,
            record.e_total,
            record.random_number,
        )


@pytest.mark.parametrize("crash_call", [2, 11, 25])
def test_a_crash_and_resume_is_bit_identical(tmp_path, crash_call):
    _, reference = _run(tmp_path, name="ref")
    with pytest.raises(SimulatedCrash):
        _run(tmp_path, name="b", faults={crash_call: "crash"})
    result, d = _run(tmp_path, name="b", calls=crash_call - 1)
    assert result["outcome"] == "finished"
    assert _log(d).tobytes() == _log(reference).tobytes()


def test_a_kill_between_the_log_and_the_restart_is_bit_identical(tmp_path, monkeypatch):
    _, reference = _run(tmp_path, name="ref")
    original = RestartStore.write
    count = {"n": 0}

    def flaky(self, fill):
        count["n"] += 1
        if count["n"] == 10:
            raise SimulatedCrash("killed after the log record, before the restart")
        return original(self, fill)

    monkeypatch.setattr(RestartStore, "write", flaky)
    with pytest.raises(SimulatedCrash):
        _run(tmp_path, name="b")
    monkeypatch.setattr(RestartStore, "write", original)
    calls = 10  # compute calls made before the kill: step 0 and steps 1..9
    _run(tmp_path, name="b", calls=calls)
    assert _log(tmp_path / "b").tobytes() == _log(reference).tobytes()


def test_extension_continues_a_finished_trajectory(tmp_path):
    _, reference = _run(tmp_path, name="ref", settings=_settings(2 * N))
    first, d = _run(tmp_path, name="b", settings=_settings(N))
    assert first["outcome"] == "finished"
    again, _ = _run(tmp_path, name="b", settings=_settings(N))
    assert again["n_steps"] == first["n_steps"]  # nothing recomputed
    longer, _ = _run(tmp_path, name="b", settings=_settings(2 * N))
    assert longer["outcome"] == "finished" and longer["n_grid_steps"] == 2 * N
    assert _log(d).tobytes() == _log(reference).tobytes()


def test_energy_drift_outcome(tmp_path):
    result, d = _run(tmp_path, settings=_settings(options={"energy_drift_limit_au": 1e-14}))
    assert result["outcome"] == "energy_drift" and result["n_grid_steps"] == 1
    again, _ = _run(tmp_path, settings=_settings(options={"energy_drift_limit_au": 1e-14}))
    # a final outcome stays; the second call resumed from the final generation, and says so
    assert again["resumes"] == ["gen_00000001"]
    same = {"wall_time_s": again["wall_time_s"], "resumes": again["resumes"]}
    assert again == {**result, **same}


def test_stopped_in_s0_outcome(tmp_path):
    settings = _settings(stop_after_s0_au=3 * DT, options={"hopping": "none"})  # stays in S0
    result, _ = _run(tmp_path, settings=settings, active=0)
    assert result["outcome"] == "stopped_in_s0" and result["n_grid_steps"] == 3


def test_a_failure_at_step_0(tmp_path):
    h5py = pytest.importorskip("h5py")
    result, d = _run(tmp_path, faults={1: "error"})
    assert result["outcome"] == "electronic_failure" and result["t_final_fs"] == 0.0
    assert "step 0" in result["message"]
    assert RestartStore(d / "restart").current() is None
    with h5py.File(d / "output.h5", "r") as f:
        assert f["step"].shape == (0,)


def test_a_retryable_error_propagates_and_resumes(tmp_path):
    _, reference = _run(tmp_path, name="ref")
    with pytest.raises(ElectronicStructureError) as info:
        _run(tmp_path, name="b", faults={4: "retryable"})
    assert info.value.retryable
    _run(tmp_path, name="b", calls=3)
    assert _log(tmp_path / "b").tobytes() == _log(reference).tobytes()


def test_one_low_overlap_halves_one_interval(tmp_path):
    result, d = _run(tmp_path, faults={6: "low_overlap"})
    assert result["outcome"] == "finished" and result["n_rejections"] == 1
    rows = _log(d)
    assert len(rows) == N + 2  # one interval in two halves
    half, whole = rows[5], rows[6]
    assert (half["grid_step"], half["ticks"], half["depth"], half["rejections"]) == (4, 4, 1, 1)
    assert (whole["grid_step"], whole["ticks"], whole["depth"]) == (5, 0, 1)
    assert half["time_au"] == 4.5 * DT and whole["time_au"] == 5 * DT
    assert rows[7]["depth"] == 0


def test_a_rejected_step_returns_its_random_number(tmp_path):
    values = list(np.linspace(0.01, 0.99, 200))
    result, d = _run(tmp_path, faults={6: "low_overlap"}, source=ReplaySource(values))
    rows = _log(d)
    np.testing.assert_array_equal(rows["random_number"][1:], values[: result["n_steps"]])


@pytest.mark.parametrize(
    ("kind", "outcome"), [("low_overlap", "overlap_failure"), ("error", "electronic_failure")]
)
def test_a_persistent_signal_ends_the_trajectory(tmp_path, kind, outcome):
    result, d = _run(tmp_path, faults={c: kind for c in (6, 7, 8, 9)})
    assert result["outcome"] == outcome and result["n_rejections"] == 4
    assert result["n_grid_steps"] == 4 and "fs" in result["message"]
    state, _ = load_state(
        RestartStore(d / "restart").current() / "state.npz",
        BackendModel(ModelBackend(_model()), _model().masses, coupling="overlap"),
    )
    assert state.step == 4  # the restart holds the last accepted state


def test_a_persistent_rung_change_is_accepted_at_the_smallest_step(tmp_path):
    result, d = _run(tmp_path, faults={c: "rung" for c in (6, 7, 8, 9)})
    assert result["outcome"] == "finished"
    assert (result["n_rejections"], result["n_flagged"]) == (3, 1)
    rows = _log(d)
    flagged = rows[rows["rung_changed"] != 0]
    assert len(flagged) == 1 and flagged[0]["depth"] == 3 and flagged[0]["ticks"] == 1


def test_a_resume_inside_a_halved_interval_is_bit_identical(tmp_path):
    _, reference = _run(tmp_path, name="ref", faults={6: "low_overlap"})
    with pytest.raises(SimulatedCrash):
        _run(tmp_path, name="b", faults={6: "low_overlap", 8: "crash"})
    _run(tmp_path, name="b", faults={6: "low_overlap"}, calls=7)
    assert _log(tmp_path / "b").tobytes() == _log(reference).tobytes()


def test_hops_leave_a_finite_active_gradient_in_the_restart(tmp_path):
    result, d = _run(tmp_path, source=ReplaySource([0.0] * 200))
    assert result["n_hops"] > 0
    rows = _log(d)
    assert np.all(np.isfinite(rows["e_total"])) and np.all(np.isfinite(rows["q"]))
    model = BackendModel(ModelBackend(_model()), _model().masses, coupling="overlap")
    state, _ = load_state(RestartStore(d / "restart").current() / "state.npz", model)
    assert np.all(np.isfinite(state.snapshot.gradients[state.active]))


@pytest.mark.parametrize("rule", ["previous", "current"])
def test_hop_energy_previous_pins_every_hop_record_in_the_log(tmp_path, rule):
    """With hop_energy = "previous" every accepted hop record of steps.log (a substep inside a
    halved interval included) has the e_total of the record before it; "current" does not."""
    settings = _settings(options={"hop_energy": rule})
    faults = {6: "low_overlap", 12: "rung"}  # two halved intervals, hops around them
    result, d = _run(tmp_path, settings=settings, faults=faults, source=ReplaySource([0.0] * 400))
    assert result["n_hops"] > 0 and result["n_rejections"] >= 2
    rows = _log(d)
    assert rows["depth"].max() > 0  # substeps of a halved interval are in the log
    hops = [i for i in range(1, len(rows)) if rows["hop_to"][i] >= 0]
    assert hops
    diffs = [abs(rows["e_total"][i] - rows["e_total"][i - 1]) for i in hops]
    if rule == "previous":
        assert max(diffs) <= 1e-10, max(diffs)
    else:
        assert max(diffs) > 1e-8, max(diffs)  # the test can tell the two rules apart


@pytest.mark.parametrize("damage", ["current", "log", "meta", "meta_missing"])
def test_an_unusable_restart_is_a_restart_error(tmp_path, damage):
    _, d = _run(tmp_path, settings=_settings(n=5))
    log_size = (d / "steps.log").stat().st_size
    if damage == "current":
        (d / "restart" / "current").write_text("garbage\n")
    elif damage == "log":
        (d / "steps.log").write_bytes(b"")  # fewer records than the restart's count
    else:
        generation = RestartStore(d / "restart").current()
        meta = json.loads((generation / "meta.json").read_text())
        if damage == "meta":
            meta["unknown_key"] = 1
        else:
            del meta["log_records"]  # its default 0 would cut steps.log to nothing
        (generation / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(RestartError, match="cannot resume"):
        _run(tmp_path, settings=_settings(n=5))
    if damage == "meta_missing":
        assert (d / "steps.log").stat().st_size == log_size  # the log is left as it was


def test_progress_from_json_requires_every_field():
    data = Progress(log_records=7).to_json()
    assert Progress.from_json(data) == Progress(log_records=7)
    with pytest.raises(ValueError, match="log_records"):
        Progress.from_json({k: v for k, v in data.items() if k != "log_records"})
    with pytest.raises(ValueError, match="unknown_key"):
        Progress.from_json({**data, "unknown_key": 1})


def test_a_run_removes_temporary_files_left_by_a_kill(tmp_path):
    d = tmp_path / "a"
    (d / "restart").mkdir(parents=True)
    leftovers = [
        d / ".output.h5.4242.tmp",
        d / ".progress.json.4242.tmp",
        d / ".steps.dat.17.tmp",
        d / "restart" / ".current.4242.tmp",
    ]
    for path in leftovers:
        path.write_text("cut")
    keep = d / "notes.tmp"  # not a name an atomic write of ours leaves
    keep.write_text("mine")
    result, _ = _run(tmp_path, settings=_settings(n=3))
    assert result["outcome"] == "finished"
    assert not [p for p in leftovers if p.exists()] and keep.exists()


def test_settings_validation():
    options = DynamicsOptions(dt_au=DT)
    with pytest.raises(ValueError, match="multiple"):
        RunSettings(options, tmax_au=10.5 * DT)
    with pytest.raises(ValueError, match="max_step_halvings"):
        RunSettings(options, tmax_au=10 * DT, max_step_halvings=7)
    assert RunSettings(options, tmax_au=10 * DT).ticks_per_step == 8
    assert runner_module.LOG_FILE == "steps.log"


def test_non_finite_energies_halve_the_interval(tmp_path):
    result, d = _run(tmp_path, faults={6: "nan_energy"})
    assert result["outcome"] == "finished" and result["n_rejections"] == 1
    rows = _log(d)
    assert len(rows) == N + 2
    assert np.all(np.isfinite(rows["e_total"])) and np.all(np.isfinite(rows["q"]))
    assert (rows[5]["grid_step"], rows[5]["ticks"], rows[5]["depth"]) == (4, 4, 1)


def test_persistent_non_finite_energies_end_the_trajectory(tmp_path):
    result, _ = _run(tmp_path, faults={c: "nan_energy" for c in (6, 7, 8, 9)})
    assert result["outcome"] == "electronic_failure" and result["n_rejections"] == 4
    assert "fs" in result["message"] and "non-finite" in result["message"]


def test_a_failed_gradient_refresh_after_a_hop_rejects_the_step(tmp_path):
    _, reference = _run(tmp_path, name="ref", source=ReplaySource([0.0] * 200))
    rows = _log(reference)
    k = int(rows["grid_step"][np.flatnonzero(rows["hop_to"] >= 0)[0]])
    result, d = _run(tmp_path, faults={k + 1: "more_error"}, source=ReplaySource([0.0] * 200))
    assert result["n_rejections"] >= 1
    assert result["outcome"] in {"finished", "electronic_failure", "energy_drift"}
    rows = _log(d)
    assert np.all(np.isfinite(rows["e_total"])) and np.all(np.isfinite(rows["q"]))


def test_rejections_are_counted_by_signal(tmp_path):
    result, _ = _run(tmp_path, faults={6: "low_overlap", 12: "rung", 18: "error"})
    assert result["outcome"] == "finished" and result["n_rejections"] == 3
    assert result["rejections_by_signal"] == {"overlap": 1, "rung": 1, "electronic": 1}


def test_a_persistent_signal_counts_every_rejected_attempt(tmp_path):
    result, _ = _run(tmp_path, faults={c: "low_overlap" for c in (6, 7, 8, 9)})
    assert result["rejections_by_signal"] == {"overlap": 4}


def test_a_resume_is_recorded_with_its_generation(tmp_path):
    with pytest.raises(SimulatedCrash):
        _run(tmp_path, name="b", faults={8: "crash"})
    result, d = _run(tmp_path, name="b", calls=7)
    assert result["outcome"] == "finished"
    assert len(result["resumes"]) == 1 and result["resumes"][0].startswith("gen_")
    fresh, _ = _run(tmp_path, name="c")
    assert fresh["resumes"] == [] and fresh["rejections_by_signal"] == {}


F1 = 0.1 / HARTREE_IN_EV  # the stage default, in Eh


def test_without_faults_the_energy_check_rejects_nothing(tmp_path):
    result, _ = _run(tmp_path, settings=_settings(energy_jump_limit_au=F1))
    assert result["outcome"] == "finished" and result["n_rejections"] == 0


def test_one_energy_jump_halves_one_interval(tmp_path):
    result, d = _run(
        tmp_path, settings=_settings(energy_jump_limit_au=F1), faults={6: "energy_jump"}
    )
    assert result["outcome"] == "finished" and result["rejections_by_signal"] == {"energy": 1}
    rows = _log(d)
    assert len(rows) == N + 2
    assert (rows[5]["grid_step"], rows[5]["ticks"], rows[5]["depth"]) == (4, 4, 1)


@pytest.mark.parametrize("crash_call", [5, 6, 8])
def test_a_crash_and_resume_with_an_energy_jump_is_bit_identical(tmp_path, crash_call):
    settings = _settings(energy_jump_limit_au=F1)
    jump = {6: "energy_jump"}
    _, reference = _run(tmp_path, name="ref", settings=settings, faults=jump)
    crashing = {**jump, crash_call: "crash"}
    with pytest.raises(SimulatedCrash):
        _run(tmp_path, name="b", settings=settings, faults=crashing)
    result, d = _run(tmp_path, name="b", settings=settings, faults=jump, calls=crash_call - 1)
    assert result["outcome"] == "finished"
    assert result["rejections_by_signal"] == {"energy": 1}
    assert _log(d).tobytes() == _log(reference).tobytes()


def test_a_persistent_energy_jump_ends_the_trajectory(tmp_path):
    result, _ = _run(
        tmp_path,
        settings=_settings(energy_jump_limit_au=F1),
        faults={c: "energy_jump" for c in range(6, 200)},
    )
    assert result["outcome"] == "electronic_discontinuity"
    assert result["n_rejections"] == 4 and result["n_grid_steps"] == 4
    assert "energy_jump_limit_eV" in result["message"] and "fs" in result["message"]


def test_an_energy_jump_with_a_rung_change_at_the_smallest_step_is_not_accepted(tmp_path):
    faults = {c: "energy_jump_rung" for c in range(6, 200)}
    result, _ = _run(tmp_path, settings=_settings(energy_jump_limit_au=F1), faults=faults)
    assert result["outcome"] == "electronic_discontinuity" and result["n_flagged"] == 0


def test_the_energy_check_is_off_by_default_in_run_settings(tmp_path):
    result, _ = _run(tmp_path, faults={6: "energy_jump"})
    assert result["outcome"] == "finished" and result["n_rejections"] == 0


def test_energy_jump_limit_validation():
    options = DynamicsOptions(dt_au=DT)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="energy_jump_limit_au"):
            RunSettings(options, tmax_au=10 * DT, energy_jump_limit_au=bad)


@pytest.mark.parametrize("rule", ["previous", "current"])
def test_an_energy_jump_at_a_hop_step_is_seen_under_both_rules(tmp_path, rule):
    """An energy jump (every energy + 0.01 Eh) in the call of the first hop step is rejected
    under both rules: under "previous" the hop record's e_total is pinned to the previous
    record's, so only e_total_before_hop shows it (spec section 3)."""
    settings = _settings(options={"hop_energy": rule}, energy_jump_limit_au=F1)
    _, reference = _run(tmp_path, name="ref", settings=settings, source=ReplaySource([0.0] * 400))
    rows = _log(reference)
    hop_row = int(np.flatnonzero(rows["hop_to"] >= 0)[0])
    assert hop_row > 0
    # without rejections log row r is grid step r, computed by call r + 1 (call 1 is step 0)
    result, _ = _run(
        tmp_path,
        name="jump",
        settings=settings,
        faults={hop_row + 1: "energy_jump"},
        source=ReplaySource([0.0] * 400),
    )
    assert result["rejections_by_signal"] == {"energy": 1}, result["rejections_by_signal"]


def test_previous_without_faults_rejects_nothing_new(tmp_path):
    settings = _settings(options={"hop_energy": "previous"}, energy_jump_limit_au=F1)
    result, _ = _run(tmp_path, settings=settings, source=ReplaySource([0.0] * 400))
    assert result["n_hops"] > 0 and result["n_rejections"] == 0


@pytest.mark.parametrize("persistent", [False, True])
def test_a_persistent_energy_jump_at_a_hop_step_ends_the_trajectory(tmp_path, persistent):
    """Spec 4.1 item 4 (final review T1): under "previous" an energy jump at the hop step's
    call that persists through every halved retry (the first substep of each halving, so
    max_step_halvings + 1 calls) ends the trajectory as electronic_discontinuity; a single
    one is rejected once and the trajectory finishes."""
    settings = _settings(options={"hop_energy": "previous"}, energy_jump_limit_au=F1)
    halvings = settings.max_step_halvings
    _, reference = _run(tmp_path, name="ref", settings=settings, source=ReplaySource([0.0] * 400))
    hop_row = int(np.flatnonzero(_log(reference)["hop_to"] >= 0)[0])
    assert hop_row > 0
    first = hop_row + 1  # without rejections log row r is computed by call r + 1
    n_faults = halvings + 1 if persistent else 1
    result, _ = _run(
        tmp_path,
        name="jump",
        settings=settings,
        faults={first + k: "energy_jump" for k in range(n_faults)},
        source=ReplaySource([0.0] * 400),
    )
    assert result["rejections_by_signal"] == {"energy": n_faults}, result
    if persistent:
        assert result["outcome"] == "electronic_discontinuity", result
        assert result["n_grid_steps"] == hop_row - 1
        assert "energy_jump_limit_eV" in result["message"]
    else:
        assert result["outcome"] == "finished", result


# ---------------------------------------------------------------- triplets and SOC (spec 4.1-4.2)

LVC_SOC = LVC.parent / "lvc_soc.template"
SOC_N = 20
SOC_LABELS = ["S0", "S1", "T1", "T2"]
N_SINGLETS, N_TRIPLETS = 2, 2
SPIN_FREE_ROWS = [0, 1, 2, 3]  # expanded index of S0, S1, T1(-1), T2(-1)


def _soc_model(template=LVC_SOC):
    return LVCModel.from_template(template, spin_orbit=True)


def _soc_settings(n=SOC_N, **kwargs):
    options = DynamicsOptions(
        dt_au=DT,
        coupling="overlap",
        gradient_transformation="none",
        hop_energy="current",
        **kwargs.pop("options", {}),
    )
    return RunSettings(options, tmax_au=n * DT, **kwargs)


def _soc_adapter(template=LVC_SOC, **backend):
    model = _soc_model(template)
    return model, BackendModel(ModelBackend(model, **backend), model.masses, coupling="overlap")


def _soc_run(tmp_path, *, name="soc", settings=None, active=1, template=LVC_SOC, **backend):
    model, adapter = _soc_adapter(template, **backend)
    runner = TrajectoryRunner(adapter, settings or _soc_settings(), tmp_path / name)
    q, v = lvc_wigner_samples(model, 1, np.random.default_rng(2))
    initial = InitialConditions(q=q[0], v=v[0], active=active)
    return runner.run(initial, ReplaySource([0.0] * 400)), tmp_path / name


def _soc_log(directory):
    return StepLog(directory / "steps.log", 8, 9, n_spin_free=4).read()


def _h5(path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "r") as f:
        attrs = dict(f.attrs)
        data = {name: f[name][()] for name in f}
        units = {name: f[name].attrs["units"] for name in f}
    return attrs, data, units


def test_a_spin_orbit_run_logs_and_stores_the_spin_free_states(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    seen = []
    original = TrajectoryRunner._append

    def spy(self, state, record, progress, **kwargs):
        seen.append((state, record))
        return original(self, state, record, progress, **kwargs)

    monkeypatch.setattr(TrajectoryRunner, "_append", spy)
    result, d = _soc_run(tmp_path)
    assert result["outcome"] == "finished" and result["n_hops"] > 0
    rows = _soc_log(d)
    assert len(rows) == len(seen) == SOC_N + 1
    assert "u" not in rows.dtype.names  # U itself is not logged
    np.testing.assert_allclose(rows["populations_mch"].sum(axis=1), 1.0, rtol=0, atol=1e-12)
    state0 = seen[0][0]
    assert seen[0][1] is None and state0.u is not None
    expected = [spin_free_index(N_SINGLETS, N_TRIPLETS, mch_state(state0.u, state0.active))]
    expected += [spin_free_index(N_SINGLETS, N_TRIPLETS, r.active_mch) for _, r in seen[1:]]
    assert list(rows["active_mch"]) == expected
    assert expected[0] == 1 and np.any(rows["active"] != rows["active_mch"])
    c0 = mch_coefficients(state0.u, state0.c)
    np.testing.assert_allclose(
        rows["populations_mch"][0],
        spin_free_populations(np.abs(c0) ** 2, N_SINGLETS, N_TRIPLETS),
        rtol=0,
        atol=1e-15,
    )
    for row, (_, record) in zip(rows[1:], seen[1:], strict=True):
        np.testing.assert_array_equal(row["energies_diag"], record.energies_diag)
        np.testing.assert_array_equal(row["energies_sf"], record.energies[SPIN_FREE_ROWS])
        np.testing.assert_allclose(
            row["populations_mch"],
            spin_free_populations(np.abs(record.c_mch) ** 2, N_SINGLETS, N_TRIPLETS),
            rtol=0,
            atol=1e-15,
        )
    hops = np.flatnonzero(rows["hop_to"] >= 0)
    assert hops.size and hops[0] > 0
    assert any(rows["active_mch"][i - 1] < 2 <= rows["active_mch"][i] for i in hops)  # S -> T

    attrs, data, units = _h5(d / "output.h5")
    assert attrs["schema_version"] == 2
    assert (attrs["n_singlets"], attrs["n_triplets"]) == (N_SINGLETS, N_TRIPLETS)
    assert list(attrs["state_labels"]) == SOC_LABELS
    assert set(units) == set(data)  # every dataset has units
    np.testing.assert_array_equal(data["active"], rows["active_mch"])
    np.testing.assert_array_equal(data["populations"], rows["populations_mch"])
    np.testing.assert_array_equal(data["energies"], rows["energies_sf"])
    hop_from = np.full(len(rows), -1)
    hop_to = np.full(len(rows), -1)
    hop_from[hops] = rows["active_mch"][hops - 1]
    hop_to[hops] = rows["active_mch"][hops]
    np.testing.assert_array_equal(data["hop_from"], hop_from)
    np.testing.assert_array_equal(data["hop_to"], hop_to)
    np.testing.assert_array_equal(data["active_diag"], rows["active"])
    np.testing.assert_array_equal(data["hop_from_diag"], rows["hop_from"])
    np.testing.assert_array_equal(data["hop_to_diag"], rows["hop_to"])
    assert data["populations_diag"].shape == (len(rows), 8)
    assert data["energies_diag"].shape == (len(rows), 8)
    assert data["populations"].shape == (len(rows), 4)
    progress = json.loads((d / "progress.json").read_text())
    assert progress["active"] == SOC_LABELS[int(rows["active_mch"][-1])]  # PR6


def test_a_spin_orbit_crash_and_resume_is_bit_identical(tmp_path):
    pytest.importorskip("h5py")
    _, reference = _soc_run(tmp_path, name="ref")
    crash = 12  # call 1 is step 0; calls 2..11 are steps 1..10; the kill is in step 11
    with pytest.raises(SimulatedCrash):
        _soc_run(tmp_path, name="b", faults={crash: "crash"})
    assert len(_soc_log(tmp_path / "b")) == 11
    result, d = _soc_run(tmp_path, name="b", calls=crash - 1)
    assert result["outcome"] == "finished" and len(result["resumes"]) == 1
    assert _soc_log(d).tobytes() == _soc_log(reference).tobytes()
    attrs_a, data_a, _ = _h5(d / "output.h5")
    attrs_b, data_b, _ = _h5(reference / "output.h5")
    assert set(data_a) == set(data_b) and attrs_a.keys() == attrs_b.keys()
    for name in data_a:
        np.testing.assert_array_equal(data_a[name], data_b[name], err_msg=name)
    for key, value in attrs_a.items():
        np.testing.assert_array_equal(value, attrs_b[key], err_msg=key)


def test_steps_dat_of_a_spin_orbit_run_shows_the_spin_free_states(tmp_path):
    pytest.importorskip("h5py")
    _, d = _soc_run(tmp_path)
    rows = _soc_log(d)
    header = (d / "steps.dat").read_text().splitlines()
    assert "E_T2_eV" in header[-1 - len(rows)] and "P_T1" in header[-1 - len(rows)]
    lines = _steps_lines(d)
    assert len(lines) == len(rows)
    hops = 0
    for k, (row, line) in enumerate(zip(rows, lines, strict=True)):
        f = line.split()
        assert f[2] == SOC_LABELS[int(row["active_mch"])]
        assert [float(x) for x in f[13:17]] == pytest.approx(list(row["populations_mch"]), abs=1e-6)
        if row["hop_to"] >= 0:
            hops += 1
            previous = SOC_LABELS[int(rows["active_mch"][k - 1])]
            assert f[7] == f"{previous}->{f[2]}"
    assert hops > 0
    # the state number is the spin-free one; the energy that of the diagonal surface
    assert _check_active_columns(d) == [float(a) for a in rows["active_mch"]]


def test_stop_after_s0_follows_the_active_spin_free_state(tmp_path):
    """PR8: a triplet below S0 puts the S0-dominant diagonal state at index 3, so the core's
    diagonal index alone would never count the trajectory as in S0."""
    template = tmp_path / "lvc_low_t1.template"
    text = LVC_SOC.read_text()
    original_t1 = "   3      1 1.400000000000e-01"
    assert original_t1 in text
    template.write_text(text.replace(original_t1, "   3      1 -5.000000000000e-02"))
    shutil.copy(LVC_SOC.parent / "V0.txt", tmp_path / "V0.txt")
    settings = _soc_settings(10, stop_after_s0_au=3 * DT, options={"hopping": "none"})
    result, d = _soc_run(tmp_path, settings=settings, active=0, template=template)
    rows = _soc_log(d)
    assert rows["active"][0] != 0 and set(rows["active_mch"]) == {0}
    assert result["outcome"] == "stopped_in_s0" and result["n_grid_steps"] == 3


def test_the_energy_jump_fallback_uses_the_diagonal_energy(tmp_path):
    """A restart without last_e_total_au: E_tot(previous) = E^diag_active + K when U is set."""
    model, adapter = _soc_adapter()
    q, v = lvc_wigner_samples(model, 1, np.random.default_rng(2))
    options = _soc_settings().options
    state = initial_state(adapter, q[0], v[0], 1, options=options)
    for _ in range(5):
        adapter.active, adapter.u = state.active, state.u
        state, _ = step(adapter, state, options, ReplaySource([0.99]))
    e_diag = diagonal_energies(state.snapshot.hamiltonian, state.u)
    gap = np.abs(e_diag - state.snapshot.energies)
    k = int(np.argmax(gap))
    assert gap[k] > 1e-3
    state = dataclasses.replace(state, active=k)
    limit = float(gap[k]) / 4
    runner = TrajectoryRunner(adapter, _soc_settings(energy_jump_limit_au=limit), tmp_path / "r")
    previous = float(e_diag[k]) + kinetic_energy(state.v, adapter.masses)
    small = SimpleNamespace(e_total=previous + 0.5 * limit, e_total_before_hop=None)
    large = SimpleNamespace(e_total=previous + 2.0 * limit, e_total_before_hop=None)
    assert runner._energy_jump(state, small, Progress()) is None
    jump = runner._energy_jump(state, large, Progress())
    assert jump == pytest.approx(2.0 * limit, rel=1e-9)
