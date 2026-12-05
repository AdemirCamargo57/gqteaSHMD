"""DynamicsStage on the fake LVC backend, called directly (no orchestrator)."""

import json
from pathlib import Path

import pytest

from gqteashmd.config.loader import load_config
from gqteashmd.core.units import HARTREE_IN_EV
from gqteashmd.electronic.factory import electronic_fingerprint
from gqteashmd.errors import StageFailedError, TaskError
from gqteashmd.project.layout import ProjectLayout
from gqteashmd.stages.base import StageContext
from gqteashmd.stages.dynamics import DynamicsStage, run_settings
from gqteashmd.testing import canned_lvc
from gqteashmd.trajectory import runner as runner_module
from gqteashmd.trajectory.runner import RestartError

LVC = Path(__file__).resolve().parents[1] / "data" / "lvc" / "lvc_singlets.template"
ELECTRONIC = '[electronic]\nmethod = "tda"\nbasis = "sto-3g"\nfunctional = "hf"\nsinglets = 3\n'


@pytest.fixture(autouse=True)
def _template(monkeypatch):
    monkeypatch.setenv(canned_lvc.LVC_TEMPLATE_ENV, str(LVC))


def _context(tmp_path, write_input, dynamics="tmax_fs = 2.0\ndt_fs = 0.25\n", seed=7):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = write_input(tmp_path, extra=ELECTRONIC + "[dynamics]\n" + dynamics)
    loaded = load_config(path).config
    cfg = loaded.model_copy(update={"project": loaded.project.model_copy(update={"seed": seed})})
    layout = ProjectLayout(tmp_path / "run")
    model = canned_lvc.canned_model()
    dirs = {name: tmp_path / "run" / name for name in ("00_prepare", "01_sampling", "02_selection")}
    for d in dirs.values():
        d.mkdir(parents=True)
    canned_lvc.write_canned_molecule(dirs["00_prepare"], model)
    canned_lvc.write_canned_samples(dirs["01_sampling"], model, 4)
    canned_lvc.write_canned_trajectories(dirs["02_selection"], [(1, "S1"), (2, "S2")], seed)
    upstream = {
        "prepare": dirs["00_prepare"],
        "sampling": dirs["01_sampling"],
        "selection": dirs["02_selection"],
    }
    stage_dir = tmp_path / "run" / "03_dynamics"
    stage_dir.mkdir()
    return StageContext(cfg, layout, stage_dir, upstream)


def _stage():
    return DynamicsStage(
        backend_factory=canned_lvc.lvc_backend_factory, required_modules=("h5py>=3.9",)
    )


def _run_all(ctx, stage):
    results = {}
    for task in stage.plan(ctx):
        task_dir = ctx.stage_dir / "tasks" / task.task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        results[task.task_id] = stage.run_task(ctx, task, task_dir)
    return results


def test_plan_run_and_finalize(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    tasks = stage.plan(ctx)
    assert [t.task_id for t in tasks] == ["traj_00000", "traj_00001"]
    assert tasks[1].payload["sample"] == 2 and tasks[1].payload["state"] == "S2"
    results = _run_all(ctx, stage)
    assert {r["outcome"] for r in results.values()} == {"finished"}
    assert results["traj_00000"]["t_final_fs"] == pytest.approx(2.0)
    stage.finalize(ctx, results)
    summary = json.loads((ctx.stage_dir / "dynamics_summary.json").read_text())
    assert summary["outcomes"]["finished"] == 2 and summary["missing_output"] == []
    assert (ctx.stage_dir / "dynamics_summary.md").exists()


def test_the_seed_reaches_the_trajectories(tmp_path, write_input):
    _run_all(_context(tmp_path / "a", write_input, seed=7), _stage())
    _run_all(_context(tmp_path / "b", write_input, seed=7), _stage())
    _run_all(_context(tmp_path / "c", write_input, seed=8), _stage())

    def read(root):
        return (root / "run/03_dynamics/tasks/traj_00001/steps.log").read_bytes()

    assert read(tmp_path / "a") == read(tmp_path / "b") != read(tmp_path / "c")


def test_fingerprint_and_reopen(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    fp = stage.fingerprint_inputs(ctx)
    assert "tmax_fs" not in fp["dynamics"] and "max_failed_fraction" not in fp["dynamics"]
    assert fp["dynamics"]["output_every"] == 1 and fp["project_seed"] == 7
    assert fp["electronic"]["overlap_norm_kept"] == 0.9999
    results = _run_all(ctx, stage)
    assert stage.reopen_tasks(ctx, results) == []
    longer = ctx.config.dynamics.model_copy(update={"tmax_fs": 3.0})
    ctx2 = StageContext(
        ctx.config.model_copy(update={"dynamics": longer}), ctx.layout, ctx.stage_dir, ctx.upstream
    )
    assert stage.reopen_tasks(ctx2, results) == ["traj_00000", "traj_00001"]


def test_enabled_and_check_config(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    assert stage.enabled(ctx.config)
    assert not stage.enabled(ctx.config.model_copy(update={"dynamics": None}))
    one = ctx.config.electronic.model_copy(update={"singlets": 1})
    assert (
        "singlets >= 2" in stage.check_config(ctx.config.model_copy(update={"electronic": one}))[0]
    )


def test_bad_upstream_data_is_a_non_retryable_task_error(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    task = stage.plan(ctx)[0]
    bad = type(task)(task.task_id, {**task.payload, "sample": 99})
    with pytest.raises(TaskError, match="--rerun-from sampling") as info:
        stage.run_task(ctx, bad, ctx.stage_dir / "x")
    assert info.value.retryable is False
    bad = type(task)(task.task_id, {**task.payload, "rng": {"stage": "dynamics", "task_index": 5}})
    with pytest.raises(TaskError, match="--rerun-from selection"):
        stage.run_task(ctx, bad, ctx.stage_dir / "y")


@pytest.mark.parametrize("damage", ["log", "current"])
def test_an_unusable_restart_advises_rerun_from_dynamics(tmp_path, write_input, damage):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    task = stage.plan(ctx)[0]
    task_dir = ctx.stage_dir / "tasks" / task.task_id
    task_dir.mkdir(parents=True)
    stage.run_task(ctx, task, task_dir)
    if damage == "log":
        log_file = task_dir / "steps.log"
        log_file.write_bytes(log_file.read_bytes()[:100])  # below the restart's record count
    else:
        (task_dir / "restart" / "current").write_text("garbage\n")
    with pytest.raises(TaskError, match="--rerun-from dynamics") as info:
        stage.run_task(ctx, task, task_dir)
    assert info.value.retryable is False
    assert isinstance(info.value.__cause__, RestartError)


def test_another_value_error_is_reported_without_rerun_advice(tmp_path, write_input, monkeypatch):
    def failing_step(*args, **kwargs):
        raise ValueError("injected failure inside a step")

    monkeypatch.setattr(runner_module, "step", failing_step)
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    task = stage.plan(ctx)[0]
    task_dir = ctx.stage_dir / "tasks" / task.task_id
    task_dir.mkdir(parents=True)
    with pytest.raises(TaskError, match="trajectory traj_00000: injected failure") as info:
        stage.run_task(ctx, task, task_dir)
    assert info.value.retryable is False
    assert "--rerun-from" not in str(info.value)


def test_no_results_fails_the_stage(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    with pytest.raises(StageFailedError):
        _stage().finalize(ctx, {})


def test_run_settings_converts_units(tmp_path, write_input):
    ctx = _context(
        tmp_path, write_input, dynamics="tmax_fs = 2.0\ndt_fs = 0.25\nstop_after_s0_fs = 1.0\n"
    )
    settings = run_settings(ctx.config.dynamics)
    assert settings.n_grid_steps == 8 and settings.options.coupling == "overlap"
    assert settings.stop_after_s0_au == pytest.approx(1.0 / 0.024188843265857)
    assert settings.energy_jump_limit_au == pytest.approx(0.1 / HARTREE_IN_EV)


def test_n_steps_is_the_same_run_as_the_equal_tmax_fs(tmp_path, write_input):
    by_time = _context(tmp_path / "t", write_input, dynamics="tmax_fs = 2.0\ndt_fs = 0.25\n")
    by_steps = _context(tmp_path / "s", write_input, dynamics="n_steps = 8\ndt_fs = 0.25\n")
    stage = _stage()
    assert stage.fingerprint_inputs(by_steps) == stage.fingerprint_inputs(by_time)
    assert run_settings(by_steps.config.dynamics) == run_settings(by_time.config.dynamics)
    results = _run_all(by_steps, stage)
    assert [r["t_final_fs"] for r in results.values()] == [pytest.approx(2.0)] * 2
    assert stage.reopen_tasks(by_steps, results) == []
    stage.finalize(by_steps, results)
    summary = json.loads((by_steps.stage_dir / "dynamics_summary.json").read_text())
    assert (summary["tmax_fs"], summary["n_steps"], summary["dt_fs"]) == (2.0, 8, 0.25)
    assert "tmax: 2.0 fs (8 steps)" in (by_steps.stage_dir / "dynamics_summary.md").read_text()


def test_raising_n_steps_reopens_the_finished_trajectories(tmp_path, write_input):
    ctx = _context(tmp_path, write_input, dynamics="n_steps = 8\ndt_fs = 0.25\n")
    stage = _stage()
    results = _run_all(ctx, stage)
    longer = ctx.config.dynamics.model_copy(update={"n_steps": 12})
    ctx2 = StageContext(
        ctx.config.model_copy(update={"dynamics": longer}), ctx.layout, ctx.stage_dir, ctx.upstream
    )
    assert stage.fingerprint_inputs(ctx2) == stage.fingerprint_inputs(ctx)
    assert stage.reopen_tasks(ctx2, results) == ["traj_00000", "traj_00001"]


def test_finalize_reports_rejection_signals_and_resumes(tmp_path, write_input, caplog):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    results = _run_all(ctx, stage)
    results["traj_00000"] = {
        **results["traj_00000"],
        "rejections_by_signal": {"overlap": 2, "rung": 1},
        "resumes": ["gen_00000003"],
    }
    results["traj_00001"] = {**results["traj_00001"], "rejections_by_signal": {"overlap": 1}}
    with caplog.at_level("INFO", logger="gqteashmd.stages.dynamics"):
        stage.finalize(ctx, results)
    summary = json.loads((ctx.stage_dir / "dynamics_summary.json").read_text())
    rows = {r["task"]: r for r in summary["trajectories"]}
    assert rows["traj_00000"]["rejections_by_signal"] == {"overlap": 2, "rung": 1}
    assert rows["traj_00000"]["n_resumes"] == 1 and rows["traj_00001"]["n_resumes"] == 0
    assert summary["totals"]["rejections_by_signal"] == {"overlap": 3, "rung": 1}
    assert "traj_00000 resumed from restart generation(s) gen_00000003" in caplog.text
    assert "rejections by signal" in (ctx.stage_dir / "dynamics_summary.md").read_text()


def test_the_stage_version_is_three():
    assert DynamicsStage.version == 3


def test_fingerprint_carries_the_electronic_fingerprint(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    fp = _stage().fingerprint_inputs(ctx)["electronic"]
    assert fp == electronic_fingerprint(ctx.config.electronic)


def test_pyscf_backend_reference_is_the_sampling_equilibrium(tmp_path, write_input, monkeypatch):
    import numpy as np

    from gqteashmd.stages import dynamics as dynamics_module
    from gqteashmd.vib.artifacts import read_samples_h5

    ctx = _context(tmp_path, write_input)
    seen = {}

    def spy(ctx, stage_name, molecule, task_dir, *, reference_coords_bohr, settings=None):
        seen["reference"] = np.asarray(reference_coords_bohr)
        return "backend"

    monkeypatch.setattr(dynamics_module, "stage_backend", spy)
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    assert dynamics_module._pyscf_backend(ctx, None, task_dir) == "backend"
    expected = read_samples_h5(ctx.upstream_dir("sampling") / "samples.h5")["equilibrium_bohr"]
    np.testing.assert_array_equal(seen["reference"], expected)


MAIN_DYNAMICS_FINGERPRINT_KEYS = {
    "dt_fs",
    "nsubsteps",
    "coupling",
    "hopping",
    "ekin_correction",
    "frustrated",
    "decoherence",
    "decoherence_param_Eh",
    "edc_convention",
    "substep_interpolation",
    "energy_drift_limit_eV",
    "energy_jump_limit_eV",
    "stop_after_s0_fs",
    "overlap_threshold",
    "max_step_halvings",
    "output_every",
}


def test_hop_energy_reaches_the_options_and_the_fingerprint_only_when_set(tmp_path, write_input):
    default = _context(tmp_path / "a", write_input)
    assert run_settings(default.config.dynamics).options.hop_energy == "current"
    fp_default = _stage().fingerprint_inputs(default)["dynamics"]
    # the default leaves the fingerprint as before the option existed (4e61daa), so projects
    # made before the key stay up to date
    assert set(fp_default) == MAIN_DYNAMICS_FINGERPRINT_KEYS
    lines = 'tmax_fs = 2.0\ndt_fs = 0.25\nhop_energy = "previous"\n'
    previous = _context(tmp_path / "b", write_input, dynamics=lines)
    assert run_settings(previous.config.dynamics).options.hop_energy == "previous"
    fp_previous = _stage().fingerprint_inputs(previous)["dynamics"]
    assert fp_previous["hop_energy"] == "previous"
    assert {k: v for k, v in fp_previous.items() if k != "hop_energy"} == fp_default


THIOFORMALDEHYDE = Path(__file__).resolve().parents[1] / "data" / "thioformaldehyde.xyz"
AMMONIA_XYZ = (
    "4\nammonia\nN 0.0 0.0 0.1\nH 0.0 0.94 -0.27\nH 0.81 -0.47 -0.27\nH -0.81 -0.47 -0.27\n"
)


def _with_triplets(ctx, geometry, *, soc_operator="effective_charge", triplets=2):
    electronic = ctx.config.electronic.model_copy(
        update={"triplets": triplets, "soc_operator": soc_operator}
    )
    molecule = ctx.config.molecule.model_copy(update={"geometry": geometry})
    return ctx.config.model_copy(update={"electronic": electronic, "molecule": molecule})


def test_triplets_are_no_longer_refused(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    two = ctx.config.electronic.model_copy(update={"triplets": 1})
    problems = _stage().check_config(ctx.config.model_copy(update={"electronic": two}))
    assert not [p for p in problems if "is planned" in p]
    assert problems == []


def test_the_effective_charge_operator_names_a_missing_element(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    ammonia = tmp_path / "ammonia.xyz"
    ammonia.write_text(AMMONIA_XYZ)
    problems = _stage().check_config(_with_triplets(ctx, ammonia))
    assert len(problems) == 1
    assert "effective nuclear charge for N (" in problems[0]  # N only, not H
    assert "soc_operator" in problems[0] and "triplets" in problems[0]


def test_the_effective_charge_operator_accepts_h_c_s(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    assert _stage().check_config(_with_triplets(ctx, THIOFORMALDEHYDE)) == []


def test_the_element_check_applies_only_with_triplets_and_effective_charges(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    ammonia = tmp_path / "ammonia.xyz"
    ammonia.write_text(AMMONIA_XYZ)
    stage = _stage()
    assert stage.check_config(_with_triplets(ctx, ammonia, soc_operator="somf")) == []
    assert stage.check_config(_with_triplets(ctx, ammonia, triplets=0)) == []


def test_an_unreadable_geometry_is_left_to_prepare(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    assert _stage().check_config(_with_triplets(ctx, tmp_path / "missing.xyz")) == []
    broken = tmp_path / "broken.xyz"
    broken.write_text("not a geometry\n")
    assert _stage().check_config(_with_triplets(ctx, broken)) == []


def test_the_new_keys_are_left_out_of_the_fingerprint_at_their_defaults(tmp_path, write_input):
    default = _context(tmp_path / "a", write_input)
    fp_default = _stage().fingerprint_inputs(default)["dynamics"]
    assert "gradient_transformation" not in fp_default and "eselect_eV" not in fp_default
    assert set(fp_default) == MAIN_DYNAMICS_FINGERPRINT_KEYS
    explicit = _context(
        tmp_path / "b",
        write_input,
        dynamics='tmax_fs = 2.0\ndt_fs = 0.25\ngradient_transformation = "ngt"\n',
    )
    assert _stage().fingerprint_inputs(explicit)["dynamics"] == fp_default
    for lines, key, value in (
        ('gradient_transformation = "none"\n', "gradient_transformation", "none"),
        ("eselect_eV = 0.5\n", "eselect_eV", 0.5),
    ):
        ctx = _context(
            tmp_path / key, write_input, dynamics="tmax_fs = 2.0\ndt_fs = 0.25\n" + lines
        )
        fp = _stage().fingerprint_inputs(ctx)["dynamics"]
        assert fp[key] == value
        assert {k: v for k, v in fp.items() if k != key} == fp_default


def test_run_settings_passes_the_new_keys(tmp_path, write_input):
    default = _context(tmp_path / "a", write_input)
    options = run_settings(default.config.dynamics).options
    assert options.gradient_transformation == "ngt" and options.eselect_Eh is None
    lines = 'tmax_fs = 2.0\ndt_fs = 0.25\ngradient_transformation = "none"\neselect_eV = 0.5\n'
    ctx = _context(tmp_path / "b", write_input, dynamics=lines)
    options = run_settings(ctx.config.dynamics).options
    assert options.gradient_transformation == "none"
    assert options.eselect_Eh == 0.5 / HARTREE_IN_EV


# ---------------------------------------------------------------- triplets (sub-project 3)
LVC_SOC = Path(__file__).resolve().parents[1] / "data" / "lvc" / "lvc_soc.template"
ELECTRONIC_SOC = (
    '[electronic]\nmethod = "tda"\nbasis = "sto-3g"\nfunctional = "hf"\nsinglets = 2\n'
    'triplets = 2\nsoc_operator = "effective_charge"\n'
)


def _soc_context(
    tmp_path, write_input, monkeypatch, entries=((1, "S1"), (2, "S1")), dynamics_extra=""
):
    monkeypatch.setenv(canned_lvc.LVC_TEMPLATE_ENV, str(LVC_SOC))
    monkeypatch.setenv(canned_lvc.LVC_SOC_ENV, "1")
    tmp_path.mkdir(parents=True, exist_ok=True)
    dynamics = '[dynamics]\ntmax_fs = 2.0\ndt_fs = 0.25\ngradient_transformation = "none"\n'
    dynamics += dynamics_extra
    cfg = load_config(write_input(tmp_path, extra=ELECTRONIC_SOC + dynamics)).config
    layout = ProjectLayout(tmp_path / "run")
    model = canned_lvc.canned_model()
    dirs = {name: tmp_path / "run" / name for name in ("00_prepare", "01_sampling", "02_selection")}
    for d in dirs.values():
        d.mkdir(parents=True)
    canned_lvc.write_canned_molecule(dirs["00_prepare"], model)
    canned_lvc.write_canned_samples(dirs["01_sampling"], model, 4)
    canned_lvc.write_canned_trajectories(dirs["02_selection"], list(entries), cfg.project.seed)
    upstream = {
        "prepare": dirs["00_prepare"],
        "sampling": dirs["01_sampling"],
        "selection": dirs["02_selection"],
    }
    stage_dir = tmp_path / "run" / "03_dynamics"
    stage_dir.mkdir()
    return StageContext(cfg, layout, stage_dir, upstream)


def _attrs(path):
    import h5py

    with h5py.File(path, "r") as f:
        return dict(f.attrs)


def test_a_triplet_run_records_the_operator_and_the_final_spin_free_state(
    tmp_path, write_input, monkeypatch
):
    ctx = _soc_context(tmp_path, write_input, monkeypatch)
    assert ctx.config.electronic.soc_operator == "effective_charge"
    stage = _stage()
    results = _run_all(ctx, stage)
    assert {r["outcome"] for r in results.values()} == {"finished"}
    for task_id, result in results.items():
        attrs = _attrs(ctx.stage_dir / "tasks" / task_id / "output.h5")
        assert attrs["soc_operator"] == "effective_charge" and attrs["schema_version"] == 2
        assert attrs["initial_state"] == "S1"
        assert result["final_state"] in ("S0", "S1", "T1", "T2")
    stage.finalize(ctx, results)
    summary = json.loads((ctx.stage_dir / "dynamics_summary.json").read_text())
    for row in summary["trajectories"]:
        assert row["final_state"] == results[row["task"]]["final_state"]
    markdown = (ctx.stage_dir / "dynamics_summary.md").read_text()
    assert "| final state |" in markdown


def test_a_triplet_initial_state_is_refused(tmp_path, write_input, monkeypatch):
    ctx = _soc_context(tmp_path, write_input, monkeypatch, entries=((1, "T1"),))
    stage = _stage()
    task = stage.plan(ctx)[0]
    with pytest.raises(TaskError, match="--rerun-from selection") as info:
        stage.run_task(ctx, task, ctx.stage_dir / "tasks" / task.task_id)
    assert info.value.retryable is False and "singlet" in str(info.value)


def test_without_triplets_the_output_and_the_summary_are_unchanged(tmp_path, write_input):
    ctx = _context(tmp_path, write_input)
    stage = _stage()
    results = _run_all(ctx, stage)
    for task_id, result in results.items():
        assert "final_state" not in result
        attrs = _attrs(ctx.stage_dir / "tasks" / task_id / "output.h5")
        assert "soc_operator" not in attrs and attrs["schema_version"] == 1
    stage.finalize(ctx, results)
    summary = json.loads((ctx.stage_dir / "dynamics_summary.json").read_text())
    assert all("final_state" not in row for row in summary["trajectories"])
    assert "final state" not in (ctx.stage_dir / "dynamics_summary.md").read_text()


@pytest.mark.parametrize("eselect_eV", [None, 0.5])
def test_eselect_reaches_the_backend_model(tmp_path, write_input, monkeypatch, eselect_eV):
    from gqteashmd.stages import dynamics as dynamics_module
    from gqteashmd.trajectory.model import BackendModel

    built = []

    class Recording(BackendModel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(dynamics_module, "BackendModel", Recording)
    extra = "" if eselect_eV is None else f"eselect_eV = {eselect_eV}\n"
    ctx = _soc_context(
        tmp_path, write_input, monkeypatch, entries=((1, "S1"),), dynamics_extra=extra
    )
    results = _run_all(ctx, _stage())
    assert results["traj_00000"]["outcome"] == "finished"
    assert len(built) == 1
    expected = None if eselect_eV is None else eselect_eV / HARTREE_IN_EV
    assert built[0].eselect_Eh == expected
