"""Stage 8: internal coordinates of every trajectory (geometry analysis spec 2026-12-06).

`run_task` reads every selected trajectory's output.h5, computes the `[geometry]` coordinates
from the positions with `gqteashmd.analysis.geometry` and writes the three tables,
geometry.json and report.md in its task directory; `finalize` copies them to the stage
directory and raises when no trajectory had records. The module is not called `geometry.py`
because `stages/geometry.py` holds the stages' geometry helpers.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gqteashmd import __version__
from gqteashmd.analysis import geometry
from gqteashmd.analysis.report import json_safe
from gqteashmd.chem.xyz import parse_xyz
from gqteashmd.config.schema import ShmdConfig
from gqteashmd.core.units import BOHR_IN_ANGSTROM
from gqteashmd.errors import StageFailedError, TaskError
from gqteashmd.excite.artifacts import read_trajectories_json
from gqteashmd.stages.base import Stage, StageContext, TaskSpec
from gqteashmd.trajectory.runner import OUTPUT_FILE
from gqteashmd.trajectory.store import read_output_h5
from gqteashmd.util.fileio import (
    read_json,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)

log = logging.getLogger("gqteashmd.stages.geometry")
TASK = "geometry"
TABLES = ("geometry.dat", "geometry_hops.dat", "geometry_mean.dat")
FILES = (*TABLES, "geometry.json", "report.md")
DYNAMICS_ADVICE = "rerun with --rerun-from dynamics"


def _task_error(message: str) -> TaskError:
    return TaskError(message, retryable=False)


def _coordinates(config: ShmdConfig) -> list[geometry.Coordinate]:
    assert config.geometry is not None
    return geometry.coordinates_from_table(config.geometry.model_dump(mode="json"))


class GeometryStage(Stage):
    name = "geometry"
    version = 1
    depends_on = ("selection", "dynamics")
    config_sections = ("geometry",)
    required_modules: tuple[str, ...] = ("h5py>=3.9",)
    max_failed_fraction = 0.0

    def enabled(self, config: ShmdConfig) -> bool:
        return config.dynamics is not None and config.geometry is not None

    def check_config(self, config: ShmdConfig) -> list[str]:
        """An atom number above the molecule's atoms (spec 1); an unreadable geometry file gives
        no problem here (`validate` and `prepare` report it)."""
        if config.geometry is None:
            return []
        path = config.molecule.geometry
        try:
            n_atoms = len(parse_xyz(path.read_text(encoding="utf-8")).symbols)
        except (OSError, UnicodeDecodeError, ValueError):
            return []
        problems = []
        for c in _coordinates(config):
            beyond = [a + 1 for a in c.atoms if a >= n_atoms]
            if beyond:
                problems.append(
                    f"geometry.{c.column}: atom {beyond[0]} does not exist; "
                    f"{path.name} has {n_atoms} atoms"
                )
        return problems

    def fingerprint_inputs(self, ctx: StageContext) -> dict[str, Any]:
        coords = _coordinates(ctx.config)
        return {"geometry": [[c.kind, c.name, [a + 1 for a in c.atoms]] for c in coords]}

    def plan(self, ctx: StageContext) -> list[TaskSpec]:
        return [TaskSpec(TASK)]

    def run_task(self, ctx: StageContext, task: TaskSpec, task_dir: Path) -> dict[str, Any]:
        dyn = ctx.config.dynamics
        assert dyn is not None
        task_dir = Path(task_dir)
        coords = _coordinates(ctx.config)
        try:
            selected = read_trajectories_json(ctx.upstream_dir("selection") / "trajectories.json")
        except ValueError as exc:
            raise _task_error(f"{exc}; rerun with --rerun-from selection") from exc
        dynamics_dir = ctx.upstream_dir("dynamics")
        trajectories: list[geometry.TrajectoryGeometry] = []
        skipped: list[dict[str, str]] = []
        labels: list[str] | None = None
        n_atoms: int | None = None
        for entry in selected:
            path = ctx.layout.task_dir(dynamics_dir, entry.task_id) / OUTPUT_FILE
            if not path.exists():
                skipped.append({"task": entry.task_id, "reason": "no output.h5"})
                continue
            try:
                data = read_output_h5(path)
                if data.n_records == 0:
                    skipped.append({"task": entry.task_id, "reason": "no records"})
                    continue
                positions = data["positions"]
                these_labels, outcome = list(data.labels), data.outcome
            except (ValueError, KeyError, TypeError) as exc:
                raise _task_error(f"{path}: {exc}; {DYNAMICS_ADVICE}") from exc
            if labels is None:
                labels, n_atoms = these_labels, int(positions.shape[1])
            elif these_labels != labels or positions.shape[1] != n_atoms:
                raise _task_error(
                    f"{path}: its state labels or atom count differ from the first trajectory's; "
                    f"{DYNAMICS_ADVICE}"
                )
            try:
                values = geometry.coordinate_values(positions * BOHR_IN_ANGSTROM, coords)
            except ValueError as exc:
                raise _task_error(
                    f"{path}: {exc}; change [geometry] and run with --rerun-from geometry"
                ) from exc
            trajectories.append(
                geometry.TrajectoryGeometry(
                    task=entry.task_id,
                    outcome=outcome,
                    time_fs=data["time_fs"],
                    grid_step=data["grid_step"],
                    ticks=data["ticks"],
                    active=data["active"],
                    hop_from=data["hop_from"],
                    hop_to=data["hop_to"],
                    values=values,
                )
            )

        summary: dict[str, Any] = {
            "schema_version": 1,
            "gqteashmd_version": __version__,
            "coordinates": [
                {
                    "kind": c.kind,
                    "name": c.name,
                    "atoms": [a + 1 for a in c.atoms],
                    "units": c.units,
                }
                for c in coords
            ],
            "averages": geometry.AVERAGING_RULE,
            "used": [t.task for t in trajectories],
            "skipped": skipped,
            "n_undefined": {},
            "hops": {},
            "states": {},
            "stage_failed": False,
            "error": None,
        }
        if not trajectories:
            for name in TABLES:
                (task_dir / name).unlink(missing_ok=True)
            summary["stage_failed"] = True
            names = ", ".join(f"{s['task']} ({s['reason']})" for s in skipped)
            summary["error"] = (
                f"no selected trajectory has records ({len(skipped)} skipped: {names})"
            )
            write_json_atomic(task_dir / "geometry.json", json_safe(summary))
            write_text_atomic(task_dir / "report.md", geometry.geometry_markdown(summary, None))
            return {"n_used": 0, "n_skipped": len(skipped), "stage_failed": True}

        assert labels is not None
        preamble = [
            f"gqteashmd {__version__} geometry analysis",
            f"project = {ctx.config.project.name}",
            "lengths in angstrom, angles in degrees",
        ]
        mean = geometry.ensemble_mean(
            trajectories, coords, output_every=dyn.output_every, dt_fs=dyn.dt_fs
        )
        write_text_atomic(
            task_dir / "geometry.dat",
            geometry.format_geometry_dat(trajectories, coords, labels, preamble),
        )
        write_text_atomic(
            task_dir / "geometry_hops.dat",
            geometry.format_hops_dat(trajectories, coords, labels, preamble),
        )
        write_text_atomic(
            task_dir / "geometry_mean.dat", geometry.format_mean_dat(mean, coords, preamble)
        )
        summary["n_undefined"] = geometry.undefined_counts(trajectories, coords)
        summary["hops"] = geometry.hop_statistics(trajectories, coords, labels)
        summary["states"] = geometry.state_statistics(
            trajectories, coords, labels, output_every=dyn.output_every
        )
        write_text_atomic(task_dir / "report.md", geometry.geometry_markdown(summary, mean))
        write_json_atomic(task_dir / "geometry.json", json_safe(summary))
        return {"n_used": len(trajectories), "n_skipped": len(skipped), "stage_failed": False}

    def finalize(self, ctx: StageContext, results: Mapping[str, Mapping[str, Any]]) -> None:
        task_dir = ctx.layout.task_dir(ctx.stage_dir, TASK)
        summary = read_json(task_dir / "geometry.json")
        for name in FILES:  # the stage directory mirrors the task: no stale copy survives
            source = task_dir / name
            if source.exists():
                write_bytes_atomic(ctx.stage_dir / name, source.read_bytes())
            else:
                (ctx.stage_dir / name).unlink(missing_ok=True)
        for item in summary["skipped"]:
            log.warning("Stage geometry: %s skipped: %s", item["task"], item["reason"])
        if summary["stage_failed"]:
            raise StageFailedError(str(summary["error"]))
