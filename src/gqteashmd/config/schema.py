"""Input file schema."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StrictInt,
    field_validator,
    model_serializer,
    model_validator,
)


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectSection(_Section):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    directory: Path
    seed: int = Field(default=12345, ge=0)


class MoleculeSection(_Section):
    geometry: Path
    charge: int = 0
    multiplicity: int = Field(default=1, ge=1)


class StageResources(_Section):
    """Per-stage override; unset keys fall back to the global [resources] values."""

    max_parallel_tasks: int | None = Field(default=None, ge=1)
    threads_per_task: int | None = Field(default=None, ge=1)
    memory_mb_per_task: int | None = Field(default=None, ge=100)


@dataclass(frozen=True)
class EffectiveResources:
    max_parallel_tasks: int
    threads_per_task: int
    memory_mb_per_task: int


class ResourcesSection(_Section):
    total_cores: int = Field(ge=1)
    total_memory_mb: int = Field(ge=100)
    max_parallel_tasks: int = Field(default=1, ge=1)
    threads_per_task: int = Field(default=1, ge=1)
    memory_mb_per_task: int = Field(default=2000, ge=100)
    stages: dict[str, StageResources] = Field(default_factory=dict)

    def for_stage(self, name: str) -> EffectiveResources:
        o = self.stages.get(name, StageResources())
        return EffectiveResources(
            max_parallel_tasks=(
                o.max_parallel_tasks
                if o.max_parallel_tasks is not None
                else self.max_parallel_tasks
            ),
            threads_per_task=(
                o.threads_per_task if o.threads_per_task is not None else self.threads_per_task
            ),
            memory_mb_per_task=(
                o.memory_mb_per_task
                if o.memory_mb_per_task is not None
                else self.memory_mb_per_task
            ),
        )

    @model_validator(mode="after")
    def _fits_the_workstation(self) -> ResourcesSection:
        checks = [
            (
                "[resources]",
                EffectiveResources(
                    self.max_parallel_tasks, self.threads_per_task, self.memory_mb_per_task
                ),
            )
        ]
        checks += [(f"[resources.stages.{name}]", self.for_stage(name)) for name in self.stages]
        problems: list[str] = []
        for label, eff in checks:
            p, t, m = eff.max_parallel_tasks, eff.threads_per_task, eff.memory_mb_per_task
            if p * t > self.total_cores:
                problems.append(
                    f"{label}: max_parallel_tasks × threads_per_task = {p} × {t} = {p * t} "
                    f"exceeds total_cores = {self.total_cores}"
                )
            if p * m > self.total_memory_mb:
                problems.append(
                    f"{label}: max_parallel_tasks × memory_mb_per_task = {p} × {m} = {p * m} MB "
                    f"exceeds total_memory_mb = {self.total_memory_mb}"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @field_validator("stages")
    @classmethod
    def _stage_names_are_safe(cls, value: dict[str, StageResources]) -> dict[str, StageResources]:
        from gqteashmd.stages.base import is_safe_name

        for name in value:
            if not is_safe_name(name):
                raise ValueError(f"{name!r} is not a valid stage name")
        return value


class ExecutionSection(_Section):
    max_attempts: int = Field(default=2, ge=1)
    poll_interval_s: float = Field(default=0.5, gt=0)
    stop_grace_period_s: float = Field(default=30.0, ge=0)
    min_free_disk_mb: int = Field(default=1000, ge=0)


class WorkflowSection(_Section):
    pause_after: list[str] = Field(default_factory=list)


def n_singlet_csfs(ncas: int, nelecas: int) -> int:
    """Number of singlet CSFs of a CAS(nelecas, ncas) space (Weyl formula, nelecas even)."""
    n, half = ncas, nelecas // 2
    return math.comb(n + 1, half) * math.comb(n + 1, half + 1) // (n + 1)


def n_triplet_csfs(ncas: int, nelecas: int) -> int:
    """Number of triplet CSFs of a CAS(nelecas, ncas) space (Weyl formula with S = 1, nelecas
    even): 3/(n+1) C(n+1, N/2 - 1) C(n+1, N/2 + 2)."""
    n, half = ncas, nelecas // 2
    if half < 1:
        return 0
    return 3 * math.comb(n + 1, half - 1) * math.comb(n + 1, half + 2) // (n + 1)


class CasscfSection(_Section):
    ncas: int = Field(ge=1)
    nelecas: int = Field(ge=1)
    conv_tol: float = Field(default=1e-10, gt=0)
    conv_tol_grad: float = Field(default=1e-6, gt=0)

    @model_validator(mode="after")
    def _singlet_active_space(self) -> CasscfSection:
        problems: list[str] = []
        if self.nelecas % 2:
            problems.append("electronic.casscf.nelecas must be even for singlet states")
        if self.nelecas > 2 * self.ncas:
            problems.append(
                f"electronic.casscf.nelecas = {self.nelecas} must be at most 2 × ncas = "
                f"{2 * self.ncas}"
            )
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ElectronicSection(_Section):
    method: Literal["casscf", "tda", "tddft"]
    basis: str = Field(min_length=1)
    functional: str | None = None
    singlets: int = Field(ge=1)
    triplets: int = Field(default=0, ge=0)
    grid_level: int = Field(default=3, ge=0, le=9)
    scf_conv_tol: float = Field(default=1e-10, gt=0)
    scf_max_cycle: int = Field(default=100, ge=1)
    td_conv_tol: float = Field(default=1e-8, gt=0)
    overlap_norm_kept: float = Field(default=0.9999, gt=0.9, le=1.0)
    soc_operator: Literal["somf", "effective_charge"] = "somf"
    casscf: CasscfSection | None = None

    @model_serializer(mode="wrap")
    def _leave_out_default_soc_operator(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """The default `soc_operator` is not dumped, so the config snapshot and every dump of a
        section written before the key existed stay byte-identical; a missing key loads as the
        default, so the dump still round-trips."""
        dumped: dict[str, Any] = handler(self)
        if self.soc_operator == "somf":
            dumped.pop("soc_operator", None)
        return dumped

    @model_validator(mode="after")
    def _method_options(self) -> ElectronicSection:
        problems: list[str] = []
        if self.method == "casscf":
            if self.casscf is None:
                problems.append(
                    "method = 'casscf' needs an [electronic.casscf] table with ncas and nelecas"
                )
            if self.functional is not None:
                problems.append("electronic.functional is not used by method = 'casscf'")
            if self.casscf is not None:
                available = n_singlet_csfs(self.casscf.ncas, self.casscf.nelecas)
                if self.singlets > available:
                    problems.append(
                        f"electronic.singlets = {self.singlets} exceeds the {available} singlet "
                        f"states of CAS({self.casscf.nelecas},{self.casscf.ncas}) "
                        f"(nelecas = {self.casscf.nelecas}, ncas = {self.casscf.ncas})"
                    )
                available_t = n_triplet_csfs(self.casscf.ncas, self.casscf.nelecas)
                if self.triplets > available_t:
                    problems.append(
                        f"electronic.triplets = {self.triplets} exceeds the {available_t} triplet "
                        f"states of CAS({self.casscf.nelecas},{self.casscf.ncas}) "
                        f"(nelecas = {self.casscf.nelecas}, ncas = {self.casscf.ncas})"
                    )
        else:
            if self.functional is None:
                problems.append(
                    f"electronic.functional is required for method = '{self.method}' "
                    "(use 'hf' for CIS/TDHF)"
                )
            if self.casscf is not None:
                problems.append("[electronic.casscf] is only used by method = 'casscf'")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class OptimizeSection(_Section):
    enabled: bool = True
    max_steps: int = Field(default=100, ge=1)
    convergence: Literal[
        "GAU",
        "GAU_LOOSE",
        "GAU_TIGHT",
        "GAU_VERYTIGHT",
        "NWCHEM_LOOSE",
        "TURBOMOLE",
        "INTERFRAG_TIGHT",
    ] = "GAU"


class FrequenciesSection(_Section):
    method: Literal["auto", "analytic", "finite_difference"] = "auto"
    fd_step_bohr: float = Field(default=0.005, gt=0, le=0.1)
    imaginary_cutoff_cm1: float = Field(default=20.0, ge=0)


class SamplingSection(_Section):
    n_samples: int = Field(default=200, ge=1)
    temperature_K: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    low_frequency_cutoff_cm1: float = Field(default=10.0, gt=0, allow_inf_nan=False)


class ExcitationsSection(_Section):
    include_reference: bool = True
    samples_per_task: int = Field(default=1, ge=1)
    max_failed_fraction: float = Field(default=0.05, ge=0, lt=1, allow_inf_nan=False)
    broadening_fwhm_eV: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    spectrum_step_eV: float = Field(default=0.01, gt=0, allow_inf_nan=False)


class SelectionSection(_Section):
    mode: Literal["bright", "fixed"] = "bright"
    # Only used by mode = "bright": acceptance weight f/dE^2 (SHARC excite.py-compatible) or f.
    weighting: Literal["f_over_dE2", "f"] = "f_over_dE2"
    states: list[str] | None = None
    energy_window_eV: tuple[float, float] | None = None
    n_trajectories: int = Field(default=100, ge=1)
    allow_fewer: bool = False

    @field_validator("states")
    @classmethod
    def _states_are_excited_singlets(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        from gqteashmd.core.states import StateLabel

        labels: list[StateLabel] = []
        for text in value:
            try:
                label = StateLabel.parse(text)
            except ValueError as exc:
                raise ValueError(f"invalid state label {text!r}: {exc}") from exc
            if label.multiplicity != 1:
                raise ValueError(f"{label} is a triplet; only excited singlets can be selected")
            if label.index == 0:
                raise ValueError("S0 cannot be selected: initial states are excited singlets")
            if label in labels:
                raise ValueError(f"duplicate state {label} in selection.states")
            labels.append(label)
        if not labels:
            raise ValueError("selection.states must not be empty (omit it to use all)")
        return [str(label) for label in labels]

    @field_validator("energy_window_eV")
    @classmethod
    def _window_is_ordered(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is None:
            return None
        lo, hi = value
        if not (math.isfinite(lo) and math.isfinite(hi)) or not 0 <= lo < hi:
            raise ValueError("energy_window_eV needs finite values with 0 <= lo < hi")
        return value


class DynamicsStageSection(_Section):
    """[dynamics] of the workflow (P7b). Option meanings: USER_MANUAL.md section 4."""

    # The run length: exactly one of the two (tmax_fs in fs, n_steps in steps of dt_fs)
    tmax_fs: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    n_steps: int | None = Field(default=None, ge=2, strict=True)
    dt_fs: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    nsubsteps: int = Field(default=25, ge=1)
    coupling: Literal["overlap", "nacdr"] = "overlap"
    hopping: Literal["sharc", "fssh", "none"] = "sharc"
    ekin_correction: Literal["parallel_vel", "parallel_nac"] = "parallel_vel"
    frustrated: Literal["keep", "reflect"] = "keep"
    decoherence: Literal["edc", "none"] = "edc"
    decoherence_param_Eh: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    edc_convention: Literal["sharc", "granucci_persico"] = "sharc"
    substep_interpolation: Literal["midpoint", "endpoint"] = "midpoint"
    hop_energy: Literal["current", "previous"] = "current"
    gradient_transformation: Literal["ngt", "none"] = "ngt"
    eselect_eV: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    energy_drift_limit_eV: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    energy_jump_limit_eV: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    stop_after_s0_fs: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    overlap_threshold: float = Field(default=0.5, gt=0, lt=1, allow_inf_nan=False)
    max_step_halvings: int = Field(default=3, ge=0, le=6)
    output_every: int = Field(default=1, ge=1)
    max_failed_fraction: float = Field(default=0.1, ge=0, lt=1, allow_inf_nan=False)

    @property
    def total_steps(self) -> int:
        """The run length in full steps of dt_fs, from whichever key the input gave."""
        if self.n_steps is not None:
            return self.n_steps
        assert self.tmax_fs is not None  # the validator requires one of the two
        return round(self.tmax_fs / self.dt_fs)

    @property
    def total_time_fs(self) -> float:
        """The run length in fs, from whichever key the input gave."""
        if self.tmax_fs is not None:
            return self.tmax_fs
        assert self.n_steps is not None
        return self.n_steps * self.dt_fs

    @model_serializer(mode="wrap")
    def _leave_out_the_unset_run_length(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Only the run-length key the input gave is dumped, so the config snapshot of an input
        with tmax_fs stays byte-identical to the one written before n_steps existed."""
        dumped: dict[str, Any] = handler(self)
        for key in ("tmax_fs", "n_steps"):
            if dumped.get(key, 0) is None:
                dumped.pop(key)
        return dumped

    @model_validator(mode="after")
    def _consistent_options(self) -> DynamicsStageSection:
        problems: list[str] = []
        if self.tmax_fs is not None and self.n_steps is not None:
            problems.append("give either dynamics.tmax_fs or dynamics.n_steps, not both")
        elif self.tmax_fs is None and self.n_steps is None:
            problems.append("dynamics needs tmax_fs or n_steps (the length of each trajectory)")
        elif self.tmax_fs is not None:
            if not self.dt_fs < self.tmax_fs:
                problems.append(f"dynamics.dt_fs = {self.dt_fs} must be smaller than tmax_fs")
            else:
                ratio = self.tmax_fs / self.dt_fs
                if abs(ratio - round(ratio)) > 1e-9 * ratio:
                    problems.append(
                        f"dynamics.tmax_fs = {self.tmax_fs} must be an integer multiple of "
                        f"dt_fs = {self.dt_fs}"
                    )
        if self.hopping == "fssh" and self.coupling != "nacdr":
            problems.append("dynamics.hopping = 'fssh' needs coupling = 'nacdr'")
        if self.ekin_correction == "parallel_nac" and self.coupling != "nacdr":
            problems.append("dynamics.ekin_correction = 'parallel_nac' needs coupling = 'nacdr'")
        if problems:
            raise ValueError("; ".join(problems))
        return self


ENERGY_JUMP_DEFAULT_EV = 0.1  # P8 Task 1 measurement (plan ruling PR9)


class AnalysisSection(_Section):
    """[analysis] of the workflow (P8). Meanings: USER_MANUAL.md section 4."""

    enabled: bool = True
    fit_states: list[str] | None = None
    fit_population: Literal["classical", "quantum"] = "classical"
    estimator: Literal["censored", "complete"] = "censored"
    n_bootstrap: int = Field(default=1000, ge=100)
    energy_jump_eV: float = Field(default=ENERGY_JUMP_DEFAULT_EV, gt=0, allow_inf_nan=False)
    exclude_energy_jumps: bool = False
    warn_excluded_fraction: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)

    @field_validator("fit_states")
    @classmethod
    def _fit_states_are_excited_singlets(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        from gqteashmd.core.states import StateLabel

        labels: list[StateLabel] = []
        for text in value:
            try:
                label = StateLabel.parse(text)
            except ValueError as exc:
                raise ValueError(f"invalid state label {text!r}: {exc}") from exc
            if label.multiplicity != 1:
                raise ValueError(f"{label} is a triplet; analysis.fit_states takes singlets")
            if label.index == 0:
                raise ValueError("S0 cannot be in analysis.fit_states (fit excited states)")
            if label in labels:
                raise ValueError(f"duplicate state {label} in analysis.fit_states")
            labels.append(label)
        if not labels:
            raise ValueError("analysis.fit_states must not be empty (omit it to use all)")
        return [str(label) for label in labels]

    @model_validator(mode="after")
    def _quantum_fit_needs_complete(self) -> AnalysisSection:
        if self.fit_population == "quantum" and self.estimator == "censored":
            raise ValueError(
                'fit_population = "quantum" needs estimator = "complete" (the censored '
                "estimator applies to the classical populations only; USER_MANUAL 8.13.3)"
            )
        return self


def _spin_orbit_dynamics_problems(dynamics: DynamicsStageSection, triplets: int) -> list[str]:
    """The [dynamics] rules of a run with triplets (spin-orbit coupling; spec 2.3)."""
    with_triplets = f"with [electronic] triplets = {triplets}"
    problems: list[str] = []
    if dynamics.coupling != "overlap":
        problems.append(
            f"dynamics.coupling = '{dynamics.coupling}' is not available {with_triplets} "
            "(no triplet-triplet NACs); use coupling = 'overlap'"
        )
    if dynamics.gradient_transformation != "none":
        problems.append(
            f"dynamics.gradient_transformation = '{dynamics.gradient_transformation}' is not "
            f"available {with_triplets} (its NAC term needs the NACs between all states); "
            "set gradient_transformation = 'none'"
        )
    if dynamics.hopping == "fssh":
        problems.append(
            f"dynamics.hopping = 'fssh' does not work with spin-orbit coupling ({with_triplets}); "
            "use hopping = 'sharc'"
        )
    if dynamics.ekin_correction == "parallel_nac":
        problems.append(
            "dynamics.ekin_correction = 'parallel_nac' does not work with spin-orbit coupling "
            f"({with_triplets}); use ekin_correction = 'parallel_vel'"
        )
    return problems


_GEOMETRY_NAME = re.compile(r"[A-Za-z0-9_-]+")
_GEOMETRY_ATOMS = {"bond": 2, "angle": 3, "dihedral": 4, "pyramid": 4}


class GeometrySection(_Section):
    """[geometry] (geometry analysis spec 2026-12-06, section 1): named internal coordinates by
    1-based atom numbers. Meanings: USER_MANUAL.md section 4."""

    bond: dict[str, list[StrictInt]] = Field(default_factory=dict)
    angle: dict[str, list[StrictInt]] = Field(default_factory=dict)
    dihedral: dict[str, list[StrictInt]] = Field(default_factory=dict)
    pyramid: dict[str, list[StrictInt]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _coordinates(self) -> GeometrySection:
        problems: list[str] = []
        total = 0
        for kind, n in _GEOMETRY_ATOMS.items():
            for name, atoms in getattr(self, kind).items():
                total += 1
                label = f"geometry.{kind}.{name}"
                if not _GEOMETRY_NAME.fullmatch(name):
                    problems.append(f"{label}: the name may contain only letters, digits, _ and -")
                if len(atoms) != n:
                    problems.append(f"{label} needs {n} atom numbers, got {len(atoms)}")
                if any(a < 1 for a in atoms):
                    problems.append(f"{label}: atom numbers start at 1 (got {atoms})")
                if len(set(atoms)) != len(atoms):
                    problems.append(f"{label}: an atom appears twice ({atoms})")
        if total == 0:
            problems.append(
                "[geometry] lists no coordinate; add one (e.g. bond.CC = [1, 2]) "
                "or remove the table"
            )
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ShmdConfig(_Section):
    schema_version: Literal[1] = 1
    project: ProjectSection
    molecule: MoleculeSection
    resources: ResourcesSection
    execution: ExecutionSection = Field(default_factory=ExecutionSection)
    workflow: WorkflowSection = Field(default_factory=WorkflowSection)
    electronic: ElectronicSection | None = None
    optimize: OptimizeSection = Field(default_factory=OptimizeSection)
    frequencies: FrequenciesSection = Field(default_factory=FrequenciesSection)
    sampling: SamplingSection = Field(default_factory=SamplingSection)
    excitations: ExcitationsSection = Field(default_factory=ExcitationsSection)
    selection: SelectionSection = Field(default_factory=SelectionSection)
    dynamics: DynamicsStageSection | None = None
    analysis: AnalysisSection = Field(default_factory=AnalysisSection)
    geometry: GeometrySection | None = None

    @model_serializer(mode="wrap")
    def _leave_out_absent_geometry(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """No `geometry` key without the table, so config.json of an input written before the
        table existed stays byte-identical (a missing key loads as None)."""
        dumped: dict[str, Any] = handler(self)
        if self.geometry is None:
            dumped.pop("geometry", None)
        return dumped

    @model_validator(mode="after")
    def _consistent(self) -> ShmdConfig:
        problems: list[str] = []
        if self.geometry is not None and self.dynamics is None:
            problems.append(
                "[geometry] needs a [dynamics] table: the geometry analysis reads the trajectories"
            )
        if (
            self.dynamics is not None
            and self.dynamics.coupling == "nacdr"
            and self.electronic is not None
            and self.electronic.method != "casscf"
        ):
            problems.append(
                "dynamics.coupling = 'nacdr' needs analytic NACs, which exist for "
                "[electronic] method = 'casscf' only; use coupling = 'overlap'"
            )
        if (
            self.dynamics is not None
            and self.electronic is not None
            and self.electronic.triplets > 0
        ):
            problems += _spin_orbit_dynamics_problems(self.dynamics, self.electronic.triplets)
        if self.electronic is not None and self.molecule.multiplicity != 1:
            problems.append(
                "the PySCF backend supports closed-shell singlet molecules only "
                "(molecule.multiplicity = 1)"
            )
        if (
            self.electronic is not None
            and self.electronic.method == "casscf"
            and self.frequencies.method == "analytic"
        ):
            problems.append(
                "frequencies.method = 'analytic': there is no analytic SA-CASSCF Hessian in "
                "PySCF; use 'auto' or 'finite_difference'"
            )
        if self.electronic is not None and self.selection.states is not None:
            from gqteashmd.core.states import StateLabel

            singlets = self.electronic.singlets
            for text in self.selection.states:
                if StateLabel.parse(text).index >= singlets:
                    problems.append(
                        f"selection.states: {text} does not exist with [electronic] "
                        f"singlets = {singlets} (S0..S{singlets - 1})"
                    )
        if self.electronic is not None and self.analysis.fit_states is not None:
            from gqteashmd.core.states import StateLabel

            singlets = self.electronic.singlets
            for text in self.analysis.fit_states:
                if StateLabel.parse(text).index >= singlets:
                    problems.append(
                        f"analysis.fit_states: {text} does not exist with [electronic] "
                        f"singlets = {singlets} (S0..S{singlets - 1})"
                    )
        if self.selection.mode == "fixed" and (
            self.selection.states is None or len(self.selection.states) != 1
        ):
            problems.append("selection.mode = 'fixed' needs exactly one state in selection.states")
        if problems:
            raise ValueError("; ".join(problems))
        return self
