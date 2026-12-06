# Changelog

All notable changes to gqteashmd. Versions follow SemVer 0.x; the program is
Linux only.

## 0.5.0 - 2026-12-06

A release that adds a geometry analysis and makes the restarts sturdier. It adds one optional
input table, a stage and files; it changes no existing result. Projects made with 0.4.0 stay
valid and nothing needs to be recomputed.

### In short
- **See how the molecule moves:** list bonds, angles, torsions and pyramidalisation angles in
  a new `[geometry]` table, and the new `geometry` stage gives their values over time, at
  every hop and per active state, as tables you can plot. Add it to a finished project: only
  the new stage runs, in seconds.
- **Plot the surface each trajectory is on:** `output.dat` and `steps.dat` end with the active
  state and its energy.
- **Restarts survive a power cut:** the restart files reach the disk before they are used,
  and a damaged restart can no longer empty a trajectory's step log.

### Added
- **The active state as plottable columns.** `output.dat` ends with two new columns:
  - `active_state`: the active state as a floating-point number (2.0 for S2);
  - `e_active` [Eh]: the energy of the active state, which equals `e_total - e_kinetic`.

  `steps.dat` ends with the same two, `state` and `E_act_eV`. Plot the active-state energy
  over the state energies to see which surface each trajectory is on. With triplets, the
  number is the active spin-free state and the energy is that of the active diagonal state.
  These are new last columns, so no existing column number changes.
- **`gqteashmd export-text` also rebuilds `steps.dat`** from `steps.log`, where one is
  present. The new columns therefore appear in projects that finished before this change;
  nothing has to be recomputed.
- **Geometry analysis.** A new `[geometry]` table lists bond lengths, angles, dihedrals and
  pyramidalisation angles by atom numbers; the new `geometry` stage (`08_geometry/`, after the
  analysis) writes them for every record of every trajectory (`geometry.dat`), at each hop
  (`geometry_hops.dat`, with statistics per hop type), as an ensemble mean over time
  (`geometry_mean.dat`) and per active state (`geometry.json`, `report.md`). The tables are
  space-delimited. Add the table to a finished project and run it again: only the new stage
  runs.

### Fixed
- **Restarts survive a power loss.** The restart files of each trajectory, and the folder
  entries that point to them, are now flushed to the disk before the newest restart is
  named. Before, a power loss or a crash of the operating system could leave the newest
  restart incomplete (a killed process could not).
- **A damaged restart no longer cuts the step log.** A `meta.json` with a missing key used to
  be read with a default value; a missing `log_records` would have emptied `steps.log` on
  the resume. Such a file is now refused as a damaged restart (`--rerun-from dynamics`).
- Temporary files left by a killed write (`.output.h5.<pid>.tmp`, `.current.<pid>.tmp`, ...)
  are removed when the trajectory runs again.

### Upgrade notes
- Nothing to recompute: `output.h5`, `steps.log`, the stage versions and the fingerprints are
  unchanged. Run `gqteashmd export-text PROJECT_DIRECTORY` to add the new columns to the
  text files of an existing project.
- The `geometry` stage runs only with a `[geometry]` table; projects without one are unchanged.

## 0.4.0 - 2026-12-05

A release that makes the dynamics easier to follow and to read. It adds files and one input
key; it changes no result. Projects made with 0.3.0 stay valid and nothing needs to be
recomputed.

### In short
- **Follow a trajectory while it runs:** every trajectory now has a readable `steps.dat`, one
  line per step.
- **Read a finished trajectory without Python:** `output.dat` (a table), `TRAJEC.xyz` and
  `VELOC.xyz` are written next to `output.h5`; `gqteashmd export-text` writes them for
  projects finished with an older version.
- **Give the run length in steps:** `[dynamics] n_steps = 200` instead of
  `tmax_fs = 100.0` (with `dt_fs = 0.5`), if you prefer.
- **A test input on the website** to check an installation in about 10 s.

### Upgrade notes
- Nothing to recompute: the stage versions and fingerprints are those of 0.3.0, so a project
  made with 0.3.0 is up to date under 0.4.0. Its trajectories have no text copies; run
  `gqteashmd export-text PROJECT_DIRECTORY` to write them.
- An input with `n_steps` needs 0.4.0; 0.3.0 refuses it as an unknown key.

### Added
- **Text copies of every trajectory.** Next to each `output.h5` the `dynamics` stage now also
  writes `output.dat` (every record as a table with a commented header: times, states, hops,
  energies, populations, amplitudes, probabilities, with their units), `TRAJEC.xyz` (the
  geometries in ångström, a movie for VMD or gqteaWinToga) and `VELOC.xyz` (the velocities).
  They hold exactly the records of `output.h5`. Results, `output.h5` and the stage
  fingerprints are unchanged, so no project needs to be recomputed.
- **`gqteashmd export-text PATH`** writes the same three files for a project whose trajectories
  ended before this version (give the project directory, its input file, or one trajectory
  directory); it takes seconds.
- **Run length as a number of steps.** `[dynamics]` takes either `tmax_fs` (as before) or the
  new `n_steps` (the number of steps of `dt_fs`), exactly one of the two: `n_steps = 200` with
  `dt_fs = 0.5` is the same run as `tmax_fs = 100.0`. Both or neither is an input error.
  Like `tmax_fs`, raising `n_steps` continues finished trajectories, and switching between the
  two equivalent forms recomputes nothing. Existing inputs are unchanged.
- **A live `steps.dat` for every trajectory.** Next to `steps.log` the `dynamics` stage writes
  `steps.dat`, one readable line per accepted step while the trajectory runs: time, active
  state, total and kinetic energy, the drift from t = 0, the overlap, hops, rejections, and
  every state's energy and population (energies in eV). Follow it with
  `tail -f 06_dynamics/tasks/traj_00000/steps.dat`. After a crash and resume it is rebuilt to
  match the restart.

### Documentation
- **A ready-made test input on the website.** The *Install* section of the home page offers
  `water-test.toml` and `water.xyz` (in `docs/examples/`) to download, by link or with `curl`,
  and shows the input. It runs water at CIS/STO-3G through all eight stages in about 10 s on
  4 cores, to check an installation; it is not a physical result. The student guide and the
  manual's quick start (§3) point to it.
- The student guide covers `n_steps`, `steps.dat` and the text copies.

### Tests and CI
- The slow tests run in CI as three parallel jobs, each under GitHub's 6 h limit (one job took
  5 h 30 min at 0.3.0; the whole run now takes about 2 h 20 min), and every passing test step
  writes its slowest tests as an annotation.

## 0.3.0 - 2026-12-02

A small release: one fix for the `excitations` stage, and new documentation for students.
Projects made with 0.2.0 stay valid. Nothing needs to be recomputed unless your
`excitations` stage stopped with the error described under *Fixed*.

### In short
- **Fixed:** the `excitations` stage could stop because many TDA/TDDFT samples "did not
  converge", although their energies were correct. These samples now converge.
- **New:** a usage guide for students and the user manual as a web page, both on the project
  website, and the manual as a Markdown download.

### Fixed
- **TDA/TDDFT excited states reported as "did not converge".**
  - *What you saw:* `gqteashmd run` stopped at `excitations` with exit code 4 and a message
    like `44 of 200 samples failed, more than max_failed_fraction = 0.05: sample 5: TDA did not
    converge for all 2 excited states (tried: default, extra roots; td_conv_tol = 1e-08)`.
  - *Why:* PySCF's solver for the excited states stopped a little before it reached the
    requested accuracy (`td_conv_tol`), because its working vectors became numerically
    redundant. The excitation energies were already right; only the "converged" flag was
    missing.
  - *What changed:* when the two existing attempts fail, gqteashmd now makes a third one,
    named `small lindep`, that lets the solver continue (its linear-dependency threshold
    `lindep` goes from 1e-12 to 1e-16). Your `td_conv_tol` is kept. A calculation that
    converged before takes exactly the same path and gives the same numbers. This applies to
    singlets and triplets, TDA and TDDFT, in `excitations`, `dynamics` and `single-point`.
  - *Measured:* in an ethylene TDA CAM-B3LYP/def2-SVP project, 44 of 200 Wigner samples had
    failed. The failed samples tested now converge, with the same energies (to 1e-5 eV) as a
    solve at a looser `td_conv_tol`. Thioformaldehyde CIS 3S+3T/6-31G, which did not
    converge at the default `td_conv_tol` in 0.2.0, now converges too (USER_MANUAL 8.6.8).

### Documentation
- **A usage guide for students** on the project website (`docs/student-guide.html`, linked
  from the home page): which results can be trusted today, how to install, a first run, the
  choice of method, the dynamics settings, the result files to read, the checklist before a
  lifetime is reported, and the exit codes.
- **The user manual as a web page** (`docs/manual.html`, linked from the website), with the
  formulas drawn in the browser and every section reference (§4.2) a link. It is generated
  from `USER_MANUAL.md`, and a test fails when it is out of date.
- **The manual as a Markdown download** from the home page and the manual page.

### Upgrade notes
- **No stage version and no fingerprint changed.** A project computed with 0.2.0 is still up
  to date: `gqteashmd run` with 0.3.0 continues it where it stopped.
- **If your `excitations` stage stopped with the error above**, run
  `gqteashmd run <input>.toml --rerun-from excitations` with 0.3.0. Leave the input as it is:
  the samples that failed now converge. (With 0.2.0 the workaround was
  `[electronic] td_conv_tol = 1e-7`; it is no longer needed.)
- Install 0.3.0 into a **new** conda environment built from its own lock file
  (USER_MANUAL 2.2).

### Environment
- The runtime packages are the same as in 0.2.0: Python 3.12.16, PySCF 2.14.0, NumPy 2.5.4,
  SciPy 1.18.1, h5py 3.16.0, geomeTRIC 1.1.1, pydantic 2.14.3.
- `environment.yml` and `environment.lock.txt` add three packages used only to build and test
  the web page of the manual: `markdown-it-py`, `mdit-py-plugins` and `mdurl`.

## 0.2.0 - 2026-11-29

### Added
- The `dynamics` stage with triplets and spin-orbit coupling (triplets and SOC, sub-project 3;
  USER_MANUAL 4.2, 5.11, 6, 8.13, 8.16.10; report
  `docs/superpowers/reports/2026-11-27-dynamics-soc.md`):
  - `[electronic] triplets > 0` with a `[dynamics]` table is accepted (it was refused). The
    trajectories hop between the eigenstates of the spin-orbit Hamiltonian of the PySCF backend
    (the diagonal basis of the dynamics core); the new module `trajectory/spin_expansion.py`
    expands the backend's spin-free energies, gradients and block overlaps into the core's
    spin-expanded order. Trajectories start in a singlet.
  - New `[dynamics]` keys `gradient_transformation = "ngt" | "none"` (default `"ngt"`) and
    `eselect_eV` (default off: every spin-free gradient at every step; set: only the gradients
    within this energy of the active state, with the core's own mask; without triplets it saves
    nothing, but with `coupling = "nacdr"` the mask also zeroes the couplings outside the
    window, so it changes the dynamics). With triplets the input
    must use `coupling = "overlap"`, `gradient_transformation = "none"` (no couplings between
    two triplets from PySCF 2.14), `hopping = "sharc"` or `"none"` and
    `ekin_correction = "parallel_vel"`; every violation is reported at once (exit 2), and
    `soc_operator = "effective_charge"` with an element outside H, C, O, S is refused before any
    trajectory.
  - `output.h5` of a triplet run is `schema_version` 2: `active`, `populations`, `energies`,
    `hop_from`, `hop_to` hold the spin-free states (triplets summed over Ms), beside them
    `active_diag`, `populations_diag`, `energies_diag`, `hop_from_diag`, `hop_to_diag`;
    attributes `n_singlets`, `n_triplets`, `soc_operator`; every record where the active
    spin-free state changes is kept. `dynamics_summary.json`/`.md` gain `final_state` (triplet
    runs only).
  - The `analysis` stage fits the excited singlets by default with triplets, and reports the
    changes of the active spin-free state by kind (S-S, S-T, T-S, T-T; at a hop or without
    one), the pairs and the first change to a triplet-dominated active state, which can be a
    flicker without a hop (`analysis.json` `transitions`; `report.md` `## Intersystem crossing`;
    the counts cover the complete trajectories only, so they are zeros, not null, when none is
    complete).
  - Validated by the SHARC 4.1 swap test (`sharc.x` driving our PySCF backend through our own
    `QM.out` provider) on thioformaldehyde/6-31G, within bounds fixed before the runs:
    SA-CASSCF(4,3) 2S+2T and CIS 3S+3T hopping off over 41 steps, CIS hopping on over 85 steps
    through one singlet-triplet hop.
  - **Limitations:** the SA-CASSCF comparison with hopping is BLOCKED (no start sample hopped
    in SHARC's runs, neither with one shared seed nor, in the rerun the owner decided after
    that result, with seed 2029 + k for sample k), so that path is not compared with SHARC (accepted by the
    owner, 2026-11-28);
    the CIS population differences vary between runs (up to 6.0e-6 against the bound 1e-5);
    the coupling term of the force is left out with triplets (its singlet part measured at
    most 1.5e-5 of the force on one trajectory); the spin-orbit operator and every spin-free
    gradient are computed at every step (thioformaldehyde SA-CASSCF about 4.1 s per step with
    8 threads); no test runs a singlet-triplet hop through the stage; no
    energy-conservation test with spin-orbit coupling.
- Spin-orbit coupling matrix elements from PySCF (triplets and SOC, sub-project 2;
  USER_MANUAL 4.2, 5.3, 8.6.10; report
  `docs/superpowers/reports/2026-11-27-soc-matrix-elements.md`):
  - `electronic/soc.py`: the spin-orbit mean-field operator (SOMF: the one-electron
    Breit-Pauli term plus the exact two-electron mean field of the reference density) and the
    one-electron operator with effective nuclear charges; the singlet-triplet and
    triplet-triplet matrix elements of SA-CASSCF (from spin-resolved CI transition densities)
    and of TDA/TDDFT (closed-form contractions of the X amplitudes; for TDDFT X renormalised,
    Y dropped), every Ms component from the Wigner-Eckart theorem with Condon-Shortley phases.
  - The backend returns, on request (`Request(soc=True)`, needs triplets), the complex
    spin-expanded Hamiltonian in the canonical order of the dynamics core (S0 ... S(n-1),
    then T1 ... Tm with Ms = -1, 0, +1), the spin-free energies on the diagonal and the phased
    couplings off it, with its labels. `Capabilities.soc` says whether a backend computes
    them (the PySCF backend with triplets); the test backend refuses the request.
  - New key `[electronic] soc_operator = "somf" | "effective_charge"` (default `"somf"`).
    Effective charges exist for H, C, O and S only (the values ORCA 6.1.1 uses, measured);
    any other element is refused (exit 2).
  - `single-point` with `triplets > 0` prints a table of the couplings in cm-1 (each pair's
    Ms components and root sum of squares) and writes `hamiltonian_hartree`,
    `hamiltonian_labels`
    and `soc_operator` to its JSON. Without triplets its output is unchanged.
  - Validated against ORCA 6.1.1 (formaldehyde and thioformaldehyde, SA-CASSCF(4,3) and CIS,
    both operators; every pair within max(0.05 cm-1, 0.2 %), largest ratio 0.055), a
    brute-force Slater-Condon reference (9.0e-16 Eh) and internal checks (Hermiticity,
    invariance, continuity, resume).
  - **Limitations:** signs and phases are not compared with another program; CIS
    triplet-triplet elements have no external reference; no SHARC comparison; the TDA
    spin-free energies differ by 1.3e-8 Eh after a resume at the default SCF criterion;
    thioformaldehyde CIS 3S+3T/6-31G does not converge at the default `td_conv_tol`;
    the SOMF operator is expensive (benzene 10-14 s against 0.3-0.7 s for the SCF)
    and `single-point` with triplets always computes it.
    The `dynamics` stage uses them since sub-project 3 (above).
- Triplet states in the PySCF backend, without spin-orbit coupling (triplets and SOC,
  sub-project 1; USER_MANUAL 4.2, 5.3, 6, 8.6.9; report
  `docs/superpowers/reports/2026-11-26-triplets-backend.md`):
  - `[electronic] triplets > 0` is accepted for `casscf`, `tda` and `tddft`. For CASSCF it may
    not exceed the triplet states of the active space.
  - SA-CASSCF averages the singlets and triplets with equal weights in one orbital set
    (`state_average_mix_`); TDA/TDDFT add a separate triplet response solve on the same SCF.
    Energies, analytic gradients, zero S0 -> T transition dipoles, and wavefunction overlaps
    that are block-diagonal by multiplicity, with phase tracking and a saved state (format 2
    with triplets).
  - `single-point` prints the triplet rows and an `S^2` column, and writes them to its JSON.
  - `excitations` records the S0 -> T excitation energies (`excitations.h5` `triplet_labels`,
    `triplet_energies`; `excitations.json` `triplet_labels`, `triplet_states`). The spectrum
    and the selection stay singlet-only.
  - `dynamics` refused `triplets > 0` (exit 2) until sub-project 3 (above), which runs the
    dynamics with triplets and spin-orbit coupling.
  - Validated against ORCA 6.1.1 (energies within 1.1e-8 Eh) and finite differences (triplet
    gradients within 8.6e-7 Eh/bohr). SHARC 4.1's `SHARC_PYSCF.py` refuses triplets, so there
    is no SHARC comparison.
  - **Limitation:** nonadiabatic coupling vectors between two triplets are not available
    (PySCF 2.14 fails on them in a mixed-spin state average) and are refused; singlet-triplet
    couplings are exactly zero. Use overlaps.

### Changed
- The normal modes get a sign convention (`vib/harmonic.py:canonical_mode_signs`; USER_MANUAL
  8.7, 8.8): each mass-weighted mode is signed so that its first component of at least 0.1 of
  its largest one is positive. The `sampling` stage applies it to the modes it reads (stage
  version 2), so fresh projects from the same input now give the same Wigner samples to
  round-off: the two H2CS projects whose samples were 0.73 bohr apart (3 of 6 modes mirrored)
  give samples equal to 9.0e-11 bohr (a check by hand). Degenerate modes are not fixed.
- `analysis` stage version 4 (USER_MANUAL 8.13, 8.19):
  - With no complete trajectory, the analysis horizon is capped at the last grid time at which
    any trajectory is observed. Before, the censored curve was held constant up to `tmax_fs`.
    The warning now says the horizon is capped, and `analysis.json` has `horizon_capped`. A cap
    at t = 0 stops the stage (`no trajectory is complete and none is observed after t = 0`).
  - A third estimate, hold-in-S0 (lost trajectories held in S0 from their censoring step), is
    reported beside the complete and censored ones (`estimators.hold_in_s0`; columns
    `hold_in_s0_*` in `populations.csv` and `populations.h5`). It is not an `estimator` value
    and is `null` without a censored trajectory.
  - The range of the three lifetimes is `analysis.json` `tau_range_fs` and a `Lifetime range`
    section of `report.md`. Which estimate is closest to the truth is not known.
  - `analysis.json` `schema_version` 3. The complete and censored numbers do not change.
- The IPCW trial (`tools/validation/censoring_report.py`, `tools/validation/ipcw.py`; report
  `docs/superpowers/reports/2026-11-26-ipcw-trial.md`): an inverse-probability-of-censoring-
  weighted estimator with the S0 kinetic energy as covariate. By the rule fixed before the run
  it is **not** built into the stage: it corrects kinetic-energy-dependent censoring in a control
  test, and the real losses do depend on the S0 kinetic energy, but on the hot-S0 test the
  hold-in-S0 estimate stays less biased (USER_MANUAL 8.19).
- The start search of the spin-orbit swap test (`tools/sharc_compare/run_sharc_soc_swap.py
  search`) gained `--rngseed-per-sample BASE` (sample k runs with SHARC `rngseed` BASE + k; the
  default stays 2029 for every sample) and `--last`; every run records its seed. The SA-CASSCF
  search rerun with BASE 2029 (owner decision 2026-11-28, after the BLOCKED result) found no
  start either (report `docs/superpowers/reports/2026-11-27-dynamics-soc.md`, section 5.5).

### Tests and CI
- CI installs the exact environment of `environment.lock.txt` instead of solving the loose
  `environment.yml` (`.github/workflows/ci.yml`). CI on `main` had failed on every run since
  2026-11-26 without a code cause: the same tree passed at 03:20 and failed at 08:52 that day,
  because a fresh solve brought new conda-forge builds (failures: a crash with exit 132,
  SIGILL; the water end-to-end dynamics test; the censoring report check). A nightly job
  `drift` (also on manual dispatch) still runs the fast tests on a fresh `environment.yml`
  and records the package versions; it reports only and does not fail the workflow.
- The censoring report check compares the fit biases `tau_bias_fs`, `t0_bias_fs` to 1e-6 fs
  absolute instead of 1e-6 relative (a bias is a small difference of numbers near 80 fs).
- The SHARC 3000 K Wigner case (USER_MANUAL 8.8) is a direct test of SHARC's deficit: 50000
  SHARC samples projected onto our modes, the bend's variance more than 4 SE below
  c/(2 omega) (measured 0.939-0.950, z -8.1 to -10.1 over ten seeds), with T = 0 as the
  control. It replaces the strict xfail of the 2000-sample comparison, which failed only by
  chance (0 of 10 seeds) and passed after the mode sign convention changed its draw.

### Upgrade notes
Every project with `sampling` results needs `--rerun-from sampling` (sampling stage version 2,
the mode sign convention): the samples are redrawn and every later stage is recomputed; the
Hessian stays. `gqteashmd run` stops with exit 3 until then.

Every project with `analysis` results needs `--rerun-from analysis` (analysis stage version 4;
seconds, the trajectories stay). `gqteashmd run` stops with exit 3 until then.

The triplet states need no action for projects with `triplets = 0` (no stage version or
fingerprint changed). Turning triplets on in an existing project makes it stale: a `casscf`
project from `optimize` on (the state average, and so S0, changes; `--rerun-from optimize`, or
`--rerun-from frequencies` without `optimize`), a `tda`/`tddft` project from `excitations` on
(`--rerun-from excitations`).

The spin-orbit coupling matrix elements make no existing project stale: `soc_operator` at its
default is left out of every dump, so `config.json` and every fingerprint are unchanged, and no
stage version changed. Setting `soc_operator = "effective_charge"` in a project changes the
`excitations` and `dynamics` fingerprints, also with `triplets = 0` (`--rerun-from
excitations`); `optimize` and `frequencies` are not affected.

The dynamics with triplets make no existing project stale: no stage version changed
(`dynamics` 3, `analysis` 4), the two new keys are left out of the `dynamics` fingerprint at
their defaults, and without triplets the requests, `steps.log`, `output.h5` (`schema_version`
1), the summaries and the analysis are unchanged (a whole canned singlet run byte-identical to
`main`'s apart from the wall time, checked by the final review). `.gqteashmd/config.json` of a project with
`[dynamics]` gains the keys `gradient_transformation` and `eselect_eV` (no check compares it).
A project that turns triplets on for its dynamics needs `gradient_transformation = "none"`;
for `casscf` it is stale from `optimize` (the triplets join the state average).

## 0.1.0 - 2026-11-26

The first release: the whole workflow, from the geometry to populations and a lifetime, driven
by one input file, with PySCF as the electronic-structure program.

### Implemented
- Commands: `init`, `validate`, `run [--rerun-from STAGE]`, `status`, `stop`, `single-point`,
  `model-dynamics`, `--version` (USER_MANUAL 5).
- Stages: `prepare`, `optimize` (optional), `frequencies`, `sampling`, `excitations`,
  `selection`, `dynamics` (with a `[dynamics]` table) and `analysis` (USER_MANUAL 4.2, 8).
- Electronic structure (PySCF): RHF/RKS, SA-CASSCF with the CASSCF start rule, TDA, TDDFT,
  CIS, TDHF; energies, analytic gradients, transition dipoles, oscillator strengths, SA-CASSCF
  nonadiabatic couplings, wavefunction overlaps (USER_MANUAL 8.6).
- Dynamics: velocity Verlet, local diabatization or NAC coupling, SHARC-type and Tully hopping,
  energy-based decoherence, step rejection with halving, restarts after every step, extension of
  finished trajectories by raising `tmax_fs`; singlets only with PySCF; triplets and spin-orbit
  coupling on analytic and LVC models through `model-dynamics` (USER_MANUAL 8.10-8.16).
- Analysis: classical and quantum populations with 95 % intervals, a delayed mono-exponential
  fit with bootstrap uncertainties, hop statistics, energy diagnostics; the censored
  (Aalen-Johansen) estimator by default and the complete-trajectory rule beside it
  (USER_MANUAL 8.13, 8.19).
- Crash-safe, resumable orchestration on one workstation: preflight checks, change detection,
  review pauses, provenance of every run, which records the commit of a source checkout or of
  the wheel's build stamp (USER_MANUAL 6, 7).

### Validation
Asserted results are tests that fail when the bound is missed; pre-registered results are pass
rules fixed before the run and checked by a tool run by hand, not by a test; report results are
measurements recorded without a pass rule.
- Energies, gradients and NACs against SHARC 4.1 (`SHARC_PYSCF.py`), ethylene
  SA2-CASSCF(2,2)/6-31G*: 1.4e-8 Eh, 1.4e-8 Eh/bohr, 9.1e-8 1/bohr up to sign. Finite-difference
  gradients: 1.8e-7 Eh/bohr (SA-CASSCF(2,2)/6-31G, ethylene) and 5.7e-8 Eh/bohr
  (TDA-B3LYP/STO-3G, `grid_level` 5). Asserted (USER_MANUAL 8.6).
- Harmonic frequencies against ORCA 6.1.1 (water RHF/6-31G*, within 0.052 cm^-1) and PySCF
  `thermo` (1e-6 cm^-1); SHARC's `wigner.py` reads our Molden file. Asserted (8.7).
- Wigner sampling against SHARC's `wigner.py` at 0 and 1000 K (means within 1.6, standard
  deviations within 1.4 standard errors). Asserted; SHARC's 3000 K sampling is not the exact
  thermal distribution (a strict xfail) (8.8).
- Excitations and selection against `SHARC_PYSCF.py` and `excite.py` (dE <= 8.7e-8 Eh; the
  selection weight measured as f/dE^2). Asserted (8.9).
- Dynamics core: FSSH and local diabatization against exact wavepackets on Tully's models
  (asserted); FSSH against an exact 2D LVC solver (report: largest difference 0.049 in the
  quantum and 0.072 in the classical populations); single trajectories against SHARC 4.1
  (nuclear motion 7.5e-11 bohr; LVC single points 2.5e-11; asserted). Ensembles against SHARC
  are reports (8.14, 8.15).
- The `dynamics` stage: restart and extension bit-identical with an analytic backend, to
  round-off with PySCF; a SHARC swap test (sharc.x driving our backend) dq 2.1e-7 bohr over 41
  steps. Asserted (8.16).
- The SHARC ensemble comparison (ethylene SA3-CASSCF(2,2)/6-31G*, 100 trajectories): the swap
  ensemble passes all four rules (48 paired; pre-registered, run by hand); our population
  functions agree with SHARC's `populations.py` on 100 SHARC trajectories (pre-registered, run
  by hand); the direct comparison is inconclusive (13
  paired, report) (8.17).
- The hop energy option: with `hop_energy = "previous"` a replayed trajectory agrees with SHARC
  over 20 steps after its hop (asserted, one trajectory) (8.18).
- The censored estimator: unbiased and covering on a synthetic Markov model (asserted); least
  biased of three under artificial random losses (pre-registered, run by hand) (8.19).

### Known limitations
- Singlets only from PySCF; no triplets or spin-orbit coupling for molecules (O7).
- Trajectories are lost after a hop by CASSCF solution switches (33 of 100 in the P9b ethylene
  ensemble); the dynamics are not changed to keep them (USER_MANUAL 5.10, 8.16.9, 8.17.1).
- The censored estimator's assumption is argued against by the measured back-hop rates on the
  ethylene data, so its shorter lifetime there (about 62 fs against 80 fs for the complete
  trajectories) is not shown to be unbiased (8.19).
- The direct SHARC comparison is inconclusive and the default-rule replay after a hop fails (a
  strict xfail); the stage's lifetime fit is not compared with SHARC's `make_fit.py` (8.17).
- With `hop_energy = "previous"` the drift check cannot see an energy change at an accepted hop
  (8.18).
- Restart robustness: a `meta.json` without `log_records` is accepted (it would truncate
  `steps.log`); no fsync of the restart generations (safe against a process kill, not a power
  loss); a short window between starting a worker and recording it (deferred).
- One live-SHARC test is flaky (water CAS(4,4)/STO-3G excitation energies; never in CI).

### Upgrade notes
Projects computed with code before this release need a rerun from the first changed stage:
`--rerun-from dynamics` (dynamics stage version 3; it also recomputes the analysis),
`--rerun-from analysis` (analysis stage version 3), `--rerun-from excitations` (excitations
stage version 2), and for CASSCF projects `--rerun-from optimize` (or `frequencies` without
`optimize`) for the CASSCF start rule. `gqteashmd run` stops with exit 3 and names the stage.

### Environment
Tested with Python 3.12.16, PySCF 2.14.0, NumPy 2.5.4, SciPy 1.18.1, h5py 3.16.0,
geomeTRIC 1.1.1 and pydantic 2.14.3 on Oracle Linux 9.5 (WSL2); the exact environment is
`environment.lock.txt` (linux-64).
