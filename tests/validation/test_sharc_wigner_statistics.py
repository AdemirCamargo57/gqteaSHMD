"""Our harmonic Wigner sampler against SHARC 4.1 wigner.py (run as a black box) for water."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ks_2samp

from gqteashmd.chem.masses import isotope_mass
from gqteashmd.config.schema import ElectronicSection
from gqteashmd.core.units import ANGSTROM_TO_BOHR, DALTON_IN_ME, HARTREE_IN_CM1
from gqteashmd.electronic.base import MoleculeSpec
from gqteashmd.electronic.pyscf_backend import PySCFBackend
from gqteashmd.vib.harmonic import harmonic_analysis
from gqteashmd.vib.molden import format_molden
from gqteashmd.vib.wigner import mode_widths, sample_wigner

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "sharc_compare"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pytestmark = [
    pytest.mark.sharc,
    pytest.mark.pyscf,
    pytest.mark.skipif(
        not (os.environ.get("SHARC_HOME") and os.environ.get("SHARC_PYTHON")),
        reason="needs SHARC_HOME and SHARC_PYTHON",
    ),
]

SYMBOLS = ("O", "H", "H")
GEOMETRY_ANGSTROM = np.array(  # RHF/STO-3G minimum
    [
        [0.0, 0.0, 0.1501683345],
        [0.0, 0.7580805047, -0.4856341673],
        [0.0, -0.7580805047, -0.4856341673],
    ]
)


def _internal(positions):
    """Both O-H distances (bohr) and the HOH angle (degrees) for each sample."""
    v1 = positions[:, 1] - positions[:, 0]
    v2 = positions[:, 2] - positions[:, 0]
    r1 = np.linalg.norm(v1, axis=1)
    r2 = np.linalg.norm(v2, axis=1)
    cos = (v1 * v2).sum(axis=1) / (r1 * r2)
    return {"r_OH1": r1, "r_OH2": r2, "angle": np.degrees(np.arccos(cos))}


def _angular_momentum(masses_me, positions, velocities):
    m = masses_me[None, :, None]
    r = positions - (m * positions).sum(axis=1, keepdims=True) / masses_me.sum()
    return np.linalg.norm((m * np.cross(r, velocities)).sum(axis=1), axis=1)


def _std_se(x):
    """Standard error of the sample standard deviation from the fourth moment."""
    var = x.var(ddof=1)
    m4 = np.mean((x - x.mean()) ** 4)
    return np.sqrt((m4 - var**2) / (4.0 * x.size * var))


def _compare(name, ours, theirs, report):
    """Return (mean z, KS p, std z): differences in standard errors and the KS p-value."""
    se = np.sqrt(ours.var(ddof=1) / ours.size + theirs.var(ddof=1) / theirs.size)
    p = ks_2samp(ours, theirs).pvalue
    s_ours, s_sharc = ours.std(ddof=1), theirs.std(ddof=1)
    se_std = np.hypot(_std_se(ours), _std_se(theirs))
    z_std = (s_ours - s_sharc) / se_std
    report.append(
        f"{name:10s} ours mean {ours.mean():.6f} std {s_ours:.6f} | "
        f"SHARC mean {theirs.mean():.6f} std {s_sharc:.6f} | "
        f"diff/SE {(ours.mean() - theirs.mean()) / se:+.2f} | KS p {p:.4f} | "
        f"std ratio {s_ours / s_sharc:.4f} std diff/SE {z_std:+.2f}"
    )
    return abs(ours.mean() - theirs.mean()) / se, p, abs(z_std)


def _water():
    """Coordinates (bohr), masses (amu) and the RHF/STO-3G harmonic analysis of water."""
    settings = ElectronicSection.model_validate(
        {
            "method": "tda",
            "basis": "sto-3g",
            "functional": "hf",
            "singlets": 1,
            "scf_conv_tol": 1e-11,
        }
    )
    coords = GEOMETRY_ANGSTROM * ANGSTROM_TO_BOHR
    masses = np.array([isotope_mass(s) for s in SYMBOLS])
    backend = PySCFBackend(MoleculeSpec(SYMBOLS), settings)
    return coords, masses, harmonic_analysis(masses, coords, backend.ground_state_hessian(coords))


def _sharc_initconds(tmp_path, coords, analysis, n_samples, extra_args):
    """Run SHARC's wigner.py on our Molden file and parse its `initconds`."""
    molden = tmp_path / "freq.molden"
    molden.write_text(
        format_molden(SYMBOLS, coords, analysis.frequencies_cm1, analysis.modes_cartesian)
    )
    created = _load("run_wigner").run_wigner(
        Path(os.environ["SHARC_HOME"]),
        os.environ["SHARC_PYTHON"],
        molden,
        n_samples,
        tmp_path / "sharc",
        extra_args=extra_args,
    )
    path = next(p for p in created if p.name == "initconds")
    return _load("initconds").parse_initconds(path.read_text())


# At 3000 K SHARC's wigner.py -t is not the exact thermal Wigner function, and this comparison
# cannot be relied on to show it; test_sharc_thermal_widths_against_the_exact_ones tests the
# difference directly.
@pytest.mark.parametrize(
    ("temperature_K", "sharc_args"),
    [(0.0, ()), (1000.0, ("-t", "1000"))],
)
def test_wigner_statistics_match_sharc(tmp_path, temperature_K, sharc_args):
    coords, masses, analysis = _water()
    sharc = _sharc_initconds(tmp_path, coords, analysis, 2000, ("-r", "7", *sharc_args))

    ours = sample_wigner(
        masses,
        coords,
        analysis.frequencies_cm1,
        analysis.modes_mass_weighted,
        n_samples=20000,
        temperature_K=temperature_K,
        low_frequency_cutoff_cm1=10.0,
        rng=np.random.default_rng(1),
    )
    report = [f"frequencies cm-1: {analysis.frequencies_cm1}"]

    # Masses and zero-point energy.
    np.testing.assert_allclose(sharc["masses_amu"], masses, atol=1e-6)
    report.append(
        f"Eharm SHARC {sharc['eharm_hartree']:.10f} ours {ours.expected_mean_energy_hartree:.10f}"
    )
    report.append(f"SHARC header Temp {sharc['temperature_K']}")
    # Measured: SHARC's `Eharm` header is the zero-point energy sum(omega)/2 at every
    # temperature (at 1000 K it still equals our T = 0 value), so it is not the thermal mean.
    zero_point = (
        0.5 * np.sum(analysis.frequencies_cm1[analysis.frequencies_cm1 > 10.0]) / (HARTREE_IN_CM1)
    )
    assert sharc["eharm_hartree"] == pytest.approx(zero_point, abs=1e-8)
    if temperature_K == 0.0:
        assert sharc["eharm_hartree"] == pytest.approx(ours.expected_mean_energy_hartree, abs=1e-8)
    else:
        assert ours.expected_mean_energy_hartree > zero_point

    masses_me = masses * DALTON_IN_ME
    # Parser/unit check. SHARC's printed velocities have no net momentum or rotation, and its
    # `Ekin` line is the kinetic energy *before* that removal (measured: the line is never
    # smaller than the energy of the printed velocities, beyond 8-decimal rounding).
    own = 0.5 * (masses_me[None, :, None] * sharc["velocities_au"] ** 2).sum(axis=(1, 2))
    line = sharc["ekin_hartree"]
    report.append(
        f"SHARC Ekin line - Ekin(printed velocities): min {np.min(line - own):+.3e}, "
        f"mean {np.mean(line - own):.3e}, max {np.max(line - own):.3e}"
    )

    checks = []
    theirs_internal = _internal(sharc["positions_bohr"])
    ours_internal = _internal(ours.positions_bohr)
    for key in ours_internal:
        checks.append((key, *_compare(key, ours_internal[key], theirs_internal[key], report)))
    before = ours.kinetic_energy_hartree + ours.removed_kinetic_energy_hartree
    checks.append(("Ekin_after", *_compare("Ekin_after", ours.kinetic_energy_hartree, own, report)))
    checks.append(("Ekin_before", *_compare("Ekin_before", before, line, report)))

    l_ours = _angular_momentum(masses_me, ours.positions_bohr, ours.velocities_au)
    l_sharc = _angular_momentum(masses_me, sharc["positions_bohr"], sharc["velocities_au"])
    p_ours = np.linalg.norm((masses_me[None, :, None] * ours.velocities_au).sum(axis=1), axis=1)
    report.append(
        f"max|L| ours {l_ours.max():.3e} SHARC {l_sharc.max():.3e}; max|P| ours {p_ours.max():.3e}"
    )
    print("\n" + "\n".join(report))

    assert np.min(line - own) > -1e-6, "SHARC printed velocities carry more energy than its Ekin"
    for name, z, p, z_std in checks:
        assert z < 4.0, f"{name}: means differ by {z:.2f} standard errors"
        assert p > 1e-3, f"{name}: KS p-value {p:.2e}"
        assert z_std <= 4.0, f"{name}: standard deviations differ by {z_std:.2f} standard errors"
    assert l_ours.max() < 1e-3
    assert l_sharc.max() < 1e-3
    assert p_ours.max() < 1e-8


# SHARC 4.1 wigner.py -t is not the exact thermal Wigner function. Measured before this test was
# written (2026-11-29, `~/wigner_projection_50k.json` in WSL; the rule below was fixed after the
# 10000-sample numbers and before the 50000-sample runs): with 50000 SHARC samples the bend's
# variance at 3000 K is 0.939-0.950 of c/(2 omega), z -8.06 to -10.06 over seeds 7-16, kurtosis
# 3.10-3.16; at T = 0 every mode is within 1.83 SE over seeds 7-11. The two stretches are 1-3 %
# low (z -1.7 to -5.2), too close to the resolution to assert. Until 2026-11-29 this difference
# was a strict xfail of the 2000-sample comparison above, which failed only by chance: over seeds
# 7-16 that comparison fails in 0 of 10 runs (2 of 10 with 10000 SHARC samples), and the mode
# sign convention changed the draw of seed 7. Ours follows the exact Gaussian (unit tests; the
# stage's Gamma check).
THERMAL_SAMPLES = 50000
THERMAL_SEED = "7"
DEFICIT_Z = -4.0
CONTROL_Z = 4.0


@pytest.mark.parametrize("temperature_K", [0.0, 3000.0])
def test_sharc_thermal_widths_against_the_exact_ones(tmp_path, temperature_K):
    """SHARC's normal-coordinate variances against c/(2 omega): exact at 0 K, low at 3000 K."""
    coords, masses, analysis = _water()
    thermal = ("-t", str(int(temperature_K))) if temperature_K else ()
    sharc = _sharc_initconds(
        tmp_path, coords, analysis, THERMAL_SAMPLES, ("-r", THERMAL_SEED, *thermal)
    )
    sampled = analysis.frequencies_cm1 > 10.0
    modes = analysis.modes_mass_weighted[:, sampled]
    omega = analysis.frequencies_cm1[sampled] / HARTREE_IN_CM1
    # The inverse of sample_wigner's x = x0 + (q @ L.T) / sqrt(m): SHARC reads our geometry and
    # modes from the Molden file, so its samples are in the same frame.
    root = np.sqrt(np.repeat(masses * DALTON_IN_ME, 3))
    q = ((sharc["positions_bohr"] - coords[None]).reshape(THERMAL_SAMPLES, -1) * root) @ modes
    exact = mode_widths(omega, temperature_K)[0] ** 2
    var = q.var(axis=0, ddof=1)
    m4 = np.mean((q - q.mean(axis=0)) ** 4, axis=0)
    z = (var - exact) / np.sqrt((m4 - var**2) / THERMAL_SAMPLES)
    print(
        f"\nT = {temperature_K} K, frequencies cm-1 {analysis.frequencies_cm1[sampled]}"
        f"\nvariance / exact {var / exact}\nz {z}\nkurtosis {m4 / var**2}"
    )
    if temperature_K == 0.0:  # the projection's control: SHARC is exact at T = 0
        assert np.all(np.abs(z) < CONTROL_Z), z
        return
    bend = int(np.argmin(analysis.frequencies_cm1[sampled]))
    assert z[bend] < DEFICIT_Z, z
    # Report only: the internal-coordinate comparison with our sampler at this temperature.
    ours = _internal(
        sample_wigner(
            masses,
            coords,
            analysis.frequencies_cm1,
            analysis.modes_mass_weighted,
            n_samples=20000,
            temperature_K=temperature_K,
            low_frequency_cutoff_cm1=10.0,
            rng=np.random.default_rng(1),
        ).positions_bohr
    )
    theirs = _internal(sharc["positions_bohr"])
    report = []
    for key in ours:
        _compare(key, ours[key], theirs[key], report)
    print("\n".join(report))
