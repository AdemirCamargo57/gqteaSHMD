"""Plain-text copies of one trajectory's output.h5 (USER_MANUAL section 6).

``write_text_outputs(output.h5)`` writes, next to it:

- ``output.dat``: every dataset except the positions and velocities, one row per record,
  columns separated by spaces, a ``#`` header with the file attributes, the units and the
  numbered column names (loads with gnuplot, ``numpy.loadtxt``, a spreadsheet), then two
  columns for plotting: ``active_state`` (the active state as a floating-point number) and
  ``e_active`` (its energy, the surface the nuclei move on);
- ``TRAJEC.xyz``: the positions as a multi-frame XYZ file in angstrom;
- ``VELOC.xyz``: the velocities in the same layout, in bohr per atomic unit of time.

The files are read from the finished output.h5, so they hold exactly its records and units
(no conversion except the positions to angstrom). They are copies: nothing reads them back.
h5py is imported inside the function.

``steps.dat`` is the live view: one line per steps.log record (every accepted (sub)step), energies
in eV, written by the runner while the trajectory runs (``append_steps_line``) and rewritten from
steps.log whenever the runner starts or resumes (``write_steps_dat``), so it always matches the
restart. Nothing reads it back either. Its last two columns are the same two for plotting.
``rewrite_steps_dat(output.h5)`` rebuilds it from the steps.log next to a finished output.h5
(``gqteashmd export-text``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gqteashmd.core.units import AU_TIME_IN_FS, BOHR_IN_ANGSTROM, HARTREE_IN_EV
from gqteashmd.trajectory.store import StepLog
from gqteashmd.util.fileio import write_text_atomic

OUTPUT_TEXT_FILE = "output.dat"
TRAJECTORY_XYZ_FILE = "TRAJEC.xyz"
VELOCITY_XYZ_FILE = "VELOC.xyz"
STEPS_TEXT_FILE = "steps.dat"
STEPS_LOG_FILE = "steps.log"

# the column order of output.dat: output.h5's datasets in the order of USER_MANUAL section 6,
# then the schema-2 (triplet) ones, then any other dataset by name
_ORDER = (
    "time_fs",
    "step",
    "grid_step",
    "ticks",
    "depth",
    "active",
    "hop_from",
    "hop_to",
    "frustrated",
    "rung_changed",
    "rejections",
    "random_number",
    "min_singular_value",
    "energies",
    "e_total",
    "e_kinetic",
    "populations",
    "coefficients_real",
    "coefficients_imag",
    "probabilities",
    "active_diag",
    "hop_from_diag",
    "hop_to_diag",
    "energies_diag",
    "populations_diag",
)
_GEOMETRY = ("positions", "velocities")
_FLOAT = "{:18.10e}"
_INT = "{:9d}"


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list | tuple):
        return " ".join(_text(v) for v in value)
    if isinstance(value, np.generic):
        value = value.item()
    return " ".join(str(value).split())  # one line: newlines and runs of blanks become a blank


def _read(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str]]:
    import h5py

    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    try:
        with h5py.File(path, "r") as f:
            attrs = {k: v for k, v in f.attrs.items()}
            data = {name: np.asarray(d[()]) for name, d in f.items()}
            units = {name: _text(d.attrs.get("units", "-")) for name, d in f.items()}
    except OSError as exc:
        raise ValueError(f"{path} is not a readable HDF5 file: {exc}") from exc
    for name in ("time_fs", *_GEOMETRY):
        if name not in data:
            raise ValueError(f"{path} lacks the dataset {name}")
    return attrs, data, units


def _columns(
    data: Mapping[str, np.ndarray], units: Mapping[str, str], labels: Sequence[str]
) -> list[tuple[str, np.ndarray, str]]:
    """(column name, one value per record, units) in the output.dat order."""
    names = [n for n in _ORDER if n in data]
    names += sorted(n for n in data if n not in _ORDER and n not in _GEOMETRY)
    columns = []
    for name in names:
        values = data[name]
        if values.ndim == 1:
            columns.append((name, values, units[name]))
            continue
        width = values.shape[1]
        # spin-free per-state data by label; the diagonal basis (triplets) by 0-based index
        keys = list(labels) if width == len(labels) else [str(k) for k in range(width)]
        columns += [(f"{name}[{key}]", values[:, k], units[name]) for k, key in enumerate(keys)]
    return columns + _active_columns(data, units)


def _active_columns(
    data: Mapping[str, np.ndarray], units: Mapping[str, str]
) -> list[tuple[str, np.ndarray, str]]:
    """The two plotting columns: the active state as a float and the active state's energy.

    The state is output.h5's ``active`` (spin-free in a triplet run); the energy is that of the
    surface the nuclei move on, ``energies[active]``, or with triplets (schema 2)
    ``energies_diag[active_diag]``, so it equals ``e_total - e_kinetic`` in both.
    """
    if "active" not in data or "energies" not in data:
        return []
    active = data["active"]
    if "active_diag" in data and "energies_diag" in data:
        index, energies, unit = data["active_diag"], data["energies_diag"], units["energies_diag"]
    else:
        index, energies, unit = active, data["energies"], units["energies"]
    e_active = energies[np.arange(index.shape[0]), index.astype(np.intp)]
    return [
        ("active_state", active.astype(float), units["active"]),
        ("e_active", e_active, unit),
    ]


def format_output_dat(
    attrs: Mapping[str, Any], data: Mapping[str, np.ndarray], units: Mapping[str, str]
) -> str:
    """The text of output.dat for one output.h5's attributes, datasets and units."""
    labels = _text(attrs.get("state_labels", "")).split()
    columns = _columns(data, units, labels)
    lines = [
        "# gqteashmd trajectory: a text copy of output.h5 (USER_MANUAL section 6)",
        "# one row per record of output.h5; positions and velocities are in TRAJEC.xyz, VELOC.xyz",
    ]
    lines += [f"# {key} = {_text(attrs[key])}" for key in sorted(attrs)]
    lines += [f"# column {i} {name} [{unit}]" for i, (name, _, unit) in enumerate(columns, start=1)]
    formats = [_INT if np.issubdtype(v.dtype, np.integer) else _FLOAT for _, v, _ in columns]
    integer = [np.issubdtype(v.dtype, np.integer) for _, v, _ in columns]
    for r in range(data["time_fs"].shape[0]):
        fields = [
            fmt.format(int(values[r]) if is_int else float(values[r]))
            for fmt, is_int, (_, values, _) in zip(formats, integer, columns, strict=True)
        ]
        lines.append(" ".join(fields))
    return "\n".join(lines) + "\n"


def format_xyz(
    symbols: Sequence[str], frames: np.ndarray, comments: Sequence[str], fmt: str
) -> str:
    """A multi-frame XYZ text: for each frame the atom count, a comment, one line per atom."""
    lines: list[str] = []
    for frame, comment in zip(frames, comments, strict=True):
        lines += [str(len(symbols)), comment]
        lines += [
            f"{symbol:<2s} " + " ".join(fmt.format(float(x)) for x in xyz)
            for symbol, xyz in zip(symbols, frame, strict=True)
        ]
    return "\n".join(lines) + "\n" if lines else ""


def write_text_outputs(output_h5: Path) -> tuple[Path, Path, Path]:
    """Write output.dat, TRAJEC.xyz and VELOC.xyz next to ``output_h5``; return their paths.

    Each file is written atomically. ValueError naming the file for a missing or unreadable
    output.h5.
    """
    path = Path(output_h5)
    attrs, data, units = _read(path)
    n_atoms = data["positions"].shape[1] if data["positions"].ndim == 3 else 0
    symbols = _text(attrs.get("symbols", "")).split() or ["X"] * n_atoms
    if len(symbols) != n_atoms:
        raise ValueError(f"{path}: {len(symbols)} symbols for {n_atoms} atoms")
    labels = _text(attrs.get("state_labels", "")).split()
    times = data["time_fs"]
    active = data.get("active")
    e_total = data.get("e_total")

    def comment(i: int, extra: str) -> str:
        parts = [f"t = {times[i]:.4f} fs"]
        if active is not None:
            a = int(active[i])
            parts.append(f"active = {labels[a] if 0 <= a < len(labels) else a}")
        if e_total is not None:
            parts.append(f"E_tot = {float(e_total[i]):.10f} Eh")
        return "  ".join(parts + [extra])

    m = times.shape[0]
    output = path.with_name(OUTPUT_TEXT_FILE)
    trajectory = path.with_name(TRAJECTORY_XYZ_FILE)
    velocity = path.with_name(VELOCITY_XYZ_FILE)
    write_text_atomic(output, format_output_dat(attrs, data, units))
    write_text_atomic(
        trajectory,
        format_xyz(
            symbols,
            data["positions"] * BOHR_IN_ANGSTROM,
            [comment(i, "positions in angstrom") for i in range(m)],
            "{:16.10f}",
        ),
    )
    write_text_atomic(
        velocity,
        format_xyz(
            symbols,
            data["velocities"],
            [comment(i, "velocities in bohr per atomic unit of time") for i in range(m)],
            "{:18.10e}",
        ),
    )
    return output, trajectory, velocity


# ---------------------------------------------------------------------------- steps.dat
_STEPS_INTRO = (
    "# gqteashmd steps.dat: one line per accepted (sub)step of this trajectory, written while it"
    " runs\n"
    "# state = the active state as a number (0 = S0, in the order of the E_ and P_ columns);"
    " E_act_eV = its energy\n"
    "# energies in eV; drift_eV = E_tot - E_tot(t = 0); min_sv = smallest overlap singular value"
    " (- at t = 0)\n"
    "# hop = from->to at a surface hop, frustr = a frustrated hop; rej = rejected attempts before"
    " this step\n"
)
_STEPS_FIXED = (
    ("step", "{:>7}"),
    ("time_fs", "{:>10}"),
    ("active", "{:>6}"),
    ("E_tot_eV", "{:>14}"),
    ("E_kin_eV", "{:>10}"),
    ("drift_eV", "{:>10}"),
    ("min_sv", "{:>7}"),
    ("hop", "{:>10}"),
    ("rej", "{:>4}"),
)
_ENERGY = "{:>14}"
_POPULATION = "{:>10}"
_STATE = "{:>6}"


def steps_header(labels: Sequence[str]) -> str:
    """The comment lines of steps.dat; the last one names the columns."""
    cells = [fmt.format(name) for name, fmt in _STEPS_FIXED]
    cells += [_ENERGY.format(f"E_{label}_eV") for label in labels]
    cells += [_POPULATION.format(f"P_{label}") for label in labels]
    cells += [_STATE.format("state"), _ENERGY.format("E_act_eV")]
    return _STEPS_INTRO + "#" + " ".join(cells)[1:] + "\n"


def _active(row: np.void, spin_free: bool) -> int:
    return int(row["active_mch"] if spin_free else row["active"])


def format_steps_line(
    row: np.void,
    labels: Sequence[str],
    *,
    e_total0: float,
    spin_free: bool,
    previous: int | None,
) -> str:
    """One steps.log record as a steps.dat line (no newline).

    ``labels`` are the spin-free state labels; with ``spin_free`` (a triplet run) the active state,
    energies and populations are the log's spin-free (MCH) columns, otherwise the plain ones.
    ``previous`` is the previous record's active state (in the same labels), for the hop column.
    """
    active = _active(row, spin_free)
    if bool(row["frustrated"]):
        hop = "frustr"
    elif int(row["hop_to"]) >= 0 and previous is not None:
        hop = f"{labels[previous]}->{labels[active]}"
    else:
        hop = "-"
    sv = float(row["min_singular_value"])
    if spin_free:
        energies = np.asarray(row["energies_sf"], dtype=float)
        populations = np.asarray(row["populations_mch"], dtype=float)
        # the surface the nuclei move on: the active diagonal state
        e_active = float(row["energies_diag"][int(row["active"])])
    else:
        energies = np.asarray(row["energies"], dtype=float)
        populations = (
            np.asarray(row["c_real"], dtype=float) ** 2
            + np.asarray(row["c_imag"], dtype=float) ** 2
        )
        e_active = float(energies[active])
    e_total = float(row["e_total"])
    values = (
        str(int(row["step"])),
        f"{float(row['time_au']) * AU_TIME_IN_FS:.4f}",
        labels[active],
        f"{e_total * HARTREE_IN_EV:.6f}",
        f"{float(row['e_kinetic']) * HARTREE_IN_EV:.5f}",
        f"{(e_total - e_total0) * HARTREE_IN_EV:.5f}",
        f"{sv:.4f}" if np.isfinite(sv) else "-",
        hop,
        str(int(row["rejections"])),
    )
    cells = [fmt.format(v) for (_, fmt), v in zip(_STEPS_FIXED, values, strict=True)]
    cells += [_ENERGY.format(f"{e * HARTREE_IN_EV:.6f}") for e in energies]
    cells += [_POPULATION.format(f"{p:.6f}") for p in populations]
    cells += [_STATE.format(f"{active:.1f}"), _ENERGY.format(f"{e_active * HARTREE_IN_EV:.6f}")]
    return " ".join(cells)


def write_steps_dat(
    path: Path, rows: np.ndarray, labels: Sequence[str], *, spin_free: bool
) -> None:
    """Write steps.dat afresh from steps.log records (atomically)."""
    lines = [steps_header(labels)]
    previous: int | None = None
    e_total0 = float(rows[0]["e_total"]) if len(rows) else 0.0
    for row in rows:
        lines.append(
            format_steps_line(
                row, labels, e_total0=e_total0, spin_free=spin_free, previous=previous
            )
            + "\n"
        )
        previous = _active(row, spin_free)
    write_text_atomic(Path(path), "".join(lines))


def rewrite_steps_dat(output_h5: Path) -> Path | None:
    """Rebuild steps.dat from the steps.log next to a finished ``output_h5``; return its path.

    The log's layout comes from output.h5 (the diagonal state count from ``probabilities``, the
    coordinates from ``positions``, the spin-free labels and, with triplets, ``n_triplets``).
    None without a steps.log; ValueError naming the file when the log does not fit that layout.
    """
    path = Path(output_h5)
    log_path = path.with_name(STEPS_LOG_FILE)
    if not log_path.is_file():
        return None
    attrs, data, _ = _read(path)
    labels = _text(attrs.get("state_labels", "")).split()
    triplets = int(attrs.get("n_triplets", 0)) > 0
    if "probabilities" not in data or data["probabilities"].ndim != 2:
        raise ValueError(f"{path} lacks the dataset probabilities")
    n_states = data["probabilities"].shape[1]
    n_dof = int(np.prod(data["positions"].shape[1:]))
    log = StepLog(log_path, n_states, n_dof, n_spin_free=len(labels) if triplets else None)
    size = log_path.stat().st_size
    if size % log.dtype.itemsize:
        raise ValueError(
            f"{log_path} ({size} bytes) is not a whole number of the {log.dtype.itemsize}-byte "
            "records that output.h5 implies"
        )
    target = path.with_name(STEPS_TEXT_FILE)
    write_steps_dat(target, log.read(), labels, spin_free=triplets)
    return target


def append_steps_line(path: Path, line: str) -> None:
    """Add one line to steps.dat; the file is closed again so a reader sees it at once."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
