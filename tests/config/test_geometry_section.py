"""The [geometry] input table (geometry analysis spec 2026-12-06, section 1)."""

import json

import pytest

from gqteashmd.config.loader import load_config, write_snapshot
from gqteashmd.errors import ConfigError

ELECTRONIC = '[electronic]\nmethod = "tda"\nbasis = "sto-3g"\nfunctional = "hf"\nsinglets = 3\n'
DYNAMICS = "[dynamics]\ntmax_fs = 2.0\ndt_fs = 0.5\n"


def _load(tmp_path, write_input, geometry, dynamics=DYNAMICS):
    return load_config(write_input(tmp_path, extra=ELECTRONIC + dynamics + geometry)).config


def test_a_valid_table_keeps_the_input_order(tmp_path, write_input):
    cfg = _load(
        tmp_path,
        write_input,
        "[geometry]\nbond.OH2 = [1, 3]\nbond.OH1 = [1, 2]\nangle.HOH = [2, 1, 3]\n",
    )
    assert cfg.geometry is not None
    assert cfg.geometry.model_dump(mode="json") == {
        "bond": {"OH2": [1, 3], "OH1": [1, 2]},
        "angle": {"HOH": [2, 1, 3]},
        "dihedral": {},
        "pyramid": {},
    }


@pytest.mark.parametrize(
    ("geometry", "message"),
    [
        ("[geometry]\nbond.x = [1, 2, 3]\n", "geometry.bond.x needs 2 atom numbers, got 3"),
        ("[geometry]\nangle.x = [1, 2]\n", "geometry.angle.x needs 3 atom numbers, got 2"),
        ("[geometry]\ndihedral.x = [0, 1, 2, 3]\n", "atom numbers start at 1"),
        ("[geometry]\npyramid.x = [1, 2, 2, 3]\n", "an atom appears twice"),
        ('[geometry]\nbond."C C" = [1, 2]\n', "may contain only letters, digits, _ and -"),
        ("[geometry]\n", "lists no coordinate"),
        ("[geometry]\ntorsion.x = [1, 2, 3, 4]\n", "torsion"),
        ("[geometry]\nbond.x = [1, true]\n", "bond"),
    ],
)
def test_input_errors(tmp_path, write_input, geometry, message):
    with pytest.raises(ConfigError, match=message):
        _load(tmp_path, write_input, geometry)


def test_several_errors_are_reported_at_once(tmp_path, write_input):
    with pytest.raises(ConfigError) as info:
        _load(tmp_path, write_input, "[geometry]\nbond.a = [1]\nangle.b = [1, 1, 2]\n")
    text = str(info.value)
    assert "geometry.bond.a needs 2" in text and "geometry.angle.b: an atom appears twice" in text


def test_geometry_needs_a_dynamics_table(tmp_path, write_input):
    with pytest.raises(ConfigError, match=r"\[geometry\] needs a \[dynamics\] table"):
        _load(tmp_path, write_input, "[geometry]\nbond.x = [1, 2]\n", dynamics="")


def test_the_snapshot_without_geometry_has_no_geometry_key(tmp_path, write_input):
    path = write_input(tmp_path, extra=ELECTRONIC + DYNAMICS)
    loaded = load_config(path)
    write_snapshot(loaded, tmp_path / "config.json")
    # "geometry" also names molecule.geometry (the XYZ file), so test the top level only
    assert "geometry" not in json.loads((tmp_path / "config.json").read_text())


def test_the_snapshot_with_geometry_round_trips(tmp_path, write_input):
    from gqteashmd.config.loader import load_snapshot

    path = write_input(tmp_path, extra=ELECTRONIC + DYNAMICS + "[geometry]\nbond.x = [1, 2]\n")
    loaded = load_config(path)
    write_snapshot(loaded, tmp_path / "config.json")
    again = load_snapshot(tmp_path / "config.json").config
    assert again.geometry == loaded.config.geometry


def test_the_init_template_mentions_geometry():
    from gqteashmd import cli

    assert "# [geometry]" in cli.TEMPLATE
