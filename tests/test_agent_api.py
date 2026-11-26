"""Agent-facing interface: capabilities, validation, structured output, CLI."""
import json
import os
import subprocess
import sys

import ase
import pytest

from torchanipbe0 import agent


def test_capabilities_match_model_species(mlxdm2):
    caps = agent.capabilities()
    assert caps["supported_elements"] == list(mlxdm2.ani_model.species)
    assert set(caps["models"]) == set(agent.MODELS)


@pytest.mark.parametrize("atoms,kw,msg", [
    (ase.Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]]), {}, "unsupported elements"),
    (ase.Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), {"charge": 1}, "neutral"),
    (ase.Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), {"multiplicity": 3}, "closed-shell"),
    (ase.Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.2]]), {}, "minimum interatomic distance"),
])
def test_validation_rejects_unsupported_input(atoms, kw, msg):
    r = agent.validate(atoms, **kw)
    assert not r["supported"] and any(msg in p for p in r["problems"])
    out = agent.evaluate(atoms, **kw)
    assert out["status"] == "error" and msg in out["error"]


def test_evaluate_structured_output(dimer):
    out = agent.evaluate(dimer)
    assert out["status"] == "success"
    r = out["results"]
    assert r["total_energy"] == pytest.approx(r["electronic_energy"] + r["dispersion_energy"])
    assert r["dispersion_energy"] < 0
    assert len(r["forces"]) == len(dimer)
    json.dumps(out)  # must be serializable


def test_cli_exit_codes(tmp_path, dimer):
    good, bad = tmp_path / "dimer.xyz", tmp_path / "hbr.xyz"
    dimer.write(good)
    ase.Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]]).write(bad)
    # numpy (mkl-service) in this process sets MKL_THREADING_LAYER=INTEL, which a child
    # process that imports torch first cannot use; give the child the GNU layer.
    env = {**os.environ, "MKL_THREADING_LAYER": "GNU"}
    run = lambda *a: subprocess.run([sys.executable, "-m", "torchanipbe0.agent", *a],
                                    capture_output=True, text=True, env=env)
    r = run("evaluate", "--input", str(good), "--output", str(tmp_path / "out.json"))
    assert r.returncode == 0
    assert json.loads((tmp_path / "out.json").read_text())["status"] == "success"
    assert run("validate", "--input", str(bad)).returncode == 2
    assert run("evaluate", "--input", str(bad)).returncode == 2


def test_output_matches_schema(dimer):
    jsonschema = pytest.importorskip("jsonschema")
    from pathlib import Path
    schema = json.loads((Path(__file__).parents[1] / "schemas" / "evaluate_output.schema.json").read_text())
    jsonschema.validate(agent.evaluate(dimer, forces=True), schema)
    jsonschema.validate(agent.evaluate(ase.Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]])), schema)
