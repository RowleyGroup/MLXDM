"""Scientific invariants and regression values. A passing test does not establish accuracy."""
import ase
import numpy as np
import pytest
import torch

import torchanipbe0
from torchanipbe0 import agent

# Regression values for the released weights (float32, CPU). Update only together
# with a deliberate change of model weights, and record the reason in the commit.
REF = {"total": -4157.03799, "dispersion": -0.019514}   # S22 water dimer, eV (restored <M3^2> network)


def test_composite_is_sum_of_parts(dimer, mlxdm2):
    """E(ANIPBE0-2x+MLXDM2) = E(ANIPBE0-2x) + E(MLXDM2): energies are additive."""
    calc = mlxdm2.ase()
    sp = calc.species_to_tensor(dimer.get_chemical_symbols()).unsqueeze(0)
    x = torch.tensor(dimer.get_positions(), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        total = mlxdm2((sp, x)).energies.item()
        parts = mlxdm2.ani_model((sp, x)).energies.item() + mlxdm2.disp_model((sp, x))[1].item()
    assert total == pytest.approx(parts, abs=1e-5)


def test_dispersion_vanishes_beyond_cutoff(dimer):
    """Dispersion between monomers is switched to zero beyond 14 Angstrom."""
    far = dimer.copy()
    far.positions[3:] += [20.0, 0, 0]
    mono = [agent.evaluate(dimer[i:i + 3], forces=False)["results"]["dispersion_energy"] for i in (0, 3)]
    d = agent.evaluate(far, forces=False)["results"]["dispersion_energy"]
    assert d == pytest.approx(sum(mono), abs=1e-5)


def test_forces_are_energy_gradient(dimer, mlxdm2):
    """Analytic forces match central finite differences of the energy (float32 tolerance)."""
    a = dimer.copy()
    a.calc = mlxdm2.ase()
    f = a.get_forces()
    h, fd = 5e-3, np.zeros_like(f)
    for i in range(len(a)):
        for k in range(3):
            for s in (1, -1):
                b = a.copy(); b.calc = mlxdm2.ase()
                b.positions[i, k] += s * h
                fd[i, k] -= s * b.get_potential_energy() / (2 * h)
    assert np.abs(f - fd).max() < 0.05


def test_periodic_large_box_equals_gas_phase(dimer, mlxdm2):
    """With a box much larger than all cutoffs, periodic and gas-phase energies agree."""
    gas = dimer.copy(); gas.calc = mlxdm2.ase()
    box = dimer.copy(); box.set_cell([40, 40, 40]); box.set_pbc(True); box.center(); box.calc = mlxdm2.ase()
    assert box.get_potential_energy() == pytest.approx(gas.get_potential_energy(), abs=2e-3)


def test_regression_values(dimer):
    out = agent.evaluate(dimer, forces=False)["results"]
    assert out["total_energy"] == pytest.approx(REF["total"], abs=2e-3)
    assert out["dispersion_energy"] == pytest.approx(REF["dispersion"], abs=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matches_cpu(dimer):
    cpu = agent.evaluate(dimer, device="cpu", forces=False)["results"]["total_energy"]
    gpu = agent.evaluate(dimer, device="cuda", forces=False)["results"]["total_energy"]
    assert gpu == pytest.approx(cpu, abs=2e-3)


def test_m3_network_is_not_a_copy_of_m2():
    """Regression guard: v2.0 shipped the <M2^2> weights as the <M3^2> network (commit 7f42939)."""
    import hashlib
    from pathlib import Path
    base = Path(torchanipbe0.__file__).parent / "resources" / "dispersion_2x"
    digest = lambda q: hashlib.sha256((base / q / "best.pt").read_bytes()).hexdigest()
    assert len({digest(q) for q in ("m1", "m2", "m3", "v")}) == 4
