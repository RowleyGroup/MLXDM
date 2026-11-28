"""md_graph (static-shape ANI forces, GraphLangevin, GraphFIRE) agrees with the reference path."""
import ase
import ase.build
import numpy as np
import pytest
import torch
from ase.optimize import FIRE

import torchanipbe0
from torchanipbe0 import units
from torchanipbe0.md_graph import GraphFIRE, GraphLangevin


@pytest.fixture(scope="module")
def ani():
    m = torchanipbe0.models.ANIPBE0_2x(periodic_table_index=False)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def cluster():
    """Dimethyl sulfide plus two waters: H, C, O, S and both intra- and intermolecular pairs."""
    a = ase.build.molecule("CH3SCH3")
    for shift in ([3.2, 0, 0], [-3.0, 1.5, 0.5]):
        w = ase.build.molecule("H2O")
        w.translate(shift)
        a += w
    return a


def reference(ani, sp, x):
    x = x.clone().requires_grad_(True)
    e = ani((sp, x.unsqueeze(0))).energies
    return e.double().item(), -torch.autograd.grad(e.sum(), x)[0]


def test_static_forces_match_reference(ani):
    """Energy and forces of the static-shape path equal ANIPBE0_2x (float32 tolerance)."""
    a = cluster()
    sp = ani.species_to_tensor(a.get_chemical_symbols()).unsqueeze(0)
    x = torch.tensor(a.get_positions(), dtype=torch.float32)
    md = GraphLangevin(ani, sp, x, torch.zeros_like(x), torch.tensor(a.get_masses(), dtype=torch.float32),
                       timestep=0.5, temperature=300.0, friction=0.01, use_graph=False, block=10)
    md.run(10)
    e_ref, f_ref = reference(ani, sp, md.x)
    f = md.acc * md.m / md._accel_factor
    assert md.potential_energy().item() == pytest.approx(e_ref, abs=1e-5)
    assert (f - f_ref).abs().max().item() < 1e-5


def test_fire_matches_ase(ani):
    """GraphFIRE follows ase.optimize.FIRE step for step."""
    a = cluster()
    sp = ani.species_to_tensor(a.get_chemical_symbols()).unsqueeze(0)
    ref = a.copy()
    ref.calc = ani.ase()
    FIRE(ref, logfile=None).run(fmax=0.0, steps=10)
    opt = GraphFIRE(ani, sp, torch.tensor(a.get_positions(), dtype=torch.float32), use_graph=False, block=10)
    opt.run(fmax=0.0, steps=10)
    assert np.abs(opt.x.numpy() - ref.get_positions()).max() < 1e-4
    assert opt.potential_energy().item() * units.HARTREE_TO_EV == pytest.approx(ref.get_potential_energy(), abs=1e-4)


def test_neighbour_overflow_raises(ani):
    """A neighbour table that is too narrow is reported, not silently truncated."""
    a = cluster()
    sp = ani.species_to_tensor(a.get_chemical_symbols()).unsqueeze(0)
    opt = GraphFIRE(ani, sp, torch.tensor(a.get_positions(), dtype=torch.float32),
                    k_radial=3, k_angular=2, use_graph=False, block=1)
    with pytest.raises(RuntimeError, match="overflow"):
        opt.run(steps=1)
