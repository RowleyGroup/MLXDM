"""Check and time torchanipbe0.md_graph.GraphFIRE against ase.optimize.FIRE (model.ase()).

Systems: dimethyl sulfide (ase.build) and water clusters of 100/300 molecules cut
from tests/water_ball_01000.xyz. For each: max |dr| between the two FIRE
trajectories after 20 steps (same algorithm, so they should coincide until
float32 round-off grows), steps to fmax = 0.05 eV/A, final energies and wall time.

    PYTHONPATH=. python tests/benchmark_fire_graph.py
"""
import time

import ase.build
import ase.io
import numpy as np
import torch
from ase.optimize import FIRE

import torchanipbe0
from torchanipbe0 import units
from torchanipbe0.md_graph import GraphFIRE

dev = torch.device("cuda")
FMAX, STEPS = 0.05, 2000
model = torchanipbe0.models.ANIPBE0_2x(periodic_table_index=False).to(dev)

ball = ase.io.read("tests/water_ball_01000.xyz")
pos = ball.get_positions()
order = np.argsort(np.linalg.norm(pos[0::3] - pos[0::3].mean(0), axis=1))


def cluster(nw):
    idx = np.sort(np.concatenate([3 * order[:nw], 3 * order[:nw] + 1, 3 * order[:nw] + 2]))
    return ball[idx]


systems = {"CH3SCH3": ase.build.molecule("CH3SCH3"), "100 H2O": cluster(100), "300 H2O": cluster(300)}


def ase_calc():
    calc = model.ase()
    calc.device = dev                     # see CLAUDE.md: the calculator caches its device
    return calc


def sync():
    torch.cuda.synchronize()


print(f"device: {torch.cuda.get_device_name()}")
print(f"{'system':>9} {'atoms':>5} {'|dr|@20':>8} | {'ASE steps':>9} {'E (Ha)':>14} {'s':>6} | "
      f"{'graph steps':>11} {'E (Ha)':>14} {'s':>6} | dE (kcal/mol)")
for name, atoms in systems.items():
    species = model.species_to_tensor(atoms.get_chemical_symbols()).unsqueeze(0).to(dev)
    x0 = torch.tensor(atoms.get_positions(), dtype=torch.float32, device=dev)

    # trajectory agreement after 20 steps (eager, block=20)
    a20 = atoms.copy()
    a20.calc = ase_calc()
    FIRE(a20, logfile=None).run(fmax=0.0, steps=20)
    g20 = GraphFIRE(model, species, x0, block=20)
    g20.run(fmax=0.0, steps=20)
    dr20 = np.abs(g20.x.cpu().numpy() - a20.get_positions()).max()

    # full optimizations
    a = atoms.copy()
    a.calc = ase_calc()
    opt = FIRE(a, logfile=None)
    t0 = time.perf_counter()
    opt.run(fmax=FMAX, steps=STEPS)
    t_ase = time.perf_counter() - t0
    e_ase = a.get_potential_energy() / units.HARTREE_TO_EV

    GraphFIRE(model, species, x0).run(fmax=FMAX, steps=40)          # capture/warm-up, untimed
    sync()
    g = GraphFIRE(model, species, x0)
    t0 = time.perf_counter()
    _, conv = g.run(fmax=FMAX, steps=STEPS)
    sync()
    t_g = time.perf_counter() - t0
    e_g = g.potential_energy().item()
    print(f"{name:>9} {len(atoms):5d} {dr20:8.1e} | {opt.nsteps:9d} {e_ase:14.6f} {t_ase:6.1f} | "
          f"{g.nsteps_done:>8d}{'' if conv else '(nc)':>3} {e_g:14.6f} {t_g:6.1f} | "
          f"{(e_g - e_ase) * units.HARTREE_TO_KCALMOL:+.2f}")
