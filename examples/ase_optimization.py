"""Geometry optimization with the ASE calculator (CPU or GPU).

    python examples/ase_optimization.py [--device cuda]
"""
import argparse

import ase.build
import torch
from ase.optimize import BFGS

import torchanipbe0

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu")
a = p.parse_args()

model = torchanipbe0.models.ANIPBE0_2x_MLXDM_2x().to(a.device)
calc = model.ase()
calc.device = torch.device(a.device)   # required: the calculator snapshots its device at construction

atoms = ase.build.molecule("CH3SCH3")
atoms.rattle(0.05, seed=1)
atoms.calc = calc
BFGS(atoms, logfile="-").run(fmax=0.01, steps=200)
print(f"final energy {atoms.get_potential_energy():.4f} eV")
