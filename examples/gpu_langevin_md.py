"""NVT molecular dynamics with the GPU-resident BAOAB integrator (no ASE round trip per step).

    python examples/gpu_langevin_md.py [--device cuda] [--steps 1000]
"""
import argparse

import ase.build
import torch

import torchanipbe0
from torchanipbe0.md import Langevin

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--steps", type=int, default=1000)
a = p.parse_args()

model = torchanipbe0.models.ANIPBE0_2x_MLXDM_2x().to(a.device)
calc = model.ase()                                   # only for the species mapping
atoms = ase.build.molecule("CH3SCH3")
species = calc.species_to_tensor(atoms.get_chemical_symbols()).to(a.device).unsqueeze(0)
x = torch.tensor(atoms.get_positions(), dtype=torch.float32, device=a.device).unsqueeze(0)
v = torch.zeros_like(x)
masses = torch.tensor(atoms.get_masses(), dtype=torch.float32, device=a.device)

md = Langevin(model, species, x, v, masses, timestep=0.5, temperature=300.0, friction=0.01)
for block in range(5):
    md.run(a.steps // 5)
    print(f"step {(block + 1) * (a.steps // 5):6d}  E_total {md.total_energy().item():.6f} Hartree")
