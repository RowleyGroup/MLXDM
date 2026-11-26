"""Interaction energy of a dimer, split into electronic and dispersion parts.

E_int = E(AB) - E(A) - E(B), with each monomer at its geometry in the complex.

    python examples/dimer_interaction.py [dimer.xyz --split N]   (N = atoms in monomer A)
"""
import argparse

import ase
import ase.io
from ase.units import kcal, mol

from torchanipbe0.agent import evaluate

p = argparse.ArgumentParser()
p.add_argument("dimer", nargs="?", help="ASE-readable dimer (default: S22 water dimer)")
p.add_argument("--split", type=int, default=3, help="number of atoms in the first monomer")
p.add_argument("--model", default="anipbe0-2x+mlxdm2")
p.add_argument("--device", default="cpu")
a = p.parse_args()
ab = ase.io.read(a.dimer) if a.dimer else ase.Atoms("OHHOHH", positions=[
    [-1.551007, -0.114520, 0.0], [-1.934259, 0.762503, 0.0], [-0.599677, 0.040712, 0.0],
    [1.350625, 0.111469, 0.0], [1.680398, -0.373741, -0.758561], [1.680398, -0.373741, 0.758561]])

parts = [evaluate(x, model=a.model, device=a.device, forces=False) for x in (ab, ab[:a.split], ab[a.split:])]
for o in parts:
    if o["status"] != "success":
        raise SystemExit(o["error"])
to_kcal = 1 / (kcal / mol)
for key in ("total_energy", "electronic_energy", "dispersion_energy"):
    e = parts[0]["results"][key] - parts[1]["results"][key] - parts[2]["results"][key]
    print(f"{key.replace('_energy', ''):10s} interaction energy {e * to_kcal:8.3f} kcal/mol")
