"""Energy, forces and electronic/dispersion decomposition for one molecule.

    python examples/single_point.py [structure.xyz] [--device cuda]
"""
import argparse
import json

import ase.build
import ase.io

from torchanipbe0.agent import evaluate

p = argparse.ArgumentParser()
p.add_argument("structure", nargs="?", help="ASE-readable file (default: dimethyl sulfide)")
p.add_argument("--device", default="cpu")
a = p.parse_args()
atoms = ase.io.read(a.structure) if a.structure else ase.build.molecule("CH3SCH3")

out = evaluate(atoms, model="anipbe0-2x+mlxdm2", device=a.device)
if out["status"] != "success":
    raise SystemExit(out["error"])
r = out["results"]
print(f"total      {r['total_energy']:.4f} eV")
print(f"electronic {r['electronic_energy']:.4f} eV")
print(f"dispersion {r['dispersion_energy']:.4f} eV")
print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1))
