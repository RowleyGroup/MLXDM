"""Stable, machine-readable interface for scripts and AI agents.

    from torchanipbe0.agent import evaluate, validate, capabilities
    result = evaluate(atoms, model="anipbe0-2x+mlxdm2", device="cpu")

`evaluate` returns a JSON-serializable dict: total, electronic and dispersion
energies (eV), forces (eV/Angstrom), the validation report, and provenance
(software version, model, device, precision). It never raises for an
unsupported input; it returns status "error" with a reason instead.

Command line (installed as `torchanipbe0`):

    torchanipbe0 evaluate --input mol.xyz --output result.json [--model ...] [--device cuda]
    torchanipbe0 capabilities
    torchanipbe0 validate --input mol.xyz

Exit codes: 0 success, 2 unsupported input (validation failed), 1 runtime error.
"""
import argparse
import json
import sys
from importlib import resources

import numpy as np

SUPPORTED_ELEMENTS = ("H", "C", "N", "O", "S", "F", "Cl")
MODELS = {
    "anipbe0-2x": "ANIPBE0_2x",
    "anipbe0-2x+mlxdm2": "ANIPBE0_2x_MLXDM_2x",
    "anipbe0-2x+xdm-cc": "ANIPBE0_2x_XDM_2x_CC",
}
DEFAULT_MODEL = "anipbe0-2x+mlxdm2"
MIN_DISTANCE = 0.5  # Angstrom; closer pairs indicate a broken geometry


def capabilities():
    """Supported chemistry, models, units, numerics and limitations (dict)."""
    text = resources.files("torchanipbe0").joinpath("capabilities.json").read_text()
    return json.loads(text)


def validate(atoms, charge=0, multiplicity=1):
    """Check that `atoms` is within the supported domain. Returns a dict."""
    symbols = atoms.get_chemical_symbols()
    bad = sorted(set(symbols) - set(SUPPORTED_ELEMENTS))
    problems = []
    if bad:
        problems.append(f"unsupported elements: {', '.join(bad)} (supported: {', '.join(SUPPORTED_ELEMENTS)})")
    if charge != 0:
        problems.append(f"charge {charge}: only neutral systems are supported")
    if multiplicity != 1:
        problems.append(f"multiplicity {multiplicity}: only closed-shell singlets are supported")
    dmin = None
    if len(atoms) > 1:
        d = atoms.get_all_distances(mic=bool(atoms.pbc.any()))
        dmin = float(np.min(d[np.triu_indices(len(atoms), 1)]))
        if dmin < MIN_DISTANCE:
            problems.append(f"minimum interatomic distance {dmin:.3f} A < {MIN_DISTANCE} A")
    return {"supported": not problems, "problems": problems,
            "n_atoms": len(atoms), "elements": sorted(set(symbols)),
            "periodic": bool(atoms.pbc.any()), "min_distance_angstrom": dmin}


def _load(model, device):
    import torch
    from . import models
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    m = getattr(models, MODELS[model])().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    calc = m.ase()
    calc.device = torch.device(device)   # the ASE calculator snapshots its device at construction
    return m, calc


def evaluate(atoms, model=DEFAULT_MODEL, device="cpu", forces=True, charge=0, multiplicity=1):
    """Energy (eV), energy decomposition, forces and provenance for one structure."""
    import torchanipbe0 as _pkg
    __version__ = getattr(_pkg, "__version__", "unknown")
    import ase.units
    import torch

    out = {"status": "success", "model": model, "software": {"package": "torchanipbe0", "version": __version__},
           "device": device, "precision": "float32",
           "units": {"energy": "eV", "forces": "eV/angstrom"}}
    out["validation"] = validate(atoms, charge, multiplicity)
    if not out["validation"]["supported"]:
        out["status"] = "error"
        out["error"] = "; ".join(out["validation"]["problems"])
        return out
    try:
        m, calc = _load(model, device)
        a = atoms.copy()
        a.calc = calc
        res = {"total_energy": float(a.get_potential_energy())}
        if hasattr(m, "disp_model"):
            sp = calc.species_to_tensor(a.get_chemical_symbols()).to(device).unsqueeze(0)
            x = torch.tensor(a.get_positions(), dtype=torch.float32, device=device).unsqueeze(0)
            kw = {}
            if a.pbc.any():
                kw = {"cell": torch.tensor(np.array(a.cell), dtype=torch.float32, device=device),
                      "pbc": torch.tensor(a.pbc, dtype=torch.bool, device=device)}
            with torch.no_grad():
                e_disp = m.disp_model((sp, x), **kw)[1].item() * ase.units.Hartree
            res["dispersion_energy"] = e_disp
            res["electronic_energy"] = res["total_energy"] - e_disp
        else:
            res["dispersion_energy"] = 0.0
            res["electronic_energy"] = res["total_energy"]
        if forces:
            res["forces"] = a.get_forces().tolist()
        out["results"] = res
    except Exception as exc:  # report, do not crash an agent workflow
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def main(argv=None):
    import ase.io
    p = argparse.ArgumentParser(prog="torchanipbe0", description="ANIPBE0-2x(+MLXDM2) energies with JSON output")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("evaluate", help="energy, energy decomposition and forces")
    pv = sub.add_parser("validate", help="check that a structure is within the supported domain")
    sub.add_parser("capabilities", help="print supported chemistry, models and limitations")
    for q in (pe, pv):
        q.add_argument("--input", required=True, help="any ASE-readable structure (xyz, extxyz, pdb, ...)")
        q.add_argument("--charge", type=int, default=0)
        q.add_argument("--multiplicity", type=int, default=1)
    pe.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    pe.add_argument("--device", default="cpu")
    pe.add_argument("--no-forces", action="store_true")
    pe.add_argument("--output", help="write JSON here (default: stdout)")
    a = p.parse_args(argv)

    if a.cmd == "capabilities":
        print(json.dumps(capabilities(), indent=2))
        return 0
    atoms = ase.io.read(a.input)
    if a.cmd == "validate":
        r = validate(atoms, a.charge, a.multiplicity)
        print(json.dumps(r, indent=2))
        return 0 if r["supported"] else 2
    r = evaluate(atoms, a.model, a.device, not a.no_forces, a.charge, a.multiplicity)
    text = json.dumps(r, indent=2)
    if a.output:
        with open(a.output, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    if r["status"] == "success":
        return 0
    return 2 if not r["validation"]["supported"] else 1


if __name__ == "__main__":
    sys.exit(main())
