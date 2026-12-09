---
name: mlxdm2-energy
description: Compute energies, forces and the electronic/dispersion energy split for neutral H/C/N/O/S/F/Cl molecules, dimers and molecular liquids with ANIPBE0-2x+MLXDM2 (PBE0+XDM-quality, ML speed). Use for intermolecular interaction energies, geometry optimization and MD of dispersion-bound organic systems.
---

# MLXDM2: dispersion-corrected ML energies

## When to use
- Neutral, closed-shell systems containing only H, C, N, O, S, F, Cl.
- Dispersion matters (dimers, clusters, molecular liquids) and PBE0+XDM-level physics is wanted at
  ML cost.
- You need the dispersion contribution separately from the electronic energy.

Do not use it for other elements, charged or open-shell species, bond breaking, or equilibrium
liquid densities (errors 5-22%). See `docs/applicability.md`.

## Procedure
1. Install: `pip install git+https://github.com/RowleyGroup/MLXDM` (weights are bundled).
2. Check the structure: `torchanipbe0 validate --input mol.xyz` (exit code 0 = supported, 2 = not).
3. Evaluate: `torchanipbe0 evaluate --input mol.xyz --output result.json [--device cuda]`
   or in Python: `from torchanipbe0.agent import evaluate; r = evaluate(atoms)`.
4. Read `results.total_energy`, `results.electronic_energy`, `results.dispersion_energy` (eV) and
   `results.forces` (eV/Angstrom). Check `status == "success"` first.
5. For an interaction energy, evaluate the complex and each monomer and subtract
   (`examples/dimer_interaction.py`).
6. For optimization or MD use the ASE calculator (`examples/ase_optimization.py`) or the
   GPU-resident integrators (`examples/gpu_langevin_md.py`).

## Interpretation
- `dispersion_energy` is one additive term of the total energy, not an interaction energy.
- Expected accuracy: interaction energies 0.67 kcal/mol MAE vs CCSD(T)/CBS on DES370K; about
  3 kcal/mol vs PBE0+XDM for larger molecules unlike the training set. The error comes mainly from
  the electronic model; the dispersion term itself is accurate to ~0.02 kcal/mol on DES370K.
- Values are float32 means of an 8-model committee; differences below ~1e-3 eV are noise.

## Verify the installation
`pytest` from the repository root (13 tests, ~10 s), or check that
`examples/dimer_interaction.py` prints a total interaction energy of -4.99 kcal/mol.
