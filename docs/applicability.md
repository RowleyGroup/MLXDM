# Applicability: when to use ANIPBE0-2x+MLXDM2

## Supported

| Property | Status |
|---|---|
| Elements | H, C, N, O, S, F, Cl |
| Charge / spin | Neutral, closed-shell singlet only |
| Systems | Molecules, dimers, clusters, periodic molecular liquids |
| Outputs | Energy, forces, stress (periodic), electronic/dispersion decomposition |
| Reference method | PBE0/aug-cc-pVTZ + XDM |
| Hardware | CPU; CUDA GPUs (tested on NVIDIA H100 and RTX 4070) |
| Largest system tested | 5,700 atoms (water cluster, H100, 80 GB) for ANIPBE0-2x+MLXDM2; 30,000 atoms for ANIPBE0-2x |

## Use it when

- You need an inexpensive potential for neutral organic molecules containing H, C, N, O, S, F, Cl
  where intermolecular dispersion matters: dimers, clusters, molecular liquids.
- You want the dispersion energy as a separate, physically defined term (XDM) that can be inspected
  or replaced.
- You want to separate errors of the short-range electronic model from errors of the dispersion
  model (`torchanipbe0.agent.evaluate` returns both).
- You need many MD steps: ANIPBE0-2x+MLXDM2 runs at 22 ms per step for 3,000 atoms on one H100.

## Do not use it when

- The system contains other elements, is charged, is open-shell, or involves bond breaking,
  transition states or very short non-bonded contacts (no short-range repulsive correction).
- You need equilibrium densities of molecular liquids: errors were 5-22% for four liquids
  (CH3SCH3 +16%, CH3SSCH3 +5%, CCl4 +22%, CF4 -18%). Structure at a fixed, known density is much better.
- You need better than ~1 kcal/mol interaction energies for molecules unlike the training data:
  on 252 GDB-derived complexes the MAE against PBE0+XDM is 3.0 kcal/mol, almost entirely from the
  short-range electronic model.

## Choosing between options

| Option | Use when |
|---|---|
| `anipbe0-2x+mlxdm2` | Default. Environment-dependent dispersion. |
| `anipbe0-2x+xdm-cc` | Same aggregate accuracy on DES370K (MAE 0.67 kcal/mol); no dispersion networks. |
| `anipbe0-2x` | Electronic energy only. Not for anything where dispersion matters: without it, CH3SCH3, CH3SSCH3 and CCl4 vaporize in NPT MD. |
| ANIPBE0-2x + D3(BJ) (external) | Aggregate DES370K MAE 0.64 kcal/mol; on a common PBE0 baseline D3(BJ) is less accurate than XDM for S-containing and strongly bound dimers, more accurate for Cl and F. |

## Interpreting results

- The dispersion energy is one additive contribution to the total energy, not an interaction energy.
  For an interaction energy, evaluate the complex and each monomer (`examples/dimer_interaction.py`).
- An accurate dispersion term does not imply an accurate total energy: the electronic model
  dominates the error on every benchmark.
- Energies are float32 committee means; differences below ~1e-3 eV are noise.
