# Validation summary

Numbers from the MLXDM2/MACEXDM manuscript (in preparation). Reference data are available from
Zenodo, doi:10.5281/zenodo.23351862. All energies in kcal/mol.

## Interaction energies, DES370K (261,458 configurations, 2,046 dimers) vs CCSD(T)/CBS

| Method | MAE [95% CI, resampling dimers] |
|---|---|
| PBE0/aug-cc-pVTZ+XDM (training reference) | 0.20 [0.19, 0.21] |
| ANIPBE0-2x (electronic only) | 1.11 [1.05, 1.19] |
| ANIPBE0-2x+XDM-CC | 0.67 [0.62, 0.72] |
| ANIPBE0-2x+D3(BJ) | 0.64 [0.60, 0.69] |
| ANIPBE0-2x+MLXDM2 | 0.67 [0.63, 0.72] |

Error components on DES370K: ANIPBE0-2x electronic vs PBE0, MAE 0.65; MLXDM2 dispersion vs XDM, MAE 0.02.

## Transferability vs PBE0/aug-cc-pVTZ+XDM (molecules not in the training set)

| Test set | ANIPBE0-2x+MLXDM2 MAE | MLXDM2 dispersion term |
|---|---|---|
| 252 GDB-derived bimolecular complexes | 3.02 | max error 0.31 |
| 987 GDB atomization energies | 3.25 | MAE 0.08 |

None of the 987 molecules and none of the 252 complexes occur in the training set (bond-graph
isomorphism); 92 of the 351 monomers do.

## Molecular dynamics

| Test | Result |
|---|---|
| NVE, water hexamer, 2.5 ps, 0.5 fs | total-energy change < 1 meV |
| 10 ps Langevin, 100 drug-like ChEMBL molecules | 100/100 keep connectivity |
| NPT densities (kg m^-3) vs experiment | CH3SCH3 978 vs 846; CH3SSCH3 1094 vs 1046; CCl4 1993 vs 1630; CF4 1038 vs 1260 |
| Same, ANIPBE0-2x without dispersion | CH3SCH3, CH3SSCH3, CCl4 vaporize; CF4 802 |
| Liquid structure at experimental density | X-ray/neutron S(q) and G(r) reproduced about as well as GAFF |

## Cost (single NVIDIA H100, Langevin MD, water clusters)

| Atoms | ANIPBE0-2x | ANIPBE0-2x+MLXDM2 |
|---|---|---|
| 3,000 | 6.7 ms/step | 22.4 ms/step |
| maximum tested | 30,000 | 5,700 |

## What the automated tests check

`pytest` checks additivity of the energy terms, forces against finite differences, the dispersion
cutoff, periodic vs gas-phase consistency, a regression value for the S22 water dimer, CPU/GPU
agreement, and the agent interface. It does not re-run the benchmarks above.
