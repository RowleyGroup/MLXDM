# Theory and implementation

## Energy

E(r) = E_elec(r) + E_disp(r)

- `E_elec`: ANIPBE0-2x, an ANI-2x-architecture network (AEV radial cutoff 5.1 Angstrom, angular
  3.5 Angstrom; 1008-dimensional AEV) trained on dispersion-free PBE0/aug-cc-pVTZ energies and
  forces of the ANI-2x configurations plus active-learning dimers (5.21 M structures). Deployed as an
  8-member committee; the mean is returned.
- `E_disp`: XDM dispersion with atomic quantities predicted by MLXDM2 or fixed (XDM-CC).

## XDM dispersion

For each atom, MLXDM2 predicts the exchange-hole multipole moments <M1^2>, <M2^2>, <M3^2> and the
effective (Hirshfeld) volume V_eff, each as a per-element z-score (mean and SD in
`torchanipbe0/resources/dispersion_2x/*/best.param`). Then

    alpha_i  = alpha_free,i * V_eff,i / V_free,i
    C6_ij    = alpha_i alpha_j M1_i M1_j / (M1_i alpha_j + M1_j alpha_i)
    C8_ij    = 3/2 alpha_i alpha_j (M1_i M2_j + M2_i M1_j) / (M1_i alpha_j + M1_j alpha_i)
    C10_ij   = alpha_i alpha_j (2 M1_i M3_j + 2 M3_i M1_j + 21/5 M2_i M2_j) / (M1_i alpha_j + M1_j alpha_i)
    R_crit   = [ (C8/C6)^(1/2) + (C10/C6)^(1/4) + (C10/C8)^(1/2) ] / 3
    R_vdW    = a1 R_crit + a2,   a1 = 0.4186,  a2 = 2.6791 Angstrom
    E_disp   = - sum_{i<j} S(R_ij) sum_{n=6,8,10} C_n,ij / (R_ij^n + R_vdW,ij^n)

with the switching function (R_o = 9.24, R_c = 14 Angstrom, applied in all calculations)

    S = 1                                                    R < R_o
    S = (R_c^2 - R^2)^2 (R_c^2 + 2R^2 - 3R_o^2) / (R_c^2 - R_o^2)^3   R_o <= R <= R_c
    S = 0                                                    R > R_c

XDM(Z) damping (`damping='z'` in `MLXDM_2x`, `MLXDM_2x_cutoff`, `XDM_2x_CC` and their
`ANIPBE0_2x_*` combinations) keeps the same C6, C8, C10 and replaces R_vdW,ij^n by a term built
from the coefficient and the atomic numbers, as in postg (`wfnmod.f90`, `edisp`):

    E_disp   = - sum_{i<j} S(R_ij) sum_{n=6,8,10} C_n,ij / (R_ij^n + C_n,ij z_damp / (Z_i + Z_j))

in atomic units, with the single parameter z_damp = 189594 (PBE0/aug-cc-pVTZ, postg `xdm.param`).
The default is `damping='bj'`.

All pairs, including pairs within a molecule, are summed. Periodic cells include all images within
R_c. Moments, volumes and polarizabilities are in atomic units; the energy is converted to Hartree
(torch) or eV (ASE).

## Networks

MLXDM2 uses one feed-forward network per element and per quantity (28 networks), each mapping the
AEV through three CELU(0.1) hidden layers to one output: 1008-160-128-96-1 (H), 1008-144-112-96-1
(C), 1008-128-112-96-1 (N, O, S, F, Cl). ANIPBE0-2x uses the ANI-2x per-element widths.
XDM-CC replaces the predictions by the per-element training-set means.

## References

- MLXDM: Tu, Rezajooei, Johnson, Rowley, Digital Discovery 2, 718 (2023), doi:10.1039/D2DD00150K
- XDM: Becke and Johnson, J. Chem. Phys. 127, 154108 (2007); Johnson, in Non-Covalent Interactions
  in Quantum Chemistry and Physics (Elsevier, 2017)
