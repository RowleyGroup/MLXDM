# Instructions for AI coding agents

This repository (`torchanipbe0`, released as RowleyGroup/MLXDM) provides ANI-type machine-learned
interatomic potentials trained on dispersion-free PBE0/aug-cc-pVTZ data, combined with learned
(MLXDM2) or constant-coefficient (XDM-CC) XDM dispersion corrections. It is a fork of TorchANI.

To *use* the method, read `docs/applicability.md` and `skills/mlxdm2-energy/SKILL.md`. This
file is for agents that *modify* the code.

## Before changing code

1. Run the test suite and confirm it passes: `pytest` (from the repository root).
2. Read `docs/theory.md` before touching anything under `torchanipbe0/dispersion/`.
3. Check `torchanipbe0/models.py` for the real factory names. Several scripts in `tests/`
   (other than `test_*.py`) are old demos that call constructors that no longer exist.

## Scientific invariants (do not break)

- Composite energy is additive: `E(ANIPBE0-2x+MLXDM2) = E(ANIPBE0-2x) + E(MLXDM2)`.
  The electronic model must not absorb dispersion.
- Dispersion formula (see `docs/theory.md`): Becke-Johnson-damped C6/C8/C10 pair sum with
  `a1 = 0.4186`, `a2 = 2.6791` Angstrom (PBE0/aug-cc-pVTZ), smooth switch from 9.24 to 14 Angstrom.
- Polarizability: `alpha_i = alpha_free,i * V_eff,i / V_free,i`.
- Forces and stress come from autograd of the total energy. Keep every energy term
  differentiable with respect to coordinates and cell.
- Model weights and the per-element standardization constants (`best.param`: mean, SD) belong
  together. Never change one without the other, and record checkpoint hashes in
  `model_registry.json` when weights change. The regression test in `tests/test_physics.py` must be
  updated deliberately, never to make a failing test pass.
- Supported elements are H, C, N, O, S, F, Cl. Do not add elements without new training data.

## Units and conventions

| Quantity | torch modules | ASE calculator / `torchanipbe0.agent` |
|---|---|---|
| Energy | Hartree | eV |
| Length | Angstrom | Angstrom |
| Forces | Hartree/Angstrom | eV/Angstrom |
| XDM moments, volumes, polarizabilities | atomic units | atomic units |
| MD time (`torchanipbe0.md`) | fs | - |

- Species order inside the models is `['H', 'C', 'N', 'O', 'S', 'F', 'Cl']`; use
  `calc.species_to_tensor(symbols)` rather than hard-coding indices.
- Precision is float32. Energy comparisons below ~1e-3 eV are at the noise level.
- `ANIPBE0_2x()` is an 8-member committee; all energies are the committee mean.

## Known pitfalls

- **GPU with the ASE calculator:** `model.ase()` snapshots the device at construction. Moving the
  model is not enough:
  ```python
  model = torchanipbe0.models.ANIPBE0_2x_MLXDM_2x().to("cuda")
  calc = model.ase(); calc.device = torch.device("cuda")
  ```
  `torchanipbe0.agent.evaluate(..., device="cuda")` does this for you.
- **Periodic cells:** coordinates should be wrapped into the cell; `torchanipbe0.md` integrators
  that do not wrap will eventually lose neighbors.
- **Unsupported elements** raise a bare `KeyError` in the models; `torchanipbe0.agent.validate`
  reports them cleanly.
- **`torchanipbe0.md_graph` must stay synchronization-free.** Any data-dependent shape or host
  read in the step (`nonzero`, `.item()`, boolean indexing, `x[idx]` in autograd, `Tensor.prod`,
  `tensor.new_tensor(python_scalar)`) breaks CUDA-graph capture. After changing it, run one step
  under `torch.cuda.set_sync_debug_mode("error")`. See `docs/gpu_md.md`.
- **conda + MKL:** if a subprocess fails with an MKL threading-layer error, set
  `MKL_THREADING_LAYER=GNU`.

## Tests

```bash
pip install -e .[test]
pytest            # tests/test_*.py only (see pytest.ini); ~10 s on CPU, CUDA test skipped if absent
```

Passing tests show internal consistency (additivity, forces = -dE/dx, cutoff behaviour, regression
values). They do not establish accuracy against reference data; see `docs/validation.md`.
