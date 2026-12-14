# MLXDM: neural network potentials with learned XDM dispersion

`torchanipbe0` provides ANI-type machine-learned interatomic potentials trained on
dispersion-free PBE0/aug-cc-pVTZ energies and forces (**ANIPBE0-2x**), combined with an explicit
exchange-hole dipole moment (XDM) dispersion correction whose atomic C6/C8/C10 inputs are predicted
by neural networks (**MLXDM2**). The result approximates PBE0+XDM at machine-learning cost and
returns the dispersion energy as a separate term.

```yaml
supported_elements: [H, C, N, O, S, F, Cl]
supported_systems: {charge: 0, spin: closed-shell singlet, periodic: yes}
models: [anipbe0-2x+mlxdm2 (default), anipbe0-2x+xdm-cc, anipbe0-2x (electronic only)]
outputs: [total_energy, electronic_energy, dispersion_energy, forces, stress (periodic)]
units: {energy: eV, forces: eV/angstrom}   # torch modules use Hartree
precision: float32
hardware: [cpu, cuda]
accuracy: DES370K interaction energies, MAE 0.67 kcal/mol vs CCSD(T)/CBS
not_for: [other elements, charged or open-shell species, bond breaking, equilibrium liquid densities]
```

Full machine-readable description: [`torchanipbe0/capabilities.json`](torchanipbe0/capabilities.json).
When to use it and when not to: [`docs/applicability.md`](docs/applicability.md).

## Install

```bash
pip install git+https://github.com/RowleyGroup/MLXDM      # or: git clone ...; pip install -e .[test]
```

Requires Python >= 3.8, PyTorch, ASE, h5py. Model weights are bundled; nothing is downloaded.

## Quick start

Python, with ASE:

```python
import ase.build, torchanipbe0
atoms = ase.build.molecule("CH3SCH3")
atoms.calc = torchanipbe0.models.ANIPBE0_2x_MLXDM_2x().ase()
print(atoms.get_potential_energy(), atoms.get_forces())        # eV, eV/Angstrom
```

Python, structured output with the energy decomposition and input validation:

```python
from torchanipbe0.agent import evaluate
r = evaluate(atoms, model="anipbe0-2x+mlxdm2", device="cpu")
r["status"], r["results"]["dispersion_energy"], r["results"]["electronic_energy"]
```

Command line (JSON output; exit code 0 success, 2 unsupported input, 1 runtime error):

```bash
torchanipbe0 validate --input mol.xyz
torchanipbe0 evaluate --input mol.xyz --output result.json --device cuda
torchanipbe0 capabilities
```

GPU with the ASE calculator: move the model **and** set the calculator device.

```python
model = torchanipbe0.models.ANIPBE0_2x_MLXDM_2x().to("cuda")
calc = model.ase(); calc.device = torch.device("cuda")
```

XDM(Z) damping (one parameter, same predicted C6/C8/C10; see [docs/theory.md](docs/theory.md)):
`torchanipbe0.models.ANIPBE0_2x_MLXDM_2x(damping="z")`. The default is Becke-Johnson (`"bj"`).

More: [`examples/`](examples/): single point, dimer interaction energy with its decomposition,
geometry optimization, and GPU-resident Langevin MD (`torchanipbe0.md`). For ANIPBE0-2x on
clusters up to ~1000 atoms, `torchanipbe0.md_graph` (`GraphLangevin`, `GraphFIRE`) is 1.4-4x
faster on a GPU; see [docs/gpu_md.md](docs/gpu_md.md).

## Verify the installation

```bash
pytest          # 24 tests, a few minutes on CPU: additivity, forces vs finite differences, cutoff,
                # periodic consistency, regression values, CLI and JSON schema, CPU/GPU agreement
python examples/dimer_interaction.py     # S22 water dimer: total interaction energy -4.99 kcal/mol
```

## Documentation

| File | Content |
|---|---|
| [docs/applicability.md](docs/applicability.md) | Supported chemistry, when (not) to use, choosing a model |
| [docs/theory.md](docs/theory.md) | Equations, cutoffs, units, network sizes |
| [docs/validation.md](docs/validation.md) | Benchmark results (DES370K, GDB, MD, densities, timing) |
| [docs/gpu_md.md](docs/gpu_md.md) | GPU MD and optimization routines, and which to use at which system size |
| [skills/mlxdm2-energy/SKILL.md](skills/mlxdm2-energy/SKILL.md) | Procedure for AI agents using the method |
| [AGENTS.md](AGENTS.md) | Invariants and pitfalls for agents modifying the code |
| [model_registry.json](model_registry.json) | Shipped checkpoints with sha256 hashes |
| [llms.txt](llms.txt) | Index for LLMs |

## Earlier models

The original four-element (H, C, N, O) models from the 2023 paper remain available:
`ANIPBE0_MLXDM`, `ANIPBE0_XDM_CC`, `ANI1x_MLXDM`, `ANI1ccx_MLXDM` in `torchanipbe0.models`.

## Citation

Tu, Rezajooei, Johnson, Rowley, *A neural network potential with rigorous treatment of long-range
dispersion*, Digital Discovery 2, 718 (2023), doi:10.1039/D2DD00150K. Software: doi:10.5281/zenodo.23269917.
See [CITATION.cff](CITATION.cff).

## License

MIT. Based on [TorchANI](https://github.com/aiqm/torchani) (MIT).
