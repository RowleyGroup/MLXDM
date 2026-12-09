# GPU molecular dynamics and geometry optimization

torchanipbe0 has three ways to run MD or optimize a geometry. All give the same energies
and forces; they differ in how much time is spent outside the model.

| Route | Module | Models | PBC | Best for |
|---|---|---|---|---|
| ASE calculator + `ase.md` / `ase.optimize` | `model.ase()` | all | yes | CPU runs, ASE workflows, small jobs where speed does not matter |
| GPU-resident integrators | `torchanipbe0.md` (`VelocityVerlet`, `Langevin`, `optimize_geometry`) | all | yes | GPU runs above ~1500 atoms; anything with MLXDM2 dispersion or a periodic cell |
| Static-shape, CUDA-graph routines | `torchanipbe0.md_graph` (`GraphLangevin`, `GraphFIRE`) | ANI ensembles (`ANIPBE0_2x`) only | no | GPU runs of clusters/molecules up to ~1000 atoms |

## Why small systems are slow on the GPU

`torchanipbe0.md` keeps coordinates, velocities and forces on the GPU, so nothing is copied
to the host each step. The model itself, however, is not synchronization-free: the AEV
neighbour search (`nonzero`, `unique_consecutive`, `counts.max().item()`), the per-element
network dispatch (`mask.nonzero`) and the backward pass of `Tensor.prod` all produce tensors
whose size depends on the data, so the host must wait for the GPU before it can queue the
next operation. Each step is several hundred small kernels issued one at a time from Python,
interleaved with these waits. For a few hundred atoms the kernels finish faster than they can
be launched, and the step time is set by launch and synchronization latency, not by
arithmetic: under the profiler the GPU is busy only 26% of a `md.Langevin` step for 300 atoms
(36% for 900, 69% for 3000; RTX 4070). The time per step is therefore nearly constant up to a
few thousand atoms and only grows with system size once the GPU is saturated.

## `torchanipbe0.md_graph`

Every tensor in the step has a fixed shape, so the step needs no host synchronization and
can be recorded once as a CUDA graph and replayed:

* neighbours are per-atom tables of the `k_radial` nearest atoms (`torch.topk` on the full
  distance matrix), recomputed on the GPU every step; entries beyond the cutoffs are masked,
  so the AEV is exact;
* atoms are grouped by element once, and the 8 ensemble members are evaluated together with
  batched matrix products;
* the angular term is written without `Tensor.prod`;
* `block` steps (default 20) are captured as one graph. `GraphLangevin.run` reads nothing back
  until it returns; `GraphFIRE.run` reads the convergence flag once per block.

If any atom has more neighbours within a cutoff than its table holds, `run` raises
`RuntimeError` ("overflow") instead of returning wrong forces. The default table widths are
the largest neighbour counts in the starting geometry plus `margin` (12) columns; increase
`margin` for systems that compress or aggregate during the run.

```python
import torch, torchanipbe0
from torchanipbe0.md_graph import GraphLangevin, GraphFIRE

model = torchanipbe0.models.ANIPBE0_2x(periodic_table_index=False).to("cuda")
species = model.species_to_tensor(symbols).unsqueeze(0).to("cuda")
x = torch.tensor(positions, dtype=torch.float32, device="cuda")      # Angstrom

opt = GraphFIRE(model, species, x)                  # same algorithm/defaults as ase.optimize.FIRE
x, converged = opt.run(fmax=0.05, steps=1000)        # fmax in eV/Angstrom
e = opt.potential_energy()                           # Hartree

md = GraphLangevin(model, species, x, velocities, masses,   # Angstrom/fs, AMU
                   timestep=1.0, temperature=298.15, friction=0.002)   # fs, K, 1/fs
md.run(10000)                                        # rounded up to a multiple of block
```

`GraphLangevin` uses the BAOAB integrator of `torchanipbe0.md.Langevin` with the same
arguments. `GraphFIRE` reproduces `ase.optimize.FIRE` step for step (positions agree to
~1e-6 Angstrom after 20 steps; over hundreds of steps float32 round-off can lead a floppy
cluster to a different, nearly degenerate minimum). Both run eagerly with `use_graph=False`,
e.g. on CPU, where they bring no speed-up.

### Which sizes

Water clusters, ANIPBE0-2x, 298 K, 1 fs, RTX 4070 (`tests/benchmark_md_graph.py`,
`tests/benchmark_fire_graph.py`), ms per MD step:

| Atoms | `md.Langevin` | `GraphLangevin` | Speed-up |
|---|---|---|---|
| 300 | 5.9 | 1.5 | 3.9x |
| 900 | 6.4 | 4.5 | 1.4x |
| 3000 | 11.8 | 16.8 | 0.7x |

FIRE to 0.05 eV/Angstrom: 300 atoms 1.2 s vs 3.4 s with `ase.optimize.FIRE` + `model.ase()`
on the same GPU; equal at 900 atoms.

Use `md_graph` for molecules and clusters up to about 1000 atoms, `torchanipbe0.md` above
about 1500 atoms. The static tables pad every atom to the same number of neighbours and
angular pairs (about 350 angular pairs per atom where about 100 are inside the cutoff for
liquid water), which costs little while the GPU is idle but dominates once it is busy. The
neighbour search also forms the full N x N distance matrix each step (4N^2 bytes; 0.4 GB at
10,000 atoms). The crossover will differ on other GPUs.

Not supported: MLXDM2 dispersion (`ANIPBE0_2x_MLXDM_2x`), periodic cells, batches of
several systems, single (non-ensemble) models.
