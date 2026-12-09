"""Check and time torchanipbe0.md_graph.GraphLangevin against torchanipbe0.md.Langevin.

Water clusters of 100/300/1000 molecules cut from tests/water_ball_01000.xyz
(the waters nearest the centre). For each size:
  1. energy and forces of StaticANI vs. ANIPBE0_2x on the starting geometry;
  2. ms/step for md.Langevin, GraphLangevin eager, GraphLangevin + CUDA graph
     (same BAOAB integrator, 298.15 K, 1 fs, friction 0.002/fs), after warm-up;
  3. after the timed graph run: energy/forces vs. ANIPBE0_2x at the final
     geometry, kinetic temperature and neighbour-table widths.
'graph/4' = graph with neighbour tables rebuilt every 4 steps (0.8 A skin).

    PYTHONPATH=. python tests/benchmark_md_graph.py [--sizes 100 300 1000] [--steps 2000]
"""
import argparse
import time

import ase.io
import numpy as np
import torch

import torchanipbe0
from torchanipbe0 import units
from torchanipbe0.md import Langevin
from torchanipbe0.md_graph import GraphLangevin, StaticANI

p = argparse.ArgumentParser()
p.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 1000])
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--device", default="cuda")
a = p.parse_args()
dev = torch.device(a.device)
T, DT, GAMMA = 298.15, 1.0, 0.002

model = torchanipbe0.models.ANIPBE0_2x(periodic_table_index=False).to(dev)
ball = ase.io.read("tests/water_ball_01000.xyz")
sym = np.array(ball.get_chemical_symbols())
assert all(sym[0::3] == "O") and all(sym[1::3] == "H") and all(sym[2::3] == "H")
pos = ball.get_positions()
order = np.argsort(np.linalg.norm(pos[0::3] - pos[0::3].mean(0), axis=1))


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def reference(species, x):
    xr = x.detach().clone().requires_grad_(True)
    e = model((species, xr)).energies
    f = -torch.autograd.grad(e.sum(), xr)[0]
    return e.double().item(), f[0]


def timed(dyn, n):
    dyn.run(50)                                  # warm-up (and graph capture)
    sync()
    t0 = time.perf_counter()
    dyn.run(n)
    sync()
    return (time.perf_counter() - t0) / n * 1e3


print(f"device: {torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu'}, torch {torch.__version__}")
print(f"{'atoms':>6} {'|dE| (Ha)':>10} {'max|dF| (Ha/A)':>15} {'md.Langevin':>12} {'eager':>8} {'graph':>8} "
      f"{'speed-up':>9} {'graph/4':>8}  final |dE|, max|dF|, T(K), k_r, k_a")
for nw in a.sizes:
    idx = np.sort(np.concatenate([3 * order[:nw], 3 * order[:nw] + 1, 3 * order[:nw] + 2]))
    species = model.species_to_tensor(list(sym[idx])).unsqueeze(0).to(dev)
    x = torch.tensor(pos[idx], dtype=torch.float32, device=dev).unsqueeze(0)
    masses = torch.tensor(ball.get_masses()[idx], dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev).manual_seed(0)
    kT = units.BOLTZMANN_CONSTANT * T
    v = (torch.sqrt(kT / masses).view(1, -1, 1) / units.HARTREE_ANGSTROM_AMU_TIME_TO_FS
         * torch.randn(x.shape, device=dev, generator=g))

    # 1. static energy/forces vs reference
    e_ref, f_ref = reference(species, x)
    gl = GraphLangevin(model, species, x, v, masses, DT, T, GAMMA, use_graph=False)
    de = abs(gl.potential_energy().item() - e_ref)
    df = (-gl.acc * gl.m / gl._accel_factor - (-f_ref)).abs().max().item()

    # 2. timings
    t_ref = timed(Langevin(model, species, x, v, masses, timestep=DT, temperature=T, friction=GAMMA), a.steps)
    t_eager = timed(GraphLangevin(model, species, x, v, masses, DT, T, GAMMA, use_graph=False), a.steps)
    gg = GraphLangevin(model, species, x, v, masses, DT, T, GAMMA, use_graph=True)
    t_graph = timed(gg, a.steps)
    t_graph4 = timed(GraphLangevin(model, species, x, v, masses, DT, T, GAMMA, rebuild_every=4, use_graph=True), a.steps)

    # 3. state after the graph run
    e_ref2, f_ref2 = reference(species, gg.x.unsqueeze(0))
    de2 = abs(gg.potential_energy().item() - e_ref2)
    df2 = (gg.acc * gg.m / gg._accel_factor - f_ref2).abs().max().item()
    tk = 2 * gg.kinetic_energy().item() / (3 * x.shape[1] * units.BOLTZMANN_CONSTANT)
    print(f"{x.shape[1]:6d} {de:10.2e} {df:15.2e} {t_ref:12.2f} {t_eager:8.2f} {t_graph:8.2f} {t_ref / t_graph:8.1f}x"
          f" {t_graph4:8.2f}  {de2:.1e}, {df2:.1e}, {tk:.0f}, {gg.pot.kr}, {gg.pot.ka}")
