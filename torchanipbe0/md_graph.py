# -*- coding: utf-8 -*-
"""Synchronization-free BAOAB Langevin MD and FIRE optimization for ANI ensembles, replayed as a CUDA graph.

Alternative to :class:`torchanipbe0.md.Langevin`. That integrator keeps all
state on the GPU, but every force call goes through the general
``AEVComputer``/``ANIModel`` path, whose neighbour search (``nonzero``,
``unique_consecutive``, ``counts.max().item()``) and per-species network
dispatch (``mask.nonzero``) have data-dependent shapes. Each of these makes
the host wait for the GPU, several times per step, so for small systems the
step time is set by launch latency rather than by arithmetic.

Here every tensor in the step has a fixed shape:

* Neighbours are kept as per-atom tables of the ``k_radial`` nearest atoms
  (from ``torch.topk`` on the full distance matrix; the first ``k_angular``
  columns serve the angular terms). Entries beyond the true cutoffs are
  masked, so the AEV equals the reference one provided no atom has more than
  ``k_radial`` neighbours within ``Rcr + skin`` (``k_angular`` within
  ``Rca + skin``). The tables are recomputed every ``rebuild_every`` steps
  inside the step sequence itself; with ``rebuild_every = 1`` (default) and
  ``skin = 0`` the lists are exact at every step.
* Atoms are grouped by species once (species do not change), and the
  ensemble members are evaluated together with batched matrix products.
* ``block`` steps (forces by autograd) are captured as one CUDA graph and
  replayed; nothing is read back to the host during ``run``.

Overflow of a neighbour table, and (when ``rebuild_every > 1``) any atom
moving more than ``skin / 2`` between rebuilds, are recorded on the GPU and
checked once at the end of ``run``, which raises if either occurred.

Non-periodic systems only. Units as in :mod:`torchanipbe0.md` (Angstrom,
fs, AMU, Hartree).
"""
import math
from typing import Optional

import torch
from torch import Tensor

from . import units
from .aev import cutoff_cosine, radial_terms


def _angular_terms(Rca: float, ShfZ: Tensor, EtaA: Tensor, Zeta: Tensor, ShfA: Tensor,
                   v1: Tensor, v2: Tensor) -> Tensor:
    """aev.angular_terms for vectors v1, v2 (T, 3) from the central atom, written
    without Tensor.prod, whose backward reads a zero-check back to the host."""
    d1, d2 = v1.norm(2, -1), v2.norm(2, -1)
    cos_angles = (v1 * v2).sum(-1) / torch.clamp(d1 * d2, min=1e-10)
    angles = torch.acos(0.95 * cos_angles).view(-1, 1, 1, 1, 1)
    fc = (cutoff_cosine(d1, Rca) * cutoff_cosine(d2, Rca)).view(-1, 1, 1, 1, 1)
    factor1 = ((1 + torch.cos(angles - ShfZ)) / 2) ** Zeta
    factor2 = torch.exp(-EtaA * (((d1 + d2) / 2).view(-1, 1, 1, 1, 1) - ShfA) ** 2)
    return (2 * factor1 * factor2 * fc).flatten(start_dim=1)


class _StackedNet(torch.nn.Module):
    """The ensemble members' networks for one species, evaluated together."""

    def __init__(self, members):
        super().__init__()
        self.layers = []
        for k, layer in enumerate(members[0]):
            if isinstance(layer, torch.nn.Linear):
                w = torch.stack([m[k].weight.detach() for m in members]).transpose(1, 2).contiguous()
                b = torch.stack([m[k].bias.detach() for m in members]).unsqueeze(1)
                self.register_buffer(f"w{k}", w)
                self.register_buffer(f"b{k}", b)
                self.layers.append(("linear", k))
            else:
                assert all(type(m[k]) is type(layer) and repr(m[k]) == repr(layer) for m in members)
                self.layers.append(("act", layer))
        self.n_members = len(members)

    def forward(self, x: Tensor) -> Tensor:
        """(n, aev) -> (n,) ensemble-mean atomic energies."""
        h = x.unsqueeze(0).expand(self.n_members, -1, -1)
        for kind, k in self.layers:
            h = torch.baddbmm(getattr(self, f"b{k}"), h, getattr(self, f"w{k}")) if kind == "linear" else k(h)
        return h.mean(0).squeeze(-1)


class StaticANI(torch.nn.Module):
    """Energy of one fixed-composition, non-periodic system from a
    BuiltinEnsemble (e.g. ``ANIPBE0_2x(periodic_table_index=False)``) with
    static shapes. Reproduces ``model((species, x)).energies`` without the
    self-atomic energies (``sae``)."""

    def __init__(self, model, species: Tensor, k_radial: int, k_angular: int):
        super().__init__()
        aev = model.aev_computer
        self.Rcr, self.Rca = aev.Rcr, aev.Rca
        self.consts = (aev.EtaR, aev.ShfR, aev.ShfZ, aev.EtaA, aev.Zeta, aev.ShfA)
        self.ns = aev.num_species
        self.rsub, self.asub = aev.radial_sublength, aev.angular_sublength
        self.npairs = aev.angular_length // aev.angular_sublength
        species = species.flatten()
        dev = species.device
        self.species, self.n = species, species.numel()
        self.kr, self.ka = min(k_radial, self.n - 1), min(k_angular, k_radial, self.n - 1)
        self.sae = float(model.energy_shifter.self_energies.to(dev)[species].sum())
        self.center_r = torch.arange(self.n, device=dev).repeat_interleave(self.kr)
        p, q = torch.triu_indices(self.ka, self.ka, 1, device=dev)
        self.col_p, self.col_q = p, q
        self.center_a = torch.arange(self.n, device=dev).repeat_interleave(p.numel())
        self.triu = aev.triu_index.to(dev)
        members = list(model.neural_networks)
        self.groups = []
        for s in range(self.ns):
            idx = (species == s).nonzero().flatten()
            if idx.numel():
                self.groups.append((idx, _StackedNet([list(m.values())[s] for m in members]).to(dev)))

    def neighbors(self, x: Tensor, skin: float):
        """(nbr (n, kr), valid_r (n, kr), valid_a (n, ka), overflow count)."""
        d = torch.cdist(x, x)
        d.fill_diagonal_(float("inf"))
        dist, nbr = torch.topk(d, self.kr, dim=1, largest=False)      # sorted ascending
        valid_r = dist <= self.Rcr + skin
        valid_a = dist[:, :self.ka] <= self.Rca + skin
        over = ((d <= self.Rcr + skin).sum(1) > self.kr).sum() + ((d <= self.Rca + skin).sum(1) > self.ka).sum()
        return nbr, valid_r, valid_a, over

    def energy(self, x: Tensor, nbr: Tensor, valid_r: Tensor, valid_a: Tensor) -> Tensor:
        EtaR, ShfR, ShfZ, EtaA, Zeta, ShfA = self.consts
        n, s = self.n, self.species
        flat = nbr.reshape(-1)
        vec = (x.index_select(0, flat) - x.index_select(0, self.center_r)).view(n, self.kr, 3)
        # radial: each center sums over its own neighbours (every pair seen from both ends)
        d = vec.norm(2, -1)
        w = (valid_r & (d <= self.Rcr)).to(x.dtype)
        rt = radial_terms(self.Rcr, EtaR, ShfR, d.reshape(-1)) * w.reshape(-1, 1)
        rad = rt.new_zeros((n * self.ns, self.rsub))
        rad.index_add_(0, self.center_r * self.ns + s.index_select(0, flat), rt)
        # angular: unordered neighbour pairs (p < q) among the k_angular nearest
        va = vec[:, :self.ka]
        v1 = va[:, self.col_p].reshape(-1, 3)
        v2 = va[:, self.col_q].reshape(-1, 3)
        da = d[:, :self.ka]
        wa = valid_a & (da <= self.Rca)
        w = (wa[:, self.col_p] & wa[:, self.col_q]).to(x.dtype).reshape(-1, 1)
        at = _angular_terms(self.Rca, ShfZ, EtaA, Zeta, ShfA, v1, v2) * w
        nb = nbr[:, :self.ka]
        sj = s.index_select(0, nb[:, self.col_p].reshape(-1))
        sk = s.index_select(0, nb[:, self.col_q].reshape(-1))
        ang = at.new_zeros((n * self.npairs, self.asub))
        ang.index_add_(0, self.center_a * self.npairs + self.triu[sj, sk], at)
        aev = torch.cat([rad.view(n, -1), ang.view(n, -1)], -1)
        e = x.new_zeros(())
        for idx, net in self.groups:
            e = e + net(aev.index_select(0, idx)).sum()
        return e


class GraphLangevin:
    """BAOAB Langevin NVT, same integrator and arguments as
    :class:`torchanipbe0.md.Langevin`, with static-shape forces replayed as a
    CUDA graph. ``model`` must be an ANI ensemble such as
    ``ANIPBE0_2x(periodic_table_index=False)``; non-periodic only.

    Extra arguments:
        rebuild_every: steps between neighbour-table updates (1 = every step).
        skin: Verlet skin (Angstrom); must exceed twice the largest
            displacement over ``rebuild_every`` steps. 0 for rebuild_every=1.
        k_radial, k_angular: neighbour-table widths; default = largest count
            within Rcr + skin (Rca + skin) in the starting geometry + margin.
        margin: extra table columns added to the default widths.
        block: steps per captured CUDA graph (multiple of rebuild_every).
        use_graph: False runs the same static step eagerly.
    """

    def __init__(self, model, species: Tensor, coordinates: Tensor, velocities: Tensor,
                 masses: Tensor, timestep: float, temperature: float, friction: float,
                 rebuild_every: int = 1, skin: Optional[float] = None,
                 k_radial: Optional[int] = None, k_angular: Optional[int] = None, margin: int = 12,
                 block: int = 20, use_graph: Optional[bool] = None):
        dev = coordinates.device
        self.use_graph = (dev.type == "cuda") if use_graph is None else use_graph
        self.rebuild_every = rebuild_every
        self.skin = (0.0 if rebuild_every == 1 else 0.2 * rebuild_every) if skin is None else skin
        self.block = -(-block // rebuild_every) * rebuild_every
        self.dt = timestep
        self.x = coordinates.detach().reshape(-1, 3).clone()
        self.v = velocities.detach().reshape(-1, 3).clone().to(self.x.dtype)
        aev = model.aev_computer
        if k_radial is None or k_angular is None:
            d = torch.cdist(self.x, self.x)
            d.fill_diagonal_(float("inf"))
            k_radial = k_radial or int((d <= aev.Rcr + self.skin).sum(1).max()) + margin
            k_angular = k_angular or int((d <= aev.Rca + self.skin).sum(1).max()) + margin
        self.pot = StaticANI(model, species, k_radial, k_angular)
        self.m = torch.as_tensor(masses, device=dev, dtype=self.x.dtype).reshape(-1, 1)
        self._accel_factor = 1.0 / units.HARTREE_ANGSTROM_AMU_TIME_TO_FS ** 2
        kT = units.BOLTZMANN_CONSTANT * temperature
        self._sigma = torch.sqrt(kT / self.m) / units.HARTREE_ANGSTROM_AMU_TIME_TO_FS
        self._c1 = math.exp(-friction * timestep)
        self._c2 = math.sqrt(1.0 - self._c1 ** 2)
        self.energy_buf = self.x.new_zeros(())
        self.overflow = torch.zeros((), dtype=torch.long, device=dev)
        self.maxdisp = self.x.new_zeros(())
        self.x_ref = self.x.clone()
        self.graph = None
        self.steps_done = 0
        nbr, vr, va, over = self.pot.neighbors(self.x, self.skin)
        self.nbr, self.valid_r, self.valid_a = nbr, vr, va
        self.overflow += over
        e, f = self._energy_forces(self.x)
        self.energy_buf.copy_(e)
        self.acc = f / self.m * self._accel_factor

    def _update_neighbors(self):
        nbr, vr, va, over = self.pot.neighbors(self.x, self.skin)
        self.nbr.copy_(nbr)
        self.valid_r.copy_(vr)
        self.valid_a.copy_(va)
        self.overflow.add_(over)
        self.x_ref.copy_(self.x)

    def _energy_forces(self, x):
        xr = x.detach().requires_grad_(True)
        e = self.pot.energy(xr, self.nbr, self.valid_r, self.valid_a)
        return e.detach(), -torch.autograd.grad(e, xr)[0]

    def _step(self, rebuild: bool):
        dt = self.dt
        v = self.v + 0.5 * self.acc * dt
        x = self.x + 0.5 * v * dt
        v = self._c1 * v + self._c2 * self._sigma * torch.randn_like(v)
        x = x + 0.5 * v * dt
        self.x.copy_(x)
        if rebuild:
            self._update_neighbors()
        elif self.rebuild_every > 1:
            torch.maximum(self.maxdisp, (self.x - self.x_ref).norm(2, -1).max(), out=self.maxdisp)
        e, f = self._energy_forces(self.x)
        acc = f / self.m * self._accel_factor
        self.v.copy_(v + 0.5 * acc * dt)
        self.acc.copy_(acc)
        self.energy_buf.copy_(e)

    def _run_block(self):
        for i in range(self.block):
            self._step(rebuild=(i % self.rebuild_every == 0))

    def _state(self):
        return (self.x, self.v, self.acc, self.energy_buf, self.overflow, self.maxdisp, self.x_ref,
                self.nbr, self.valid_r, self.valid_a)

    def _capture(self):
        saved = [t.clone() for t in self._state()]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step(rebuild=True)
                self._step(rebuild=False)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._run_block()
        for t, v in zip(self._state(), saved):
            t.copy_(v)                            # undo the warm-up steps

    def run(self, n_steps: int) -> Tensor:
        """Run n_steps (rounded up to a multiple of ``block``); host-sync only at the end."""
        for _ in range(-(-n_steps // self.block)):
            if self.use_graph:
                if self.graph is None:
                    self._capture()
                self.graph.replay()
            else:
                self._run_block()
            self.steps_done += self.block
        if int(self.overflow):
            raise RuntimeError(f"neighbour table overflowed {int(self.overflow)} times; increase k_radial/k_angular")
        if 2 * float(self.maxdisp) > self.skin and self.rebuild_every > 1:
            raise RuntimeError(f"max displacement {float(self.maxdisp):.2f} A exceeded skin/2; "
                               "increase skin or lower rebuild_every")
        return self.x

    def kinetic_energy(self) -> Tensor:
        return 0.5 * (self.m * self.v ** 2).sum() / self._accel_factor

    def potential_energy(self) -> Tensor:
        """Total potential energy including the self-atomic energies (Hartree)."""
        return self.energy_buf.double() + self.pot.sae


class GraphFIRE:
    """FIRE geometry optimization with the static-shape ANI forces of
    :class:`GraphLangevin`, replayed as a CUDA graph.

    Same algorithm and defaults as ``ase.optimize.FIRE`` (Bitzek et al., PRL
    97, 170201 (2006); unit masses, forces in eV/Angstrom, ``maxstep`` caps the
    global step length), written without branches so that ``block`` steps can
    be captured as one graph. Neighbour tables are recomputed every step, so
    the forces are exact; overflow is checked as in :class:`GraphLangevin`.
    The host reads the convergence flag once per block; once converged
    (largest per-atom force below ``fmax``, eV/Angstrom) the remaining steps
    of the block leave the coordinates unchanged.

    Usage::

        opt = GraphFIRE(model, species, coordinates)
        coordinates, converged = opt.run(fmax=0.05, steps=1000)
        energy = opt.potential_energy()        # Hartree
    """

    def __init__(self, model, species: Tensor, coordinates: Tensor, dt: float = 0.1,
                 maxstep: float = 0.2, dtmax: float = 1.0, Nmin: int = 5, finc: float = 1.1,
                 fdec: float = 0.5, astart: float = 0.1, fa: float = 0.99,
                 k_radial: Optional[int] = None, k_angular: Optional[int] = None, margin: int = 12,
                 block: int = 20, use_graph: Optional[bool] = None):
        dev = coordinates.device
        self.use_graph = (dev.type == "cuda") if use_graph is None else use_graph
        self.block = block
        self.maxstep, self.dtmax, self.Nmin = maxstep, dtmax, Nmin
        self.finc, self.fdec, self.astart, self.fa = finc, fdec, astart, fa
        self.x = coordinates.detach().reshape(-1, 3).clone()
        aev = model.aev_computer
        if k_radial is None or k_angular is None:
            d = torch.cdist(self.x, self.x)
            d.fill_diagonal_(float("inf"))
            k_radial = k_radial or int((d <= aev.Rcr).sum(1).max()) + margin
            k_angular = k_angular or int((d <= aev.Rca).sum(1).max()) + margin
        self.pot = StaticANI(model, species, k_radial, k_angular)
        z = self.x.new_zeros(())
        self.v = torch.zeros_like(self.x)
        self.dt, self.a = z + dt, z + astart
        self.nsteps = torch.zeros((), dtype=torch.long, device=dev)
        self.started = torch.zeros((), dtype=torch.bool, device=dev)
        self.fmax_t = z.clone()
        self.done = torch.zeros((), dtype=torch.bool, device=dev)
        self.overflow = torch.zeros((), dtype=torch.long, device=dev)
        self.energy_buf, self.fnorm = z.clone(), z.clone()
        self.nbr, self.valid_r, self.valid_a, over = self.pot.neighbors(self.x, 0.0)
        self.overflow += over
        self.f = torch.zeros_like(self.x)
        self._forces()
        self.graph = None
        self.nsteps_done = 0

    def _forces(self):
        nbr, vr, va, over = self.pot.neighbors(self.x, 0.0)
        self.nbr.copy_(nbr)
        self.valid_r.copy_(vr)
        self.valid_a.copy_(va)
        self.overflow.add_(over)
        xr = self.x.detach().requires_grad_(True)
        e = self.pot.energy(xr, self.nbr, self.valid_r, self.valid_a)
        f = -torch.autograd.grad(e, xr)[0] * units.HARTREE_TO_EV
        self.f.copy_(f)
        self.energy_buf.copy_(e.detach())
        self.fnorm.copy_(f.norm(2, -1).max())
        self.done.copy_(self.done | (self.fnorm < self.fmax_t))

    def _step(self):
        f, v = self.f, self.v
        vf = (f * v).sum()
        uphill = self.started & (vf <= 0)              # ASE: else-branch (not on the first step)
        mixed = (1.0 - self.a) * v + self.a * f / f.norm() * v.norm()
        grow = (self.started & ~uphill) & (self.nsteps > self.Nmin)
        v_new = torch.where(uphill, torch.zeros_like(v), torch.where(self.started, mixed, v))
        dt = torch.where(uphill, self.dt * self.fdec,
                         torch.where(grow, torch.clamp(self.dt * self.finc, max=self.dtmax), self.dt))
        a = torch.where(uphill, torch.full_like(self.a, self.astart), torch.where(grow, self.a * self.fa, self.a))
        nsteps = torch.where(uphill, torch.zeros_like(self.nsteps),
                             torch.where(self.started, self.nsteps + 1, self.nsteps))
        v_new = v_new + dt * f
        dr = dt * v_new
        normdr = dr.norm()
        dr = torch.where(normdr > self.maxstep, dr * (self.maxstep / normdr), dr)
        keep = ~self.done                                # freeze once converged
        self.x.add_(dr * keep)
        self.v.copy_(torch.where(keep, v_new, v))
        self.dt.copy_(torch.where(keep, dt, self.dt))
        self.a.copy_(torch.where(keep, a, self.a))
        self.nsteps.copy_(torch.where(keep, nsteps, self.nsteps))
        self.started.fill_(True)
        self._forces()

    def _state(self):
        return (self.x, self.v, self.dt, self.a, self.nsteps, self.started, self.done, self.overflow,
                self.energy_buf, self.fnorm, self.f, self.nbr, self.valid_r, self.valid_a)

    def _capture(self):
        saved = [t.clone() for t in self._state()]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            for _ in range(self.block):
                self._step()
        for t, v in zip(self._state(), saved):
            t.copy_(v)

    def run(self, fmax: float = 0.05, steps: int = 1000):
        """Optimize until max per-atom |F| < fmax (eV/Angstrom) or ``steps``
        (rounded up to a multiple of ``block``). Returns (coordinates, converged)."""
        self.fmax_t.fill_(fmax)
        self.done.copy_(self.fnorm < self.fmax_t)
        while self.nsteps_done < steps and not bool(self.done):   # one host sync per block
            if self.use_graph:
                if self.graph is None:
                    self._capture()
                self.graph.replay()
            else:
                for _ in range(self.block):
                    self._step()
            self.nsteps_done += self.block
        if int(self.overflow):
            raise RuntimeError(f"neighbour table overflowed {int(self.overflow)} times; increase k_radial/k_angular")
        return self.x, bool(self.done)

    def potential_energy(self) -> Tensor:
        """Total potential energy including the self-atomic energies (Hartree)."""
        return self.energy_buf.double() + self.pot.sae

    @property
    def max_force(self) -> float:
        """Largest per-atom force at the current geometry (eV/Angstrom)."""
        return float(self.fnorm)
