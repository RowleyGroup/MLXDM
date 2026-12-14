"""XDM(Z) damping (damping='z') against an independent implementation of postg's formula."""
import ase.build
import numpy as np
import pytest
import torch

import torchanipbe0
from torchanipbe0.models import MLXDM_2x, MLXDM_2x_cutoff, ANIPBE0_2x_MLXDM_2x, XDM_Z_DAMP_PBE0

BOHR = 0.529177249
FREE = {  # free-atom polarizability, volume (a.u.), postg atomicdata.f90
    1: (4.4997895, 8.2794385587230224), 6: (11.87706887, 35.403450375407488),
    7: (7.42316804, 26.774856262986901), 8: (5.41216434, 22.577665436425793),
    9: (3.75882236, 18.604506038051770), 16: (19.57017029, 75.344227406670839),
    17: (14.71136939, 65.219744182377752)}


def postg_edisp(Z, x_ang, m1, m2, m3, v, damping):
    """Dispersion energy (Hartree) as in postg wfnmod.f90 edisp, for all atom pairs."""
    alpha = v * np.array([FREE[z][0] / FREE[z][1] for z in Z])
    i, j = np.triu_indices(len(Z), 1)
    d = np.linalg.norm(x_ang[j] - x_ang[i], axis=1) / BOHR
    fac = alpha[i] * alpha[j] / (m1[i] * alpha[j] + m1[j] * alpha[i])
    c6 = fac * m1[i] * m1[j]
    c8 = 1.5 * fac * (m1[i] * m2[j] + m2[i] * m1[j])
    c10 = 2.0 * fac * (m1[i] * m3[j] + m3[i] * m1[j]) + 4.2 * fac * m2[i] * m2[j]
    if damping == "bj":
        rv = 0.4186 * (np.sqrt(c8 / c6) + (c10 / c6) ** 0.25 + np.sqrt(c10 / c8)) / 3 + 2.6791 / BOHR
        d6, d8, d10 = rv**6, rv**8, rv**10
    else:
        f = XDM_Z_DAMP_PBE0 / (Z[i] + Z[j])
        d6, d8, d10 = c6 * f, c8 * f, c10 * f
    return -(c6 / (d**6 + d6) + c8 / (d**8 + d8) + c10 / (d**10 + d10)).sum()


@pytest.fixture(scope="module")
def cluster():
    """CH3SCH3 with CF4, H2O and CH3Cl: all seven elements, pairs within 7 Angstrom."""
    a = ase.build.molecule("CH3SCH3")
    for mol, shift in [("CF4", [4.5, 0, 0]), ("H2O", [-1.0, 3.6, 0.3]), ("CH3Cl", [0, -4.0, 1.0]),
                       ("NH3", [1, 1, -3.8])]:
        m = ase.build.molecule(mol)
        m.translate(shift)
        a += m
    sp = torchanipbe0.models.ANIPBE0_2x().species_to_tensor(a.get_chemical_symbols()).unsqueeze(0)
    return a, sp, torch.tensor(a.get_positions(), dtype=torch.float32).unsqueeze(0)


@pytest.fixture(scope="module")
def models():
    out = {d: MLXDM_2x(damping=d) for d in ("bj", "z")}
    for m in out.values():
        for p in m.parameters():
            p.requires_grad_(False)
    return out


@pytest.mark.parametrize("damping", ["bj", "z"])
def test_matches_postg_formula(cluster, models, damping):
    """MLXDM_2x energy equals postg's formula applied to the same predicted moments."""
    a, sp, x = cluster
    m = models[damping]
    with torch.no_grad():
        e = m((sp, x)).energies.item()
        sa = m.aev_computer((sp, x))
        mom = [n(sa).double().numpy()[0] for n in (m.m1_net, m.m2_net, m.m3_net, m.v_net)]
    ref = postg_edisp(a.get_atomic_numbers(), a.get_positions(), *mom, damping)
    assert e == pytest.approx(ref, rel=1e-5)


def test_z_damping_changes_energy(cluster, models):
    """The two dampings give different energies from identical coefficients."""
    _, sp, x = cluster
    with torch.no_grad():
        assert abs(models["z"]((sp, x)).energies.item() - models["bj"]((sp, x)).energies.item()) > 1e-4


def test_z_variants_agree(cluster, models):
    """Cutoff-pruned and combined models use the same Z damping."""
    _, sp, x = cluster
    with torch.no_grad():
        ez = models["z"]((sp, x)).energies.item()
        assert MLXDM_2x_cutoff(damping="z")((sp, x)).energies.item() == pytest.approx(ez, abs=1e-8)
        comb = ANIPBE0_2x_MLXDM_2x(damping="z")
        assert comb((sp, x)).energies.item() == pytest.approx(comb.ani_model((sp, x)).energies.item() + ez, abs=1e-6)


def test_z_forces_are_energy_gradient(cluster):
    """Autograd gradient with Z damping matches central finite differences (float64)."""
    _, sp, x = cluster
    m = MLXDM_2x(damping="z").double()
    xd = x.double().clone().requires_grad_(True)
    g = torch.autograd.grad(m((sp, xd)).energies.sum(), xd)[0][0]
    h = 1e-4
    for i, k in [(0, 0), (9, 1), (14, 2)]:
        xp, xm = x.double().clone(), x.double().clone()
        xp[0, i, k] += h
        xm[0, i, k] -= h
        with torch.no_grad():
            fd = (m((sp, xp)).energies - m((sp, xm)).energies).item() / (2 * h)
        assert fd == pytest.approx(g[i, k].item(), abs=1e-9)


def test_bad_damping_raises():
    with pytest.raises(ValueError, match="damping"):
        MLXDM_2x(damping="zz")
