import ase
import numpy as np
import pytest


def water_dimer():
    """Water dimer near its minimum (O-O 2.91 A), from S22."""
    return ase.Atoms("OHHOHH", positions=[
        [-1.551007, -0.114520, 0.000000], [-1.934259, 0.762503, 0.000000],
        [-0.599677, 0.040712, 0.000000], [1.350625, 0.111469, 0.000000],
        [1.680398, -0.373741, -0.758561], [1.680398, -0.373741, 0.758561]])


@pytest.fixture
def dimer():
    return water_dimer()


@pytest.fixture(scope="session")
def mlxdm2():
    import torchanipbe0
    m = torchanipbe0.models.ANIPBE0_2x_MLXDM_2x()
    for p in m.parameters():
        p.requires_grad_(False)
    return m
