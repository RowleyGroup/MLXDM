"""XDM-CC (constant per-element moments) must run through the ASE calculator.

Regression test: ConstantLayer.repeat() returned the wrong shape for the flattened
per-species input that _atomic_energies passes since 951379b (index_copy_ error).
"""
import numpy as np
from ase.build import molecule

import torchanipbe0


def test_xdm_2x_cc_runs_and_matches_reference():
    calc = torchanipbe0.models.ANIPBE0_2x_XDM_2x_CC().ase()
    a = molecule("CH3CH2OH")
    a.calc = calc
    e = a.get_potential_energy()
    f = a.get_forces()
    assert f.shape == (len(a), 3) and np.isfinite(f).all()
    # value from commit 841ba48, before the regression
    assert abs(e - (-4215.65680014)) < 1e-5
