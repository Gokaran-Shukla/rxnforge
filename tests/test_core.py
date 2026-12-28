import os, sys
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rxnforge.kinetics import gibbs, eckart, wigner, tst, Network


def test_water_entropy():
    x = np.array([[0, 0, .1173], [0, .7572, -.4692], [0, -.7572, -.4692]]); a = (0, [1595, 3657, 3756], [15.999, 1.008, 1.008], x, 1, 2)
    assert abs(-(gibbs(*a, T=298.2) - gibbs(*a, T=298.1)) * 1e4 - 188.8) < 1.0        # J/mol/K, tabulated value


def test_tunnelling_limits():
    assert abs(eckart(1500, 40, 40, 5000) - 1) < 0.02 and eckart(1500, 40, 40, 298) > wigner(1500, 298) > 1
    assert abs(eckart(50, 60, 80, 298.15) - wigner(50, 298.15)) < 1e-3


def test_consecutive_reaction():
    k1, k2 = 1e3, 1e5; y = Network().add(["A"], ["B"], k1).add(["B"], ["C"], k2).run({"A": 1.0}, 1e-2)[1]
    assert abs(y["B"].max() / ((k1 / k2) ** (k2 / (k2 - k1))) - 1) < 5e-3
    assert np.allclose(y["A"] + y["B"] + y["C"], 1, atol=1e-7)


def test_eyring():
    assert abs(tst(0, 298.15) / 6.212e12 - 1) < 1e-3


@pytest.mark.skipif(not (os.environ.get("MACE_OMOL") and os.environ.get("XTB_EXE")), reason="model files not set")
def test_forces_and_symmetry():
    from ase import Atoms
    from rxnforge.calculator import RxnForge
    a = Atoms("CHHHO", [[0, 0, 0], [1.0, .3, 0], [-.6, .9, .1], [-.5, -.9, .2], [.1, -.1, 1.45]]); a.calc = RxnForge(0, 2)
    f = a.get_forces(); e = a.get_potential_energy(); v = []
    for s in (1, -1):
        b = a.copy(); b.positions[0, 2] += s * 1e-3; b.calc = a.calc; v.append(b.get_potential_energy())
    assert abs(-(v[0] - v[1]) / 2e-3 - f[0, 2]) < 2e-3 and abs(f.sum(0)).max() < 1e-3
    b = a.copy(); b.rotate(50, (1, 1, 0)); b.calc = a.calc; assert abs(b.get_potential_energy() - e) < 1e-5
