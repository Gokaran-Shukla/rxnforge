"""F- + CH3Cl: from two rough geometries to complexes, saddle and rate constant (about 2 min on 2 CPU cores)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from ase import Atoms
from rxnforge.calculator import RxnForge
from rxnforge.xtb import XTB
from rxnforge import paths, kinetics as kn

full, fast = (lambda: RxnForge(-1, 1)), (lambda: XTB("gxtb", -1, 1))
H = lambda z: [[1.03, 0, z], [-.515, .892, z], [-.515, -.892, z]]
r = paths.optimize(Atoms("CHHHFCl", [[0, 0, 0], *H(.35), [0, 0, 2.6], [0, 0, -1.85]]), fast, 0.03)
p = paths.optimize(Atoms("CHHHFCl", [[0, 0, 0], *H(-.35), [0, 0, 1.40], [0, 0, -3.2]]), fast, 0.03)
band = paths.neb(r, p, fast, n=7, fmax=0.1)                                  # cheap path with g-xTB ...
k = int(np.argmax([a.get_potential_energy() for a in band]))
ts = paths.saddle(band[k], full); r = paths.optimize(r, full, 0.015)         # ... refined with the full model
ft, fr = paths.vibrations(ts)[0], paths.vibrations(r)[0]
et, er = ts.get_potential_energy(), r.get_potential_energy()
print("imaginary mode (cm-1):", ft[0].round(), " barrier from the complex (kcal/mol):", round((et - er) / paths.KCAL, 2))
g = lambda a, e, f: kn.gibbs(e, f, a.get_masses(), a.positions, sigma=3, T=298.15, c0=1.0)
print("k (s-1), 298 K: %.2e" % kn.tst(g(ts, et, ft) - g(r, er, fr), 298.15, kn.wigner(ft[0], 298.15)))
