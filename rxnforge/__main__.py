"""Command line:
  python -m rxnforge energy  a.xyz [-q -1] [-m 2] [--solvent water]
  python -m rxnforge opt     a.xyz -o out.xyz
  python -m rxnforge ts      guess.xyz -o ts.xyz
  python -m rxnforge profile reactant.xyz product.xyz -o run1 [-T 298.15]     (same atom order in both files)
  python -m rxnforge md      a.xyz -o traj.xyz --ps 1 -T 500"""
import argparse, json, os
import numpy as np
from ase.io import read, write
from . import paths, kinetics as kn


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = p.add_argument
    A("task", choices=["energy", "opt", "ts", "profile", "md"]); A("xyz", nargs="+"); A("-q", type=int, default=0); A("-m", type=int, default=1)
    A("-o", default="out.xyz"); A("-T", type=float, default=298.15); A("--ps", type=float, default=1.0); A("--solvent"); A("--fast", action="store_true", help="g-xTB only")
    a = p.parse_args(); at = [read(f) for f in a.xyz]

    def calc():
        if a.fast:
            from .xtb import XTB
            return XTB("gxtb", a.q, a.m, solvent=a.solvent)
        from .calculator import RxnForge
        return RxnForge(a.q, a.m, solvent=a.solvent)
    if a.task == "energy":
        for f, x in zip(a.xyz, at): x.calc = calc(); print(f, f"{x.get_potential_energy() / paths.KCAL:.4f} kcal/mol", f"max force {np.abs(x.get_forces()).max():.4f} eV/A")
    elif a.task in ("opt", "ts"):
        x = (paths.optimize if a.task == "opt" else paths.saddle)(at[0], calc); f, _ = paths.vibrations(x); write(a.o, x, plain=True)
        print("converged", x.info["converged"], f"energy {x.get_potential_energy() / paths.KCAL:.4f} kcal/mol", "lowest modes (cm-1)", f[:4].round(1), "->", a.o)
    elif a.task == "md":
        from ase import units
        from ase.md.langevin import Langevin
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        x = at[0]; x.calc = calc(); MaxwellBoltzmannDistribution(x, temperature_K=a.T); open(a.o, "w").close()
        d = Langevin(x, 0.5 * units.fs, temperature_K=a.T, friction=0.01 / units.fs); d.attach(lambda: write(a.o, x, append=True, plain=True), interval=10); d.run(int(a.ps * 2000)); print("->", a.o)
    else:
        from .xtb import XTB
        os.makedirs(a.o, exist_ok=True); pre = lambda: XTB("gxtb", a.q, a.m, solvent=a.solvent)          # band with g-xTB, the rest with the full model
        r, q = (paths.optimize(x, pre, 0.02) for x in at[:2]); P = paths.profile(r, q, calc, pre)
        for n in ("ts", "left", "right"): write(f"{a.o}/{n}.xyz", P[n], plain=True)
        write(f"{a.o}/path.xyz", P["neb"], plain=True); g = lambda x, f: kn.gibbs(x.get_potential_energy(), f, x.get_masses(), x.positions, a.m, 1, a.T, c0=1.0)
        fl, fr = paths.vibrations(P["left"])[0], paths.vibrations(P["right"])[0]; gt, gl, gr = g(P["ts"], P["freqs"]), g(P["left"], fl), g(P["right"], fr)
        k = kn.wigner(P["freqs"][0], a.T)
        out = dict(barrier_forward_kcal=P["barrier_fwd"], barrier_reverse_kcal=P["barrier_rev"], imaginary_modes=P["n_imag"], imaginary_cm=float(P["freqs"][0]), ts_converged=P["ts"].info["converged"],
                   dG_forward_kcal=(gt - gl) / 4.184, dG_reverse_kcal=(gt - gr) / 4.184, k_forward_per_s=float(kn.tst(gt - gl, a.T, k)), k_reverse_per_s=float(kn.tst(gt - gr, a.T, k)),
                   T=a.T, reactant_side_is_complex=P["left_is_complex"], product_side_is_complex=P["right_is_complex"], note="unimolecular, from the optimised IRC ends; symmetry numbers 1; Wigner tunnelling")
        json.dump(out, open(f"{a.o}/summary.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
