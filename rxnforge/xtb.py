"""ASE calculator around the xtb binary (g-xTB, GFN2-xTB, GFN1-xTB), energies and analytic forces."""
import os, shutil, subprocess, tempfile
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree, Bohr

FLAGS = {"gxtb": ["--gxtb"], "gfn2": ["--gfn", "2"], "gfn1": ["--gfn", "1"]}


class XTB(Calculator):
    """charge = total charge, mult = spin multiplicity (2S+1). Set XTB_EXE or have xtb on PATH."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, method="gxtb", charge=0, mult=1, exe=None, acc=0.2, threads=1, solvent=None, **kw):
        super().__init__(**kw)
        self.method, self.charge, self.mult = method, int(charge), int(mult)
        self.exe = exe or os.environ.get("XTB_EXE") or shutil.which("xtb")
        if not self.exe:
            raise RuntimeError("xtb binary not found: set XTB_EXE to the g-xTB build of xtb")
        self.acc, self.threads, self.solvent = acc, threads, solvent

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        s, x = self.atoms.get_chemical_symbols(), self.atoms.positions
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/a.xyz", "w") as f:
                f.write(f"{len(s)}\n\n")
                f.writelines(f"{e} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n" for e, p in zip(s, x))
            cmd = [self.exe, "a.xyz", *FLAGS[self.method], "--chrg", str(self.charge), "--uhf",
                   str(self.mult - 1), "--norestart", "--grad", "--acc", str(self.acc)]
            if self.solvent: cmd += ["--cosmo" if self.method == "gxtb" else "--alpb", self.solvent]
            env = {**os.environ, "OMP_NUM_THREADS": str(self.threads), "OMP_STACKSIZE": "2G"}
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, env=env)
            if r.returncode or not os.path.exists(f"{d}/a.engrad"):
                raise RuntimeError(f"xtb failed: {(r.stderr or r.stdout)[-400:]}")
            v = [l.strip() for l in open(f"{d}/a.engrad") if l.strip() and not l.startswith("#")]
        n = int(v[0])
        self.results["energy"] = float(v[1]) * Hartree
        self.results["forces"] = -np.array(v[2:2 + 3 * n], float).reshape(n, 3) * Hartree / Bohr
