"""Step 1: read the reference sets and compute g-xTB energies, MACE-OMol energies and per-atom features.
  git clone --depth 1 https://github.com/aoterodelaroza/refdata
  python scripts/prepare.py refdata data      (needs XTB_EXE and MACE_OMOL; about 1.5 h on 2 CPU cores, minutes on a GPU)"""
import json, os, re, sys
import numpy as np
from ase import Atoms
from ase.units import Hartree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rxnforge.calculator import RxnForge
from rxnforge.xtb import XTB

SETS = {"BH9": ("10_din/bh9_bh.din", "20_bh9"), "BH9RE": ("10_din/bh9_re.din", "20_bh9"),
        "SN2": ("10_din/w1_sn2_bh.din", "20_w1_sn2_bh"), "CYCLO70": ("10_din/cyclo70_bh.din", "20_cyclo70")}
for s in ["BH46", "BH28", "CRBH14", "BHPERI11", "WCPT26", "BHROT27", "INV23", "PX9",
          # radicals, hydrogen transfer and general thermochemistry (training)
          "HAT707nonMR", "HAT707MR", "BH76RC", "G2RC24", "FH51", "DARC", "SN13", "CR20", "ISOMERIZATION20", "ISO34", "NBPRC", "RC21", "RSE43",
          "YBDE18", "TAUT15", "PArel", "AL2X6", "HNBrBDE18", "BDE99nonMR",
          "ORBH35", "MOBH28"]:                            # sealed until version 0.2: radical and organometallic barriers
    SETS[s] = (f"10_din-GSCDB138/{s}.din", f"30_collection-GSCDB138/{s}")


def din(f):
    L = [l.strip() for l in open(f) if l.strip() and not l.startswith("#")]; i = 0
    while i < len(L):
        t = []
        while not (t and float(L[i].split()[0]) == 0): t.append((float(L[i].split()[0]), L[i + 1])); i += 2
        yield t, float(L[i + 1].split()[0]); i += 2


def read(p):
    L = open(p).read().split("\n"); at = [l.split() for l in L[2:2 + int(L[0])]]
    a = Atoms([x[0].capitalize() for x in at], [[float(v) for v in x[1:4]] for x in at])
    m = re.search(r"charge = (-?\d+) mult = (\d+)", L[1]); w = L[1].split()
    q, s = (int(m[1]), int(m[2])) if m else (int(float(w[0])), int(float(w[1]))) if len(w) > 1 else (0, 1 + sum(a.numbers) % 2)
    return a, q, s


def main(ref, out, limit=None):
    os.makedirs(out, exist_ok=True); rx, mols = [], {}
    for s, (d, g) in SETS.items():
        for i, (t, r) in enumerate(din(f"{ref}/{d}")):
            if limit and i >= limit: break
            rx.append(dict(set=s, id=f"{s}_{i}", ref=r, terms=[(c, f"{g.split('/')[-1]}/{n}") for c, n in t]))
            for _, n in t: mols.setdefault(f"{g.split('/')[-1]}/{n}", f"{ref}/{g}/{n}.xyz")
    import torch
    F, E, M = {}, {}, {}; calcs = {}
    for j, (k, p) in enumerate(mols.items()):
        a, q, s = read(p); c = calcs.setdefault((q, s), RxnForge(q, s)); hold = []
        h = c.net.readouts[0].register_forward_hook(lambda m, i, o: hold.append(i[0].detach()))
        e = c._ml(a, grad=False)["e_m"]; h.remove()
        x = XTB("gxtb", q, s, acc=1.0); x.calculate(a)
        E[k] = [e / Hartree, x.results["energy"] / Hartree]; F[k.replace("/", "|")] = hold[0].float().cpu().numpy()
        M[k] = dict(q=q, m=s, z=a.numbers.tolist(), x=a.positions.tolist())
        if j % 100 == 0: print(j, len(mols), flush=True)
    json.dump(dict(rx=rx, E=E, mol=M), open(f"{out}/data.json", "w")); np.savez(f"{out}/features.npz", **F)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
