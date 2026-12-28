"""Score another model on exactly the same reactions: python scripts/compare.py data uma|aimnet2rxn|maceomol [uma-m-1p1]
Needs that model's own package and weights: fairchem-core (UMA, gated on Hugging Face) or aimnet (AIMNet2-rxn).
The uma and aimnet2rxn branches have NOT been run by the author of this file: check one energy by hand first."""
import json, sys
import numpy as np
from ase import Atoms
from ase.units import kcal, mol

J = json.load(open(f"{sys.argv[1]}/data.json")); name = sys.argv[2]; M = J["mol"]


def ok(m): return True


if name == "uma":
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    u = pretrained_mlip.get_predict_unit(sys.argv[3] if len(sys.argv) > 3 else "uma-s-1p2", device="cuda")   # also uma-m-1p1
    c = FAIRChemCalculator(u, task_name="omol"); calc = lambda q, s: c
elif name == "aimnet2rxn":
    from aimnet.calculators import AIMNet2ASE
    calc = lambda q, s: AIMNet2ASE("aimnet2-rxn", charge=q, mult=s)
    ok = lambda m: m["q"] == 0 and m["m"] == 1 and set(m["z"]) <= {1, 6, 7, 8}      # its stated domain
else:
    from mace.calculators import mace_omol
    c = mace_omol(default_dtype="float64"); calc = lambda q, s: c
tag = name + ("-" + sys.argv[3] if len(sys.argv) > 3 else "")
E = {}
for k, m in M.items():
    if ok(m):
        a = Atoms(m["z"], m["x"]); a.info.update(charge=m["q"], spin=m["m"]); a.calc = calc(m["q"], m["m"])
        E[k] = float(a.get_potential_energy()) / (kcal / mol)
json.dump(E, open(f"{sys.argv[1]}/E_{tag}.json", "w"))
for s in dict.fromkeys(r["set"] for r in J["rx"]):
    e = [sum(c * E[k] for c, k in r["terms"]) - r["ref"] for r in J["rx"] if r["set"] == s and all(k in E for _, k in r["terms"])]
    if e: print(f"{s:9s} n={len(e):5d}  MAE {np.abs(e).mean():.2f}  RMSE {np.sqrt(np.square(e).mean()):.2f}  max {np.abs(e).max():.1f} kcal/mol")
