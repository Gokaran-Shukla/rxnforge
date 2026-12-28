"""RxnForge ASE calculator: MACE-OMol + g-xTB + coupled-cluster-trained reaction head, with exact forces.

Energies are meaningful as differences between systems with the same atoms (barriers, reaction energies, paths).
results["corr_members"] holds each ensemble member's correction (eV): the error bar of a barrier is the standard
deviation of member differences, std(c_TS - c_R). results["guard"] is 1 where the full model is used and falls to 0
where MACE-OMol has collapsed and g-xTB takes over; results["mismatch"] is the parents' disagreement in kcal/mol."""
import glob, importlib, os
import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.units import kcal, mol
from .head import Head, guard
from .xtb import XTB

KCAL = kcal / mol
HERE = os.path.dirname(__file__)
_MODEL = {}


def load_foundation(path=None, device="cpu"):
    """MACE-OMol weights (Academic Software Licence, non-commercial). Loaded with torch's restricted unpickler."""
    tuned = os.environ.get("RXNFORGE_FINETUNED")          # state dict written by scripts/finetune.py
    path = path or os.environ.get("MACE_OMOL") or os.path.expanduser("~/.cache/mace/MACE-omol-0-extra-large-1024.model")
    if (path, device, tuned) not in _MODEL:
        from torch.serialization import get_unsafe_globals_in_checkpoint, safe_globals
        import mace.modules  # noqa: F401
        names = get_unsafe_globals_in_checkpoint(path)
        bad = [n for n in names if n.split(".")[0] not in ("mace", "e3nn", "torch")]
        if bad: raise RuntimeError(f"unexpected classes in checkpoint: {bad}")
        g = [getattr(importlib.import_module(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]) for n in names]
        with safe_globals(g):
            m = torch.load(path, map_location=device, weights_only=True).double().eval()
        if tuned: m.load_state_dict({k: v.double() if v.is_floating_point() else v
                                     for k, v in torch.load(tuned, map_location=device, weights_only=True).items()})
        for p in m.parameters(): p.requires_grad_(False)
        _MODEL[path, device, tuned] = m
    return _MODEL[path, device, tuned]


class RxnForge(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, charge=0, mult=1, model=None, device=None, weights=None, xtb_exe=None, solvent=None, **kw):
        super().__init__(**kw)
        self.charge, self.mult = int(charge), int(mult)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_foundation(model, self.device)
        fs = sorted(glob.glob(os.path.join(weights or os.path.join(HERE, "weights"), "head_*.pt")))
        self.heads = [Head.load(f).double().to(self.device) for f in fs]
        self.xtb = XTB("gxtb", charge, mult, exe=xtb_exe)
        self.sol = XTB("gxtb", charge, mult, exe=xtb_exe, solvent=solvent) if solvent else None   # COSMO, e.g. "water"
        self.share = float(np.mean([float(h.a) for h in self.heads]))
        self.off = np.mean([h.off.cpu().numpy() for h in self.heads], 0)

    def _ml(self, atoms, e_x=0.0, grad=True):
        """Energy without the g-xTB force term; e_x is the g-xTB energy (eV)."""
        from mace import data
        from mace.tools import torch_geometric, utils
        old = torch.get_default_dtype(); torch.set_default_dtype(torch.float64)
        try:
            a = atoms.copy(); a.calc = None; a.info = {"charge": self.charge, "spin": self.mult}
            zt = utils.AtomicNumberTable([int(z) for z in self.net.atomic_numbers])
            c = data.config_from_atoms(a, key_specification=data.KeySpecification(
                info_keys={"total_spin": "spin", "total_charge": "charge"}, arrays_keys={}))
            d = data.AtomicData.from_config(c, z_table=zt, cutoff=float(self.net.r_max), heads=self.net.heads)
            b = next(iter(torch_geometric.dataloader.DataLoader([d], batch_size=1))).to(self.device).to_dict()
            with torch.set_grad_enabled(grad):
                b["positions"].requires_grad_(grad)
                o = self.net(b, compute_force=False, training=grad)
                h = o["node_feats"][:, -1024:]; z = torch.as_tensor(a.numbers, device=self.device)
                corr = torch.stack([hd(h, z) for hd in self.heads]); e_m = o["energy"][0]; c = float(corr.detach().mean())
                off, k = self.offsets(a.numbers); m = float(e_m.detach()) / KCAL - e_x / KCAL - off
                s, ds = guard(m, len(a)) if k else (1.0, 0.0)
                W = (1 - self.share) * m + c; e = e_x + (off + s * W) * KCAL
                cm = float(s * (1 - self.share) + ds * W)                    # dE/dE_mace; dE/dE_gxtb = 1 - cm
                f = -torch.autograd.grad(cm * e_m + float(s) * corr.mean() * KCAL, b["positions"])[0].cpu().numpy() if grad else None
        finally:
            torch.set_default_dtype(old)
        return dict(e=float(e), f=f, cm=cm, e_m=float(e_m.detach()), corr=corr.detach().cpu().numpy() * KCAL * float(s), guard=float(s), mismatch=m)

    def offsets(self, z):
        """Element and charge offsets (kcal/mol); the guard is off when an element was never seen."""
        v = self.off[z]; return float(np.nansum(v) + self.off[120] * self.charge), not np.isnan(v).any() and len(z) > 1

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.xtb.calculate(self.atoms, ["energy", "forces"]); x = self.xtb.results
        r = self._ml(self.atoms, x["energy"]); es, fs = 0.0, 0.0             # solvation = g-xTB(COSMO) - g-xTB(gas)
        if self.sol:
            self.sol.calculate(self.atoms, ["energy", "forces"])
            es, fs = self.sol.results["energy"] - x["energy"], self.sol.results["forces"] - x["forces"]
        self.results = dict(energy=r["e"] + es, forces=r["f"] + (1 - r["cm"]) * x["forces"] + fs, solvation=es,
                            corr_members=r["corr"], guard=r["guard"], mismatch=r["mismatch"])
