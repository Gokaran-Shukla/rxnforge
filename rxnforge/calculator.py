"""RxnForge ASE calculator: MACE-OMol + g-xTB + coupled-cluster-trained reaction head, with analytic forces.

Energies are meaningful as differences between systems with the same atoms (barriers, reaction energies, paths).
results["corr_members"] holds each ensemble member's correction (eV): the error bar of a barrier is
the standard deviation of member differences, std(c_TS - c_R). results["disagreement"] is |g-xTB - MACE| for the
last energy relative to the first one evaluated: a jump above about 10 kcal/mol marks chemistry to check with DFT."""
import glob, importlib, os
import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.units import kcal, mol
from .head import Head
from .xtb import XTB

KCAL = kcal / mol
HERE = os.path.dirname(__file__)
_MODEL = {}


def load_foundation(path=None, device="cpu"):
    """MACE-OMol weights (Academic Software Licence, non-commercial). Loaded with torch's restricted unpickler."""
    path = path or os.environ.get("MACE_OMOL") or os.path.expanduser("~/.cache/mace/MACE-omol-0-extra-large-1024.model")
    if (path, device) not in _MODEL:
        from torch.serialization import get_unsafe_globals_in_checkpoint, safe_globals
        import mace.modules  # noqa: F401
        names = get_unsafe_globals_in_checkpoint(path)
        bad = [n for n in names if n.split(".")[0] not in ("mace", "e3nn", "torch")]
        if bad: raise RuntimeError(f"unexpected classes in checkpoint: {bad}")
        g = [getattr(importlib.import_module(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]) for n in names]
        with safe_globals(g):
            m = torch.load(path, map_location=device, weights_only=True).double().eval()
        for p in m.parameters(): p.requires_grad_(False)
        _MODEL[path, device] = m
    return _MODEL[path, device]


class RxnForge(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, charge=0, mult=1, model=None, device=None, weights=None, xtb_exe=None, **kw):
        super().__init__(**kw)
        self.charge, self.mult = int(charge), int(mult)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_foundation(model, self.device)
        fs = sorted(glob.glob(os.path.join(weights or os.path.join(HERE, "weights"), "head_*.pt")))
        self.heads = [Head.load(f).double().to(self.device) for f in fs]
        self.xtb = XTB("gxtb", charge, mult, exe=xtb_exe)
        self.share = float(np.mean([float(h.a) for h in self.heads])); self._ref = None

    def _ml(self, atoms, grad=True):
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
                corr = torch.stack([hd(h, z)[0] for hd in self.heads]) * KCAL
                e_m = o["energy"][0]; e = (1 - self.share) * e_m + corr.mean()
                f = -torch.autograd.grad(e, b["positions"])[0].cpu().numpy() if grad else None
        finally:
            torch.set_default_dtype(old)
        return float(e), f, float(e_m), corr.detach().cpu().numpy()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f, e_m, corr = self._ml(self.atoms)
        self.xtb.calculate(self.atoms, ["energy", "forces"]); x = self.xtb.results
        gap = (x["energy"] - e_m) / KCAL
        if self._ref is None or self._ref[0] != self.atoms.get_chemical_formula():
            self._ref = (self.atoms.get_chemical_formula(), gap)
        self.results = dict(energy=e + self.share * x["energy"], forces=f + self.share * x["forces"],
                            corr_members=corr, disagreement=abs(gap - self._ref[1]))
