"""Fine-tune the MACE-OMol foundation model for reactions on one GPU (about 40 GB or more; use --train last on less).

  python scripts/finetune.py --data data --t1x Transition1x.h5 --out runs/ft1

Three losses share one network:
 1. cc      barriers and reaction energies against coupled cluster (whole reactions, from data/data.json)
 2. t1x     Transition1x forces and energies relative to the reactant, at wB97X/6-31G(d). That level is lower than the
            foundation model's, so it is fitted by main energy + an auxiliary atomic head: the auxiliary head absorbs
            the difference between the two levels and is dropped afterwards.
 3. anchor  forces of the main energy stay close to those of the original model, against forgetting.
Reaction sets in --holdout never enter training. Restarting the same command resumes from the last checkpoint."""
import argparse, copy, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ase import Atoms
from ase.units import kcal, mol
from mace import data as md
from mace.tools import torch_geometric, utils
from rxnforge.calculator import load_foundation

KCAL = kcal / mol
SEALED = "CYCLO70 BH46 BH28 CRBH14 BHPERI11 WCPT26 BHROT27 INV23 PX9 ORBH35 MOBH28".split()


def graph(net, items, dtype, dev):
    """items: (numbers, positions, charge, multiplicity) -> batched dict."""
    zt = utils.AtomicNumberTable([int(z) for z in net.atomic_numbers]); L = []; old = torch.get_default_dtype(); torch.set_default_dtype(dtype)
    try:
        for z, x, q, s in items:
            a = Atoms(z, x); a.info = {"charge": q, "spin": s}
            c = md.config_from_atoms(a, key_specification=md.KeySpecification(info_keys={"total_spin": "spin", "total_charge": "charge"}, arrays_keys={}))
            L.append(md.AtomicData.from_config(c, z_table=zt, cutoff=float(net.r_max), heads=net.heads))
        return next(iter(torch_geometric.dataloader.DataLoader(L, batch_size=len(L), shuffle=False))).to(dev).to_dict()
    finally: torch.set_default_dtype(old)


class Aux(torch.nn.Module):
    """Atomic head for (wB97X/6-31G(d) - main) energy; starts at zero."""
    def __init__(self, n=1024, h=64):
        super().__init__(); self.f = torch.nn.Sequential(torch.nn.LayerNorm(n), torch.nn.Linear(n, h), torch.nn.SiLU(), torch.nn.Linear(h, 1))
        torch.nn.init.zeros_(self.f[-1].weight); torch.nn.init.zeros_(self.f[-1].bias)

    def forward(self, h, batch, n): return torch.zeros(n, dtype=h.dtype, device=h.device).index_add(0, batch, self.f(h)[:, 0])


def interaction(net, b, grad=False, training=False):
    """Interaction energies (atomic references removed: they cancel in every loss and spoil single precision)."""
    b["positions"].requires_grad_(grad); o = net(b, compute_force=False, training=training)
    return o["interaction_energy"], o["node_feats"][:, -1024:]


class T1x:
    """Random reactions of the Transition1x training split: the reactant plus k geometries from the path."""
    def __init__(self, f, split="train", seed=0):
        import h5py
        self.h = h5py.File(f, "r")[split]; self.k = [(a, b) for a in self.h for b in self.h[a]]; self.r = np.random.default_rng(seed)

    def draw(self, n, k):
        items, E, F, rid = [], [], [], []
        for i in range(n):
            a, b = self.k[self.r.integers(len(self.k))]; g = self.h[a][b]; z = np.array(g["atomic_numbers"]); m = len(g["positions"])
            j = np.sort(self.r.choice(m, min(k, m), False)); e0 = float(np.array(g["reactant"]["wB97x_6-31G(d).energy"]).ravel()[0])
            for x, e, f in [(np.array(g["reactant"]["positions"]).reshape(-1, 3), e0, np.array(g["reactant"]["wB97x_6-31G(d).forces"]).reshape(-1, 3))] + \
                    list(zip(g["positions"][j], g["wB97x_6-31G(d).energy"][j], g["wB97x_6-31G(d).forces"][j])):
                if np.abs(f).max() > 30: continue                         # broken or extreme geometries
                items.append((z, x, 0, 1)); E.append(float(e) - e0); F.append(f); rid.append(i)
        return items, np.array(E), np.concatenate(F), np.array(rid)


def huber(x, d): return torch.where(x.abs() < d, 0.5 * x ** 2 / d, x.abs() - 0.5 * d)


def cc_error(net, R, M, dtype, dev, training=False):
    """Signed errors (kcal/mol) of a list of reactions."""
    ks = list(dict.fromkeys(k for r in R for _, k in r["terms"])); pos = {k: i for i, k in enumerate(ks)}
    b = graph(net, [(M[k]["z"], M[k]["x"], M[k]["q"], M[k]["m"]) for k in ks], dtype, dev)
    e = interaction(net, b, training=training)[0].double() / KCAL
    C = torch.zeros(len(R), len(ks), dtype=torch.float64, device=dev)
    for i, r in enumerate(R):
        for c, k in r["terms"]: C[i, pos[k]] += c
    return C @ e - torch.tensor([r["ref"] for r in R], dtype=torch.float64, device=dev)


def main():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--data", required=True); A("--t1x"); A("--out", required=True); A("--steps", type=int, default=60000); A("--lr", type=float, default=2e-5)
    A("--train", choices=["last", "all"], default="all"); A("--ncc", type=int, default=4); A("--nt1x", type=int, default=4); A("--k", type=int, default=3)
    A("--wcc", type=float, default=1.0); A("--wf", type=float, default=1.0); A("--wanchor", type=float, default=0.5); A("--every", type=int, default=1000)
    A("--maxatoms", type=int, default=160); A("--holdout", nargs="*", default=SEALED); A("--seed", type=int, default=0); A("--valmax", type=int, default=400); a = p.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.float32; rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    net = load_foundation(device=dev).to(dtype); old = copy.deepcopy(net) if a.wanchor > 0 else None; aux = Aux().to(dev, dtype)
    for n, q in net.named_parameters():
        q.requires_grad_(q.is_floating_point() and not n.startswith("atomic_energies") and (a.train == "all" or n.startswith(("interactions.2", "products.2", "readouts"))))
    ps = [q for q in net.parameters() if q.requires_grad]; print(f"{sum(q.numel() for q in ps) / 1e6:.1f} M trainable parameters on {dev}", flush=True)
    opt = torch.optim.AdamW([dict(params=ps, lr=a.lr), dict(params=aux.parameters(), lr=1e-3)], weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 500, 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))) + 0.01))
    ema = [q.detach().clone() for q in ps]; step, best = 0, np.inf
    J = json.load(open(f"{a.data}/data.json")); M = J["mol"]; size = lambda r: sum(len(M[k]["z"]) for _, k in r["terms"])
    R = [r for r in J["rx"] if r["set"] not in a.holdout and size(r) <= a.maxatoms]
    sys.path.insert(0, os.path.dirname(__file__)); from train import groups_of, group_folds
    f = group_folds(groups_of(R, M), 10); tr = [r for r, i in zip(R, f) if i]; va = [r for r, i in zip(R, f) if not i][:a.valmax]
    sets = sorted({r["set"] for r in tr}); by = {s: [r for r in tr if r["set"] == s] for s in sets}
    w = np.array([len(by[s]) ** 0.5 for s in sets]); w /= w.sum(); print(f"{len(tr)} training and {len(va)} validation reactions from {len(sets)} sets", flush=True)
    ck = f"{a.out}/last.pt"
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=True); net.load_state_dict(c["net"]); aux.load_state_dict(c["aux"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"])
        ema, step, best = c["ema"], c["step"], c["best"]; print("resumed at step", step, flush=True)
    T = T1x(a.t1x, seed=a.seed + step) if a.t1x else None; t0 = time.time(); log = []

    def validate():
        keep = [q.detach().clone() for q in ps]
        with torch.no_grad():
            for q, e in zip(ps, ema): q.copy_(e)
            err = torch.cat([cc_error(net, va[i:i + 2], M, dtype, dev) for i in range(0, len(va), 2)]).abs()
        return err, keep

    while step < a.steps:
        opt.zero_grad(set_to_none=True); rec = {}
        rs = [by[sets[i]][rng.integers(len(by[sets[i]]))] for i in rng.choice(len(sets), a.ncc, p=w)]
        for r in rs:                                                                # one reaction at a time keeps memory flat
            l = a.wcc * huber(cc_error(net, [r], M, dtype, dev, training=True), 2.0).mean() / a.ncc; l.backward(); rec["cc"] = rec.get("cc", 0) + float(l)
        if T:
            it, E, F, rid = T.draw(a.nt1x, a.k); b = graph(net, it, dtype, dev); e, h = interaction(net, b, True, True); B = b["batch"]; n = len(it)
            fm = -torch.autograd.grad(e.sum(), b["positions"], create_graph=True)[0]; ea = aux(h, B, n)
            fa = -torch.autograd.grad(ea.sum(), b["positions"], create_graph=True)[0]; et = e + ea
            first = torch.tensor([int(np.where(rid == i)[0][0]) for i in rid], device=dev); Et = torch.tensor(E, dtype=dtype, device=dev)
            le = huber((et - et[first] - (Et - Et[first])) / KCAL, 2.0).mean(); lf = huber(fm + fa - torch.tensor(F, dtype=dtype, device=dev), 0.1).mean() * 10
            l = 0.2 * le + a.wf * lf; rec["t1xE"], rec["t1xF"] = float(le), float(lf)
            if old is not None:
                b0 = graph(net, it, dtype, dev); e0, _ = interaction(old, b0, True); f0 = -torch.autograd.grad(e0.sum(), b0["positions"])[0]
                an = huber(fm - f0, 0.1).mean() * 10; l = l + a.wanchor * an; rec["anchor"] = float(an)
            l.backward()
        gn = torch.nn.utils.clip_grad_norm_(ps + list(aux.parameters()), 10.0)
        if torch.isfinite(gn): opt.step()
        sch.step(); step += 1; d = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for e, q in zip(ema, ps): e.mul_(d).add_(q, alpha=1 - d)
        log.append(rec)
        if step % 50 == 0 or step == a.steps:
            print(step, {k: round(float(np.mean([r[k] for r in log if k in r])), 3) for k in rec}, f"{(time.time() - t0) / len(log):.2f} s/step", flush=True)
        if step % a.every == 0 or step == a.steps:
            err, keep = validate(); v = float(huber(err, 2.0).mean()); print(f"step {step} validation MAE {err.mean():.3f}  median {err.median():.3f}  max {err.max():.1f} kcal/mol", flush=True)
            if v < best: best = v; torch.save({k: x.cpu() for k, x in net.state_dict().items()}, f"{a.out}/finetuned.pt")
            with torch.no_grad():
                for q, s in zip(ps, keep): q.copy_(s)
            torch.save(dict(net=net.state_dict(), aux=aux.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), ema=ema, step=step, best=best), ck + ".tmp"); os.replace(ck + ".tmp", ck)
    print(f"done; best weights in {a.out}/finetuned.pt. Next: export RXNFORGE_FINETUNED={a.out}/finetuned.pt, then prepare.py and train.py")


if __name__ == "__main__": main()
