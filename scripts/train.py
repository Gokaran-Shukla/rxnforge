"""Step 2: python scripts/train.py data weights_new     (a few minutes on 2 CPU cores)
Trains on BH9 + W1-SN2-BH only, prints 5-fold grouped cross-validation, writes the ensemble, then scores the other sets."""
import json, os, sys
import numpy as np, torch
import scipy.sparse as sp
from scipy.spatial.distance import pdist
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rxnforge.head import Head

H = 627.509474; TRAIN = ("BH9", "BH9RE", "SN2")
D, ZETA, LAM, NIND = 128, 2, 10.0, 1200            # chosen by grouped cross-validation on the training sets


def group_folds(G, k):
    n = np.bincount(G); load = np.zeros(k); f = np.zeros(len(n), int)
    for g in np.argsort(-n): f[g] = load.argmin(); load[f[g]] += n[g]
    return f[G]


class Data:
    def __init__(self, d):
        J = json.load(open(f"{d}/data.json")); F = np.load(f"{d}/features.npz"); self.rx, self.mol = J["rx"], J["mol"]
        keys = sorted(self.mol); kid = {k: i for i, k in enumerate(keys)}; n = [len(self.mol[k]["z"]) for k in keys]
        self.X = np.concatenate([F[k.replace("/", "|")] for k in keys]).astype(np.float32)
        self.Z = np.concatenate([self.mol[k]["z"] for k in keys]); self.a = np.repeat(np.arange(len(keys)), n); self.nm = len(keys)
        C = sp.lil_matrix((len(self.rx), len(keys)))
        for i, r in enumerate(self.rx):
            for c, k in r["terms"]: C[i, kid[k]] += c
        self.C = C.tocsr(); E = np.array([J["E"][k] for k in keys]); d_ = H * (self.C @ E)
        ref = np.array([r["ref"] for r in self.rx]); self.mace, self.gxtb = d_[:, 0] - ref, d_[:, 1] - ref
        self.dg = d_[:, 1] - d_[:, 0]; self.S = np.array([r["set"] for r in self.rx])

    def groups(self):
        """Reactions that share any sizeable species (same composition, charge and distance pattern) stay together."""
        par = {}
        def find(x):
            par.setdefault(x, x)
            while par[x] != x: x = par[x]
            return x
        lab = []
        for r in self.rx:
            if r["set"] == "SN2":
                t = [k for c, k in r["terms"] if c > 0][0].split("/")[1]; lab.append(("sn2", *sorted(t.split("_")[1].split("-")[:3]))); find(lab[-1]); continue
            me = ("id", r["terms"][0][1].rstrip("TSPR123")); lab.append(me); find(me)
            for _, k in r["terms"]:
                m = self.mol[k]
                if len(m["z"]) > 9:
                    q = np.round(np.sort(pdist(np.array(m["x"]))), 1)[::len(m["z"]) // 6]
                    par[find((tuple(sorted(m["z"])), m["q"], m["m"], tuple(q)))] = find(me)
        roots = [find(l) for l in lab]; u = {g: i for i, g in enumerate(dict.fromkeys(roots))}; return np.array([u[g] for g in roots])


def fit(d, tr, seed=0, it=6, hub=3.0):
    rng = np.random.default_rng(seed); sub = np.where(np.isin(d.a, np.unique(d.C[tr].indices)))[0]
    s = rng.choice(sub, min(8000, len(sub)), False); mu = d.X[s].mean(0).astype(float); Q = d.X[s] - mu
    P = np.linalg.eigh(Q.T @ Q)[1][:, ::-1][:, :D]; h = (d.X - mu) @ P; h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9
    z, n = np.unique(d.Z[sub], return_counts=True); f = np.sqrt(n) / np.sqrt(n).sum()
    ind = np.concatenate([rng.choice(sub[d.Z[sub] == a], int(min(b, max(min(b, 30), NIND * c))), False) for a, b, c in zip(z, n, f)])
    hz, ez = h[ind], d.Z[ind]; Phi = np.zeros((len(d.rx), len(ind)))
    for a in np.unique(ez):
        i, j = np.where(d.Z == a)[0], np.where(ez == a)[0]
        Phi[:, j] = d.C @ (sp.csr_matrix((np.ones(len(i)), (d.a[i], np.arange(len(i)))), shape=(d.nm, len(i))) @ np.clip(h[i] @ hz[j].T, 0, None) ** ZETA)
    e, U = np.linalg.eigh(np.clip(hz @ hz.T, 0, None) ** ZETA * (ez[:, None] == ez[None])); k = e > 1e-5 * e.max(); T = U[:, k] / np.sqrt(e[k])
    A = np.c_[Phi @ T, d.dg / 3]; X, y = A[tr], -d.mace[tr]; w = np.ones(len(tr))
    for _ in range(it):                                                   # Huber-type reweighting against outliers
        b = np.linalg.solve((X.T * w) @ X + LAM * np.eye(X.shape[1]), (X.T * w) @ y); w = np.minimum(1, hub / np.maximum(abs(y - X @ b), 1e-9))
    return A @ b, Head(mu.copy(), P.copy(), hz.copy(), ez.copy(), (T @ b[:-1])[:, None], np.array(b[-1] / 3), ZETA)


def report(d, p, names):
    for s in names:
        i = d.S == s
        if i.any(): print(f"{s:9s} n={i.sum():5d}  RxnForge {abs(d.mace + p)[i].mean():.2f}  MACE-OMol {abs(d.mace[i]).mean():.2f}  g-xTB {abs(d.gxtb[i]).mean():.2f}")


if __name__ == "__main__":
    d = Data(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    tr = np.where(np.isin(d.S, TRAIN))[0]; G = np.unique(d.groups()[tr], return_inverse=True)[1]; f = group_folds(G, 5); p = np.full(len(d.rx), np.nan)
    for k in range(5): p[tr[f == k]] = fit(d, tr[f != k])[0][tr[f == k]]
    print("grouped 5-fold cross-validation, MAE in kcal/mol"); report(d, p, TRAIN)
    rng = np.random.default_rng(7); ug = np.unique(G); P = []
    for s in range(8):
        a = tr if s == 0 else tr[np.isin(G, rng.choice(ug, int(.85 * len(ug)), False))]; q, h = fit(d, a, s); P.append(q); h.save(f"{out}/head_{s}.pt")
    print("sets not used in training"); report(d, np.mean(P, 0), [s for s in dict.fromkeys(d.S) if s not in TRAIN])
