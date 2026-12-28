"""Score saved head weights on every set in a data folder: python scripts/evaluate.py data rxnforge/weights
Sets the weights were trained on are marked; their errors are fitting errors, not predictions."""
import glob, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__)); from train import Data, Head, SEALED, report
d = Data(sys.argv[1]); X = torch.as_tensor(d.X, dtype=torch.float64); Z = torch.as_tensor(d.Z); P = []
for f in sorted(glob.glob(sys.argv[2] + "/head_*.pt")):
    h = Head.load(f); c = np.zeros(d.nm)
    with torch.no_grad():
        for i in range(0, len(Z), 5000):
            y = (h.project(X[i:i + 5000]) @ h.z.T).clamp(min=0) ** h.zeta * (Z[i:i + 5000, None] == h.ez[None]); np.add.at(c, d.a[i:i + 5000], (y @ h.w)[:, 0].numpy())
    P.append(d.Cs @ c + float(h.a) * d.share)
print("trained on (fit quality only)"); report(d, np.mean(P, 0), [s for s in dict.fromkeys(d.S) if s not in SEALED]); print("never trained on"); report(d, np.mean(P, 0), SEALED)
