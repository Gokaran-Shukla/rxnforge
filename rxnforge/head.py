"""Reaction head with a failure guard. For one species, in kcal/mol:

  d = E[MACE-OMol] - E[g-xTB] - (sum of element offsets + charge offset)      mismatch of the two parents
  E = E[g-xTB] + offsets + s(d) * ( (1 - a) d + sum over atoms of the learned correction )

s(d) falls smoothly from 1 to 0 between T1 and T2: where MACE-OMol collapses (some small cations, by up to 200
kcal/mol) the model hands over to g-xTB. The correction is a sparse Gaussian process on MACE-OMol's per-atom
features, trained on coupled-cluster reaction energies and barriers only."""
import numpy as np
import torch

T1, T2 = 15.0, 25.0


def guard(d, n_atoms, xp=np):
    """s(d) and ds/dd. The window widens slowly for molecules above 40 atoms, whose healthy mismatch grows."""
    f = max(1.0, (n_atoms / 40) ** 0.5) if np.isscalar(n_atoms) else np.maximum(1.0, (n_atoms / 40) ** 0.5)
    u = np.clip((np.abs(d) / f - T1) / (T2 - T1), 0, 1)
    return 1 - u ** 3 * (10 - 15 * u + 6 * u ** 2), -30 * u ** 2 * (1 - u) ** 2 / (T2 - T1) / f * np.sign(d)


def kernel(h, z, eh, ez, zeta):
    """Normalised polynomial kernel between atoms of the same element, zero otherwise."""
    return (h @ z.T).clamp(min=0) ** zeta * (eh[:, None] == ez[None])


class Head(torch.nn.Module):
    """Buffers: mu, P (feature whitening), z, ez (inducing atoms), w (weights), a (g-xTB share), off (offsets: 120 elements, charge)."""

    def __init__(self, mu, P, z, ez, w, a, off, zeta=2.0, meta=None):
        super().__init__()
        for n, v in dict(mu=mu, P=P, z=z, w=w, a=a, off=off).items():
            self.register_buffer(n, torch.as_tensor(np.array(v), dtype=torch.float64))
        self.register_buffer("ez", torch.as_tensor(np.array(ez), dtype=torch.long))
        self.zeta, self.meta = float(zeta), meta or {}

    def project(self, h):
        y = (h - self.mu) @ self.P
        return y / y.norm(dim=1, keepdim=True).clamp(min=1e-9)

    def forward(self, h, numbers):
        """Learned correction in kcal/mol, before the guard."""
        return (kernel(self.project(h), self.z, numbers, self.ez, self.zeta).sum(0) @ self.w)[0]

    def save(self, f):
        s = {k: (v.float() if k in ("mu", "P", "z") else v).contiguous().clone() for k, v in self.state_dict().items()}
        torch.save(dict(state=s, zeta=self.zeta, meta=self.meta), f)

    @classmethod
    def load(cls, f):
        d = torch.load(f, map_location="cpu", weights_only=True); s = d["state"]
        return cls(s["mu"], s["P"], s["z"], s["ez"], s["w"], s["a"], s["off"], d["zeta"], d["meta"])
