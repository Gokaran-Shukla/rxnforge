"""Reaction head: a sparse Gaussian-process correction on per-atom foundation-model features.

E(R) = (1 - a) E_foundation + a E_gxtb + sum_i  sum_m  k_{s_i}(h_i, z_m) w_m      (energies in kcal/mol here)

It is trained on reaction energies and barriers only: total energies never enter, so the reference level
(coupled cluster) does not have to match the foundation model's DFT level. Every term is differentiable in R."""
import numpy as np
import torch


def kernel(h, z, eh, ez, zeta):
    """Normalised polynomial kernel between atoms of the same element, zero otherwise."""
    return (h @ z.T).clamp(min=0) ** zeta * (eh[:, None] == ez[None])


class Head(torch.nn.Module):
    """Buffers: mu, P (feature whitening), z, ez (inducing atoms), w (weights, k x n_members), a (g-xTB share)."""

    def __init__(self, mu, P, z, ez, w, a, zeta=2.0, meta=None):
        super().__init__()
        for n, v in dict(mu=mu, P=P, z=z, w=w, a=a).items():
            self.register_buffer(n, torch.as_tensor(np.asarray(v), dtype=torch.float64))
        self.register_buffer("ez", torch.as_tensor(np.asarray(ez), dtype=torch.long))
        self.zeta, self.meta = float(zeta), meta or {}

    def project(self, h):
        y = (h - self.mu) @ self.P
        return y / y.norm(dim=1, keepdim=True).clamp(min=1e-9)

    def forward(self, h, numbers):
        """Per-member correction energies in kcal/mol, shape (n_members,)."""
        return kernel(self.project(h), self.z, numbers, self.ez, self.zeta).sum(0) @ self.w

    def save(self, f):
        torch.save(dict(state=self.state_dict(), zeta=self.zeta, meta=self.meta), f)

    @classmethod
    def load(cls, f):
        d = torch.load(f, map_location="cpu", weights_only=True); s = d["state"]
        return cls(s["mu"], s["P"], s["z"], s["ez"], s["w"], s["a"], d["zeta"], d["meta"])
