"""Thermochemistry, TST rate constants with tunnelling, and mass-action kinetics for transient species."""
import numpy as np
from scipy.integrate import solve_ivp, quad

KB, HP, R, NA = 1.380649e-23, 6.62607015e-34, 8.31446261815324, 6.02214076e23
C, AMU, EV, KJ = 2.99792458e10, 1.66053906660e-27, 1.602176634e-19, 96.48533212   # eV -> kJ/mol
KCALMOL = 4.184


def gibbs(energy_eV, freqs_cm, masses, positions, mult=1, sigma=1, T=298.15, c0=None, p=101325.0, w0=100.0,
          rotors=(), elec=None):
    """RRHO free energy in kJ/mol, with Grimme's quasi-RRHO entropy for low modes (w0, cm^-1).

    freqs_cm: the reaction coordinate of a saddle (below -50) is skipped; tiny negative values are
    numerical noise in floppy modes and count as real, so pass the full list.
    c0: standard concentration in mol/L; None means an ideal gas at pressure p.
    rotors: internal rotations replacing the lowest real modes, as (I_reduced [amu A^2], barrier [kJ/mol], fold).
    elec: low electronic states as (degeneracy, energy in cm^-1), e.g. OH radical [(2, 0), (2, 139.2)]; replaces mult."""
    E = energy_eV * KJ; b = 1 / (KB * T); m = np.asarray(masses) * AMU; x = np.asarray(positions) * 1e-10
    V = KB * T / p if c0 is None else 1 / (c0 * 1e3 * NA)
    S = R * (np.log((2 * np.pi * m.sum() * KB * T / HP ** 2) ** 1.5 * V) + 2.5) 
    H = 2.5 * R * T
    ge, ee = np.array(elec if elec else [(mult, 0.0)], float).T; pe = ge * np.exp(-HP * C * ee * b); qe = pe.sum(); ue = NA * HP * C * (pe @ ee) / qe
    H += ue; S += R * np.log(qe) + ue / T
    if len(m) > 1:
        r = x - (m[:, None] * x).sum(0) / m.sum()
        I = np.linalg.eigvalsh((m[:, None, None] * ((r ** 2).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None])).sum(0))
        th = HP ** 2 / (8 * np.pi ** 2 * KB)
        if I[0] < 1e-4 * I[2]:
            S += R * (np.log(T / (sigma * th / I[2])) + 1); H += R * T
        else:
            S += R * (np.log(np.sqrt(np.pi * T ** 3 / np.prod(th / I)) / sigma) + 1.5); H += 1.5 * R * T
        w = np.array([max(abs(f), 5.0) for f in freqs_cm if f > -50]); w = np.sort(w)[len(rotors):]; hv = HP * C * w; y = hv * b
        H += (NA * hv * (0.5 + 1 / np.expm1(y))).sum()
        Sv = R * (y / np.expm1(y) - np.log(-np.expm1(-y)))
        mu = HP / (8 * np.pi ** 2 * C * w); Bav = I.mean(); mu = mu * Bav / (mu + Bav)
        Sr = R * (0.5 + 0.5 * np.log(8 * np.pi ** 3 * mu * KB * T / HP ** 2))
        d = 1 / (1 + (w0 / w) ** 4); S += (d * Sv + (1 - d) * Sr).sum()
    for I_red, V0, n in rotors:
        e = rotor_levels(I_red, V0, n); q = np.exp(-(e - e[0]) * 1e3 / (R * T)); u = (q @ (e - e[0])) / q.sum()
        H += (e[0] + u) * 1e3; S += R * np.log(q.sum() / n) + u * 1e3 / T
    return E + (H - T * S) / 1e3


def rotor_levels(I_red, V0, n, size=150):
    """Energy levels (kJ/mol) of a hindered rotor, V = V0/2 (1 - cos n phi), in a plane-wave basis."""
    m = np.arange(-size, size + 1); B = HP ** 2 / (8 * np.pi ** 2 * I_red * AMU * 1e-20) * NA / 1e3
    H = np.diag(B * m ** 2 + V0 / 2).astype(float); i = np.arange(len(m) - n); H[i, i + n] = H[i + n, i] = -V0 / 4
    return np.linalg.eigvalsh(H)


def reduced_inertia(atoms, i, j, group):
    """Reduced moment (amu A^2) for turning the atoms in group against the rest about the axis i-j."""
    x, m = atoms.positions, atoms.get_masses(); a = x[j] - x[i]; a = a / np.linalg.norm(a); r = x - x[i]
    d2 = ((r - np.outer(r @ a, a)) ** 2).sum(1); g = np.zeros(len(m), bool); g[list(group)] = True
    A, B = (m * d2)[g].sum(), (m * d2)[~g].sum(); return A * B / (A + B)


def wigner(nu_imag, T):
    return 1 + (HP * C * abs(nu_imag) / (KB * T)) ** 2 / 24


def eckart(nu_imag, Vf, Vr, T):
    """Eckart tunnelling factor. Vf, Vr: zero-point-corrected barriers (kJ/mol) from each side."""
    Vf, Vr = Vf * 1e3 / NA, Vr * 1e3 / NA
    if min(Vf, Vr) <= 0: return 1.0
    hv = HP * C * abs(nu_imag); a1, a2 = 2 * np.pi * Vf / hv, 2 * np.pi * Vr / hv
    q = 1 / (a1 ** -0.5 + a2 ** -0.5)

    def P(E):
        xi = E / Vf
        A = 2 * q * np.sqrt(a1 * xi) ; B = 2 * q * np.sqrt(max((xi - 1) * a1 + a2, 0))
        D = 2 * np.sqrt(abs(a1 * a2 - 4 * np.pi ** 2 / 16))
        if max(A + B, D) > 300: return 1 / (1 + np.exp(np.clip(D - A - B, -700, 700)))
        cd = np.cosh(D) if a1 * a2 > np.pi ** 2 / 4 else np.cos(D)
        return 1 - (np.cosh(A - B) + cd) / (np.cosh(A + B) + cd)
    E0 = max(0.0, Vf - Vr); kT = KB * T; top = Vf + 30 * kT
    pts = [v for v in (Vf,) if E0 < v < top]
    I = quad(lambda E: P(E) * np.exp(-(E - Vf) / kT) / kT, E0, top, points=pts, limit=400)[0]
    return float(I + np.exp(-(top - Vf) / kT))


def tst(dG, T=298.15, kappa=1.0, c0=1.0, order=1):
    """Eyring rate constant from an activation free energy (kJ/mol) at standard concentration c0 (mol/L).
    Units: s^-1 for order 1, L mol^-1 s^-1 for order 2."""
    return kappa * KB * T / HP * np.exp(-dG * 1e3 / (R * T)) * c0 ** (1 - order)


def diffusion_limit(T=298.15, eta=8.9e-4):
    """Smoluchowski limit for equal spheres in a solvent of viscosity eta (Pa s), in L mol^-1 s^-1."""
    return 8 * R * T / (3 * eta) * 1e3


class Network:
    """Mass-action kinetics. add(["A","B"], ["C"], kf, kr); run(c0, t_end) gives every concentration in time,
    so short-lived radicals, ions and complexes show up with their peak and lifetime."""
    def __init__(self): self.rx, self.sp = [], []

    def add(self, reac, prod, kf, kr=0.0):
        for s in (*reac, *prod):
            if s not in self.sp: self.sp.append(s)
        self.rx.append((reac, prod, kf, kr)); return self

    def rhs(self, c):
        i = {s: k for k, s in enumerate(self.sp)}; d = np.zeros(len(c))
        for a, b, kf, kr in self.rx:
            v = kf * np.prod([c[i[s]] for s in a]) - kr * np.prod([c[i[s]] for s in b])
            for s in a: d[i[s]] -= v
            for s in b: d[i[s]] += v
        return d

    def run(self, c0, t_end, n=400, t0=1e-15):
        y = np.array([c0.get(s, 0.0) for s in self.sp]); t = np.r_[0, np.logspace(np.log10(t0), np.log10(t_end), n)]
        s = solve_ivp(lambda _, c: self.rhs(c), (0, t_end), y, "BDF", t_eval=t, rtol=1e-8, atol=1e-14 * max(y.max(), 1e-12))
        if not s.success: raise RuntimeError(s.message)
        return s.t, dict(zip(self.sp, s.y))
