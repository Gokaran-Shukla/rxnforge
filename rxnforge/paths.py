"""Reaction paths: climbing-image NEB, saddle refinement (P-RFO), IRC, and stationary points on the way."""
import numpy as np
from ase.optimize import BFGS, FIRE
from ase.units import kcal, mol
from ase.mep import NEB
from ase.build import minimize_rotation_and_translation

KCAL = kcal / mol


def optimize(atoms, calc, fmax=0.01, steps=1000):
    a = atoms.copy(); a.calc = calc()
    BFGS(a, logfile=None, maxstep=0.1).run(fmax=fmax, steps=steps)
    a.info["converged"] = bool(np.linalg.norm(a.get_forces(), axis=1).max() < fmax * 1.01)
    return a


def hessian(atoms, h=0.005):
    """Central finite differences of the forces, symmetrised (eV/A^2)."""
    a = atoms.copy(); a.calc = atoms.calc
    x0 = a.positions.copy(); n = x0.size; H = np.zeros((n, n))
    for i in range(n):
        for s in (1, -1):
            x = x0.copy().ravel(); x[i] += s * h
            a.positions = x.reshape(-1, 3)
            H[i] -= s * a.get_forces().ravel() / (2 * h)
    return 0.5 * (H + H.T)


def _tr_rot(x, w):
    """Orthonormal translations and rotations; w = sqrt(mass) for mass-weighted coordinates, else ones."""
    c = (x * (w ** 2)[:, None]).sum(0) / (w ** 2).sum(); r = x - c; v = []
    for k in range(3):
        e = np.zeros(3); e[k] = 1
        v.append((np.tile(e, (len(x), 1)) * w[:, None]).ravel())
        v.append((np.cross(e, r) * w[:, None]).ravel())
    u, s, _ = np.linalg.svd(np.array(v).T, full_matrices=False)
    return u[:, s > 1e-4 * s.max()]


def vibrations(atoms, H=None):
    """Harmonic wavenumbers (cm^-1), imaginary ones negative, translations and rotations projected out."""
    H = hessian(atoms) if H is None else H
    m = atoms.get_masses(); w = np.sqrt(m)
    Hm = H / np.repeat(w, 3)[:, None] / np.repeat(w, 3)[None]
    B = _tr_rot(atoms.positions, w); P = np.eye(len(Hm)) - B @ B.T
    e, V = np.linalg.eigh(P @ Hm @ P)
    keep = np.argsort(abs(np.einsum("ij,ij->j", B.T @ V, B.T @ V)))[:len(e) - B.shape[1]]
    keep = np.sort(keep)
    return np.sign(e[keep]) * np.sqrt(abs(e[keep])) * 521.4709, V[:, keep]


def neb(r, p, calc, n=9, fmax=0.05, steps=400):
    """Climbing-image NEB between two optimised minima with the same atom order."""
    r, p = r.copy(), p.copy(); minimize_rotation_and_translation(r, p)
    im = [r] + [r.copy() for _ in range(n)] + [p]
    for a in im: a.calc = calc()
    b = NEB(im, k=1.0, climb=False, method="improvedtangent", allow_shared_calculator=True)
    b.interpolate("idpp")
    FIRE(b, logfile=None).run(fmax=0.3, steps=steps // 2)
    b.climb = True
    FIRE(b, logfile=None).run(fmax=fmax, steps=steps)
    return im


def saddle(atoms, calc, fmax=0.01, steps=150, trust=0.12, mode=None):
    """P-RFO saddle search with a numerical start Hessian and Bofill updates."""
    a = atoms.copy(); a.calc = calc(); H = hessian(a)
    g = -a.get_forces().ravel(); one = np.ones(len(a))
    for it in range(steps):
        if np.linalg.norm(g.reshape(-1, 3), axis=1).max() < fmax: break
        B = _tr_rot(a.positions, one); P = np.eye(len(H)) - B @ B.T
        e, V = np.linalg.eigh(P @ H @ P + 1e3 * B @ B.T); f = V.T @ (P @ g)
        k = 0 if mode is None else int(np.argmax(abs(V.T @ mode))); mode = V[:, k]
        lp = 0.5 * (e[k] + np.sqrt(e[k] ** 2 + 4 * f[k] ** 2))
        o = np.arange(len(e)) != k
        A = np.zeros((o.sum() + 1,) * 2); A[:-1, :-1] = np.diag(e[o]); A[-1, :-1] = A[:-1, -1] = f[o]
        ln = np.linalg.eigvalsh(A)[0]
        s = np.zeros(len(e)); s[k] = -f[k] / (e[k] - lp); s[o] = -f[o] / (e[o] - ln)
        dx = V @ s; nrm = abs(dx).max()
        if nrm > trust: dx *= trust / nrm
        a.positions += dx.reshape(-1, 3); g1 = -a.get_forces().ravel()
        xi = g1 - g - H @ dx; d2 = dx @ dx
        ms = np.outer(xi, xi) / (xi @ dx) if abs(xi @ dx) > 1e-12 else 0
        psb = (np.outer(xi, dx) + np.outer(dx, xi)) / d2 - (dx @ xi) * np.outer(dx, dx) / d2 ** 2
        phi = (xi @ dx) ** 2 / ((xi @ xi) * d2 + 1e-30)
        H = H + phi * ms + (1 - phi) * psb; g = g1
        if it % 25 == 24: H = hessian(a)
    a.info["converged"] = bool(np.linalg.norm(g.reshape(-1, 3), axis=1).max() < fmax * 1.01)
    return a


def irc(ts, calc, step=0.06, npts=120):
    """Mass-weighted steepest descent from a saddle, both ways. Returns [(images, energies), (images, energies)]."""
    a = ts.copy(); a.calc = calc(); w = np.repeat(np.sqrt(a.get_masses()), 3)
    _, V = vibrations(a); q0 = a.positions.ravel() * w; e0 = a.get_potential_energy(); out = []
    for sgn in (1, -1):
        b = ts.copy(); b.calc = calc(); q = q0 + sgn * 0.1 * V[:, 0]; im, en = [ts.copy()], [e0]; h = step
        for _ in range(npts):
            b.positions = (q / w).reshape(-1, 3); e = b.get_potential_energy()
            if e > en[-1] + 1e-6 and len(en) > 2:      # overshoot: shorten the step
                h *= 0.5; q = qold - h * ghat
                if h < 2e-3: break
                continue
            im.append(b.copy()); en.append(e)
            gq = -b.get_forces().ravel() / w; gn = np.linalg.norm(gq)
            if gn < 2e-3: break
            qold, ghat = q, gq / gn
            # midpoint predictor keeps the path from zig-zagging in the valley
            b.positions = ((q - 0.5 * h * ghat) / w).reshape(-1, 3); gm = -b.get_forces().ravel() / w
            ghat = gm / (np.linalg.norm(gm) + 1e-12); q = q - h * ghat
        out.append((im, np.array(en)))
    return out


def fragments(atoms, scale=1.3):
    """Covalently connected pieces, as sorted lists of atom indices."""
    from ase.data import covalent_radii as cr
    z = atoms.numbers; D = atoms.get_all_distances(); n = len(z)
    A = D < scale * (cr[z][:, None] + cr[z][None]); seen, out = set(), []
    for i in range(n):
        if i in seen: continue
        st, c = [i], {i}
        while st:
            for j in np.where(A[st.pop()])[0]:
                if j not in c: c.add(int(j)); st.append(int(j))
        seen |= c; out.append(sorted(c))
    return out


def profile(r, p, calc, **kw):
    """Whole workflow. The two IRC ends are optimised; an end made of several fragments that lies below
    the separated species is a transient (pre- or post-reactive) complex."""
    im = neb(r, p, calc, **kw); e = [a.get_potential_energy() for a in im]; k = int(np.argmax(e[1:-1])) + 1
    ts = saddle(im[k], calc); f, _ = vibrations(ts)
    ends = [optimize(b[0][-1], calc) for b in irc(ts, calc)]
    if ends[0].get_all_distances().ravel() @ r.get_all_distances().ravel() < 0: ends.reverse()
    d = [np.abs(x.get_all_distances() - r.get_all_distances()).sum() for x in ends]
    if d[0] > d[1]: ends.reverse()
    et = ts.get_potential_energy()
    return dict(neb=im, neb_energies=e, ts=ts, freqs=f, n_imag=int((f < -20).sum()), left=ends[0], right=ends[1],
                barrier_fwd=(et - ends[0].get_potential_energy()) / KCAL,
                barrier_rev=(et - ends[1].get_potential_energy()) / KCAL,
                left_is_complex=len(fragments(ends[0])) > 1, right_is_complex=len(fragments(ends[1])) > 1)
