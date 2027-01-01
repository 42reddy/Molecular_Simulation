"""Independent NumPy evaluation of the potential energy of test_config.txt.

It shares no code with the engine and uses a different Ewald splitting (alpha = 0.45,
r_cut = 12 Å, |n| <= 18), so agreement checks the electrostatics as a whole rather than
one choice of parameters. Lennard-Jones keeps the engine's 10 Å cutoff.
"""
import numpy as np
from scipy.special import erf, erfc

L, KE = 31.8, 332.0636
lines = open("test_config.txt").read().split("\n")
engine = float(lines[0])
X = np.array([[float(v) for v in line.split()] for line in lines[1:] if line])
nmol = len(X) // 12

# one molecule's topology
ring = [(c, (c + 1) % 6) for c in range(6)]
bonds = ring + [(c, 6 + c) for c in range(6)]
nbr = [[] for _ in range(12)]
for a, b in bonds:
    nbr[a].append(b)
    nbr[b].append(a)
sep = np.full((12, 12), 99)
for i in range(12):
    front, seen = [i], {i}
    for depth in range(1, 8):
        front = [n for a in front for n in nbr[a] if n not in seen]
        for n in front:
            sep[i, n] = min(sep[i, n], depth)
            seen.add(n)
scale = np.where(sep <= 2, 0.0, np.where(sep == 3, 0.5, 1.0))
np.fill_diagonal(scale, 0.0)

sig = np.array([3.55] * 6 + [2.50] * 6)
eps = np.array([0.070] * 6 + [0.030] * 6)
q = np.array([-0.115] * 6 + [0.115] * 6)
S, E = (sig[:, None] + sig[None]) / 2, np.sqrt(np.outer(eps, eps))
Q = KE * np.outer(q, q)


def mic(d):
    return d - L * np.round(d / L)


M = X.reshape(nmol, 12, 3)
alpha, rc = 0.45, 12.0
e_lj = e_real = 0.0
for a in range(nmol):
    d = mic(M[a:][:, None] - M[a][None, :, None])          # (molecules b >= a, i, j, 3)
    r = np.linalg.norm(d, axis=-1)
    w = np.ones_like(r)
    w[0] = np.triu(scale, 1)                               # intramolecular pairs once
    r[0][np.tril_indices(12)] = 1e9
    x = (S / r) ** 6
    e_lj += (w * 4 * E * (x * x - x) * (r < 10.0)).sum()
    e_real += (w * Q * erfc(alpha * r) / r * (r < rc)).sum()
    # surplus of the reciprocal sum on excluded and 1-4 pairs
    i, j = np.triu_indices(12, 1)
    e_real -= ((1 - scale[i, j]) * Q[i, j] * erf(alpha * r[0, i, j]) / r[0, i, j]).sum() if False else 0.0
    ri = np.linalg.norm(mic(M[a][j] - M[a][i]), axis=-1)
    e_real -= ((1 - scale[i, j]) * Q[i, j] * erf(alpha * ri) / ri).sum()

charges = np.tile(q, nmol)
g = 2 * np.pi / L
kmax = 18
n = np.arange(-kmax, kmax + 1)
phase = [np.exp(1j * g * np.outer(n, X[:, d])) for d in range(3)]
e_recip = 0.0
for ix, nx in enumerate(n):
    if nx < 0:
        continue
    Sk = np.einsum("i,yi,zi->yz", charges * phase[0][ix], phase[1], phase[2], optimize=True)
    k2 = g * g * (nx ** 2 + n[:, None] ** 2 + n[None] ** 2)
    k2_safe = np.where(k2 == 0, 1.0, k2)
    term = np.exp(-k2 / (4 * alpha ** 2)) / k2_safe * np.abs(Sk) ** 2 * (k2 > 0)
    e_recip += (1 if nx == 0 else 2) * term.sum()
e_recip *= KE * 2 * np.pi / L ** 3
e_self = -KE * alpha / np.sqrt(np.pi) * (charges ** 2).sum()


def dihedral(p0, p1, p2, p3):
    F, G, H = mic(p0 - p1), mic(p1 - p2), mic(p3 - p2)
    A, B = np.cross(F, G), np.cross(H, G)
    return np.arccos(np.clip((A * B).sum(-1) / np.linalg.norm(A, axis=-1) / np.linalg.norm(B, axis=-1), -1, 1))


def angle(i, j, k):
    u, v = mic(M[:, i] - M[:, j]), mic(M[:, k] - M[:, j])
    c = (u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
    return np.arccos(np.clip(c, -1, 1))


e_bond = sum((400.0 * (np.linalg.norm(mic(M[:, a] - M[:, b]), axis=-1) - (1.40 if b < 6 else 1.09)) ** 2).sum()
             for a, b in bonds)
e_angle = e_tor = 0.0
for j in range(6):
    n1, n2, n3 = nbr[j]
    for i, k in ((n1, n2), (n1, n3), (n2, n3)):
        e_angle += (70.0 * (angle(i, j, k) - 2 * np.pi / 3) ** 2).sum()
    c1, c2 = [a for a in nbr[j] if a < 6]
    phi = dihedral(M[:, c1], M[:, c2], M[:, j], M[:, 6 + j])
    e_tor += (2.2 / 2 * (1 - np.cos(2 * phi))).sum()
for j, k in ring:
    for i in nbr[j]:
        for l in nbr[k]:
            if i != k and l != j:
                phi = dihedral(M[:, i], M[:, j], M[:, k], M[:, l])
                e_tor += (7.25 / 2 * (1 - np.cos(2 * phi))).sum()

total = e_lj + e_real + e_recip + e_self + e_bond + e_angle + e_tor
print(f"LJ {e_lj:.2f}  Coulomb {e_real + e_recip + e_self:.2f}  bond {e_bond:.2f}  angle {e_angle:.2f}  "
      f"torsion {e_tor:.2f}")
diff = abs(total - engine)
print(f"reference {total:.3f}  engine {engine:.3f}  difference {diff:.3f} kcal/mol  "
      f"{'PASS' if diff < 1.0 else 'FAIL'}")
