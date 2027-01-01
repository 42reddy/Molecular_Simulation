"""Compare a finished run with measured properties of liquid benzene near 298 K.

    python tests/validate_run.py runs/corrected

Intermolecular energy and diffusion are recomputed from trajectory.xyz, independently of the
engine's own observables. Energy: molecule-pair sum of LJ (with tail correction) and Coulomb
between neutral molecules, cut off at 12 Å between centres. Diffusion: Einstein fit to the
centre-of-mass MSD.
"""
import sys
from pathlib import Path

import numpy as np

L, KE, EQUIL = 31.8, 332.0636, 300
FRAME_PS = 70 * 0.001          # n_save * dt (1 fs)
run = Path(sys.argv[1])

lines = (run / "trajectory.xyz").read_text().split("\n")
n = int(lines[0])
frames = len(lines) // (n + 2)
X = np.array([[[float(v) for v in lines[f * (n + 2) + 2 + i].split()[1:4]] for i in range(n)]
              for f in range(EQUIL, frames)])
nmol = n // 12
M = X.reshape(len(X), nmol, 12, 3)
M = M - L * np.round((M - M[:, :, :1]) / L)
mass = np.array([12.0] * 6 + [1.008] * 6)
com = (M * mass[None, None, :, None]).sum(2) / mass.sum()

sig = np.array([3.55] * 6 + [2.50] * 6)
eps = np.array([0.070] * 6 + [0.030] * 6)
q = np.array([-0.115] * 6 + [0.115] * 6)
S, E, Q = (sig[:, None] + sig[None]) / 2, np.sqrt(np.outer(eps, eps)), KE * np.outer(q, q)


def intermolecular(f, rc=12.0):
    lj = coul = 0.0
    for i in range(nmol - 1):
        d = com[f, i + 1:] - com[f, i]
        shift = -L * np.round(d / L)
        near = np.linalg.norm(d + shift, axis=1) < rc
        B = M[f, i + 1:][near] + shift[near][:, None]
        r = np.linalg.norm(M[f, i][None, :, None] - B[:, None], axis=-1)
        x = (S / r) ** 6
        lj += (4 * E * (x * x - x)).sum()
        coul += (Q / r).sum()
    tail = -2 * np.pi * nmol * (nmol / L ** 3) * (4 * E * S ** 6).sum() / (3 * rc ** 3)
    return (lj + tail) / nmol, coul / nmol


energies = np.array([intermolecular(f) for f in range(0, len(X), 100)])
lj, coul = energies.mean(0)
print(f"intermolecular energy  {lj + coul:.2f} kcal/mol per molecule (LJ {lj:.2f}, Coulomb {coul:.2f})")
print(f"  implied heat of vaporisation {-(lj + coul) + 0.59:.2f} kcal/mol      measured 8.09")

d = np.diff(com, axis=0)
d -= L * np.round(d / L)
u = np.concatenate([np.zeros((1, nmol, 3)), np.cumsum(d, axis=0)])
u -= u.mean(axis=1, keepdims=True)                     # remove drift of the whole box
lags = np.arange(int(2 / FRAME_PS), int(15 / FRAME_PS), 10)
msd = np.array([((u[l:] - u[:-l]) ** 2).sum(-1).mean() for l in lags])
D = np.polyfit(lags * FRAME_PS, msd, 1)[0] / 6 * 1e-4   # Å^2/ps to cm^2/s
print(f"self-diffusion         {D * 1e5:.2f} e-5 cm^2/s (finite box, uncorrected)   measured 2.2")

C = M[:, :, :6]
centre = C.mean(2, keepdims=True)
normal = np.linalg.svd(C - centre)[2][:, :, 2]
off = np.abs(((M - centre) * normal[:, :, None]).sum(-1))
print(f"out-of-plane rms       C {np.sqrt((off[..., :6] ** 2).mean()):.3f} Å, "
      f"H {np.sqrt((off[..., 6:] ** 2).mean()):.3f} Å")

energy = np.loadtxt(run / "energy.dat", skiprows=1)
print(f"temperature            {energy[:, 4].mean():.1f} +- {energy[:, 4].std():.1f} K (target 298.15)")
half = len(energy) // 2
print(f"potential energy       first half {energy[:half, 2].mean():.0f}, second half {energy[half:, 2].mean():.0f} "
      f"kcal/mol (std {energy[:, 2].std():.0f})")
