import argparse
import math
import time

import torch

import params
from integrator import BAOAB
from observable import autocorrelation_time
from potential import Hamiltonian
from system import System, make_whole, wrap_molecules


def lattice(system, n_replicas, device):
    # FCC centres with independent random orientations
    M, L = system.n_molecules, system.box
    cells = math.ceil((M / 4) ** (1 / 3) - 1e-9)
    basis = torch.tensor([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]], dtype=torch.float64)
    n = torch.arange(cells, dtype=torch.float64)
    sites = (torch.cartesian_prod(n, n, n).reshape(-1, 1, 3) + basis).reshape(-1, 3) * L / cells
    centres = sites[:M]
    R = torch.linalg.qr(torch.randn(n_replicas, M, 3, 3, dtype=torch.float64))[0]
    R = R * torch.sign(torch.linalg.det(R))[..., None, None]
    x = centres[None, :, None] + system.b0 @ R.transpose(-1, -2)
    return x.float().to(device)


def minimize(H, x, n_iter=500, max_step=0.02):
    for i in range(n_iter):
        f, U = H.forces(x)
        x = x + (1e-4 * f).clamp(-max_step, max_step)
    return x


def simulate(args, device):
    system = System(args.n_molecules)
    H = Hamiltonian(system, device)
    mass = system.mass.float().to(device)
    print(f"{system.n_atoms} atoms, box {system.box:.3f} A, r_cut {system.r_cut:.3f} A, "
          f"alpha {H.alpha:.3f} 1/A, {len(H.k)} k-vectors")

    x = minimize(H, lattice(system, args.replicas, device))
    hot = BAOAB(H, args.dt, args.gamma, args.T_melt)
    md = BAOAB(H, args.dt, args.gamma, params.T)
    v = hot.thermal_velocity(x)
    f = H.forces(x)[0]
    x, v, f = hot.run(x, v, f, args.melt)
    x, v, f = md.run(x, v, f, args.equil)

    frames, energies = [], []
    t0 = time.time()
    for i in range(args.frames):
        x, v, f = md.run(x, v, f, args.stride)
        x = wrap_molecules(x, mass, system.box)
        U = H.energy(x.double(), chunk=64)
        ke = 0.5 * (mass[:, None] * v * v).sum((1, 2, 3)) / params.accel_unit
        T_inst = 2 * ke.mean() / (3 * system.n_atoms * params.k_B)
        if not torch.isfinite(U).all():
            raise RuntimeError("integration blew up, reduce --dt")
        frames.append(x.cpu())
        energies.append(U.cpu())
        if i % max(1, args.frames // 20) == 0:
            print(f"frame {i:5d}  <U> {U.mean():10.2f}  std {U.std():7.2f}  T {T_inst:6.1f}  {time.time() - t0:7.0f} s",
                  flush=True)
    return system, torch.stack(frames), torch.stack(energies)


def read_xyz(path, n_molecules, box, skip, device):
    # trajectory written by md_sim
    system = System(n_molecules, box)
    if system.r_cut < params.r_cut:
        raise ValueError("md_sim uses r_cut = 6 A, it needs box >= 12 A to match this Hamiltonian")
    frames = []
    with open(path) as fh:
        while True:
            line = fh.readline()
            if not line.strip():
                break
            n = int(line)
            if n != system.n_atoms:
                raise ValueError(f"trajectory has {n} atoms, expected {system.n_atoms}")
            fh.readline()
            frames.append([[float(a) for a in fh.readline().split()[1:4]] for i in range(n)])
    x = torch.tensor(frames[skip:], dtype=torch.float64)
    x = make_whole(x.reshape(len(x), n_molecules, 12, 3), box)
    bond = (x[:, :, 1] - x[:, :, 0]).norm(dim=-1)
    if (bond - params.r_CC).abs().max() > 0.4:
        raise ValueError("atom ordering or box size does not match the trajectory")
    x = wrap_molecules(x, system.mass, box).float()
    U = Hamiltonian(system, device).energy(x.double().to(device), chunk=64).cpu()
    return system, x[:, None], U[:, None]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_molecules", type=int, default=8)
    p.add_argument("--replicas", type=int, default=256)
    p.add_argument("--frames", type=int, default=1000)
    p.add_argument("--stride", type=int, default=400)
    p.add_argument("--melt", type=int, default=10000)
    p.add_argument("--equil", type=int, default=40000)
    p.add_argument("--T_melt", type=float, default=600.0)
    p.add_argument("--dt", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--out", default="data.pt")
    p.add_argument("--xyz", help="import an md_sim trajectory instead of simulating")
    p.add_argument("--box", type=float, help="box length of the imported trajectory")
    p.add_argument("--skip", type=int, default=0, help="equilibration frames to drop on import")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    if args.xyz:
        system, x, U = read_xyz(args.xyz, args.n_molecules, args.box, args.skip, args.device)
    else:
        system, x, U = simulate(args, args.device)

    half = len(U) // 2
    drift = float((U[half:].mean() - U[:half].mean()) / U.std())
    tau = autocorrelation_time(U)
    print(f"<U> = {U.mean():.3f} +- {U.std():.3f} kcal/mol")
    print(f"autocorrelation time of U: {tau:.2f} frames ; independent samples ~ {U.numel() / (2 * tau):.0f}")
    print(f"half-to-half drift: {drift:+.3f} std  {'(equilibrate longer)' if abs(drift) > 0.1 else '(stationary)'}")
    torch.save({"x": x, "U": U, "box": system.box, "n_molecules": system.n_molecules, "T": params.T}, args.out)
    print(f"wrote {args.out}")
