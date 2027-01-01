import argparse
import json
import math
import os

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import params
from coordinates import Chart
from flow import AutoregressiveFlow
from observable import (bootstrap, ess_fraction, independence_metropolis, log_mean,
                        normalized, pareto_k, rdf)
from potential import Hamiltonian
from system import System
from train import load_data, target_weights


def write_xyz(path, x):
    with open(path, "w") as fh:
        for i, frame in enumerate(x):
            fh.write(f"{frame.shape[0] * 12}\nFrame {i}\n")
            for mol in frame.tolist():
                for a, r in enumerate(mol):
                    fh.write(f"{'C' if a < 6 else 'H'} {r[0]:.5f} {r[1]:.5f} {r[2]:.5f}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="run")
    p.add_argument("--data", default="data.pt")
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--weights", default="checkpoint.pt", help="checkpoint.pt or best.pt")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = args.device

    ck = torch.load(os.path.join(args.run, "checkpoint.pt"), map_location=device, weights_only=False)
    system = System(ck["config"]["n_molecules"], ck["box"])
    chart = Chart(system).to(device)
    chart.load(ck["chart"])
    flow = AutoregressiveFlow(**ck["config"]).to(device).eval()
    if args.weights == "best.pt":
        flow.load_state_dict(torch.load(os.path.join(args.run, "best.pt"), map_location=device))
    else:
        flow.load_state_dict(ck["ema"])
    H = Hamiltonian(system, device)
    beta = 1.0 / (params.k_B * ck["T"])

    with torch.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                        enabled=device.startswith("cuda")):
        v, x, lw = target_weights(flow, chart, H, beta, args.n, args.chunk)

    data, x_train, x_md, U_md = load_data(args.data)
    U = H.energy(x, chunk=64)
    finite = torch.isfinite(lw)
    U = torch.where(finite, U, torch.zeros_like(U))
    w = normalized(lw)

    U_est, U_err = bootstrap(U[:, None], lw)
    # replica/block means give the MD error bar free of time correlation
    blocks = torch.stack([b.mean() for b in U_md.chunk(20)])
    report = {
        "samples": args.n,
        "valid_fraction": float(finite.double().mean()),
        "ess_fraction": ess_fraction(lw),
        "pareto_k": pareto_k(lw),
        "max_weight": float(w.max()),
        "metropolis_acceptance": independence_metropolis(lw)[1],
        "log_Z": float(log_mean(lw)) + math.lgamma(system.n_molecules),
        "U_flow_reweighted": [float(U_est), float(U_err)],
        "U_md": [float(U_md.mean()), float(blocks.std() / math.sqrt(len(blocks)))],
    }
    for key, value in report.items():
        print(f"{key:24s} {value}")
    if not report["pareto_k"] < 0.7:
        print("WARNING: weight tail too heavy, reweighted averages are not converged")

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, pair in zip(ax.flat, ("com", "CC", "CH", "HH")):
        r, g_q = rdf(x, system.box, pair)
        r, g_md = rdf(x_md[::max(1, len(x_md) // 4000)].to(device), system.box, pair)
        g_w, g_err = bootstrap(g_q, lw)
        r = r.cpu()
        a.plot(r, g_md.mean(0).cpu(), "k", label="MD")
        a.plot(r, g_q.mean(0).cpu(), "--", label="flow")
        a.errorbar(r, g_w.cpu(), g_err.cpu(), fmt=".", label="reweighted")
        a.set_title(f"g(r) {pair}")
        a.set_xlabel("r (A)")
        a.legend()

    a = ax[1, 1]
    lo, hi = float(U_md.min() - 2 * U_md.std()), float(U_md.max() + 4 * U_md.std())
    bins = torch.linspace(lo, hi, 60).tolist()
    a.hist(U_md.numpy(), bins, density=True, histtype="step", color="k", label="MD")
    a.hist(U[finite].cpu().numpy(), bins, density=True, histtype="step", label="flow")
    a.hist(U.cpu().numpy(), bins, weights=w.cpu().numpy(), density=True, histtype="step", label="reweighted")
    a.set_xlabel("U (kcal/mol)")
    a.legend()

    a = ax[1, 2]
    lwf = lw[finite]
    a.hist((lwf - lwf.max()).cpu().numpy(), 60)
    a.set_yscale("log")
    a.set_xlabel("log w - max log w")
    fig.tight_layout()
    fig.savefig(os.path.join(args.run, "evaluation.png"), dpi=200)

    with open(os.path.join(args.run, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    idx = torch.multinomial(w, min(1000, args.n), replacement=True)
    write_xyz(os.path.join(args.run, "samples.xyz"), x[idx])
    torch.save({"x": x.cpu().float(), "log_w": lw.cpu(), "U": U.cpu()}, os.path.join(args.run, "samples.pt"))
