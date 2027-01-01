import argparse
import copy
import math
import os
import time

import torch

import params
from coordinates import Chart
from flow import AutoregressiveFlow
from observable import ess_fraction, normalized, pareto_k
from potential import Hamiltonian
from system import System, wrap_molecules


def load_data(path):
    d = torch.load(path, weights_only=False)
    x, U = d["x"], d["U"]
    # hold out whole replicas so validation is independent of training
    if x.shape[1] > 1:
        n = max(1, x.shape[1] // 10)
        train, val = x[:, :-n], x[:, -n:]
        U_val = U[:, -n:]
    else:
        n = max(1, len(x) // 10)
        train, val = x[:-n - n // 2], x[-n:]
        U_val = U[-n:]
    return d, train.flatten(0, 1), val.flatten(0, 1), U_val.flatten()


class Augment:
    # exact symmetries of the Hamiltonian: cube group, ring relabelling, choice of anchor

    def __init__(self, system, device):
        self.ops = system.cubic_group().to(device)
        self.perms = system.relabelings().to(device)
        self.mass = system.mass.to(device)
        self.box = system.box

    def __call__(self, x):
        x = x.double()
        B, M = x.shape[:2]
        g = self.ops[torch.randint(48, (B,), device=x.device)]
        x = torch.einsum("bmaj,bij->bmai", x, g)
        perm = self.perms[torch.randint(12, (B, M), device=x.device)]
        x = torch.gather(x, 2, perm[..., None].expand_as(x))
        anchor = torch.rand(B, M, device=x.device).argsort(1)
        x = torch.gather(x, 1, anchor[..., None, None].expand_as(x))
        return wrap_molecules(x, self.mass, self.box)


def target_weights(flow, chart, H, beta, n, chunk):
    # draw from the flow and weigh against exp(-beta U)
    out = [[], [], []]
    for i in range(0, n, chunk):
        v, logq = flow.sample(min(chunk, n - i))
        x, log_jac, valid = chart.from_flow(v)
        U = H.energy(x, chunk=64)
        lw = -beta * U + log_jac - logq.double()
        lw = torch.where(valid & torch.isfinite(lw), lw, torch.full_like(lw, -math.inf))
        for store, value in zip(out, (v, x, lw)):
            store.append(value)
    return [torch.cat(t) for t in out]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.pt")
    p.add_argument("--out", default="run")
    p.add_argument("--steps", type=int, default=100000, help="maximum likelihood steps on MD data")
    p.add_argument("--refine", type=int, default=2000, help="energy-based rounds")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--refine_lr", type=float, default=3e-5)
    p.add_argument("--pool", type=int, default=2048)
    p.add_argument("--pool_steps", type=int, default=8)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--bins", type=int, default=16)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = args.device
    cuda = device.startswith("cuda")
    os.makedirs(args.out, exist_ok=True)

    data, x_train, x_val, U_val = load_data(args.data)
    system = System(data["n_molecules"], data["box"])
    beta = 1.0 / (params.k_B * data["T"])
    H = Hamiltonian(system, device)
    chart = Chart(system).to(device)
    augment = Augment(system, device)
    x_train = x_train.to(device)

    flow = AutoregressiveFlow(system.n_molecules, args.d_model, args.layers, args.heads, args.bins).to(device)
    ema = copy.deepcopy(flow).eval()
    opt = torch.optim.AdamW(flow.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=cuda)

    path = os.path.join(args.out, "checkpoint.pt")
    step, rounds, best = 0, 0, math.inf
    if args.resume and os.path.exists(path):
        ck = torch.load(path, map_location=device, weights_only=False)
        flow.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        chart.load(ck["chart"])
        step, rounds, best = ck["step"], ck["rounds"], ck["best"]
    else:
        idx = torch.randperm(len(x_train))[:20000]
        lam = chart.fit(augment(x_train[idx.to(device)]))
        print(f"internal mode amplitudes (A): {lam[0].sqrt():.3f} ... {lam[-1].sqrt():.4f}")

    print(f"{len(x_train)} training and {len(x_val)} validation configurations, {flow.n} coordinates, "
          f"{sum(t.numel() for t in flow.parameters()) / 1e6:.1f} M parameters on {device}")
    log_prob = torch.compile(flow.log_prob) if args.compile else flow.log_prob

    torch.manual_seed(1)
    x_fixed = augment(x_val[torch.randperm(len(x_val))[:2048]].to(device))
    v_val, jac_val, ok_val = chart.to_flow(x_fixed)
    torch.manual_seed(args.seed + step + 1)

    def autocast():
        return torch.autocast("cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda)

    def update(loss, lr):
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()

    def average(decay):
        with torch.no_grad():
            for a, b in zip(ema.parameters(), flow.parameters()):
                a.lerp_(b, 1 - decay)

    def save():
        torch.save({"model": flow.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "chart": chart.state(), "config": flow.config, "box": system.box, "T": data["T"],
                    "step": step, "rounds": rounds, "best": best}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def validate():
        # exact NLL per atom, configurational, in the atomic coordinates
        with torch.no_grad():
            logq = torch.cat([ema.log_prob(c) for c in v_val.split(args.batch)])
        return float(-(logq.double() - jac_val)[ok_val].mean() / system.n_atoms)

    # stage 1 : forward KL on equilibrium data
    t0 = time.time()
    while step < args.steps:
        i = torch.randint(len(x_train), (args.batch,), device=device)
        v, jac, ok = chart.to_flow(augment(x_train[i]))
        with autocast():
            loss = -log_prob(v)[ok].mean()
        warm = min(1.0, (step + 1) / 2000)
        lr = args.lr * warm * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        update(loss, lr)
        step += 1
        average(min(args.ema, step / (step + 10)))
        if step % args.every == 0 or step == args.steps:
            nll = validate()
            flag = ""
            if nll < best:
                best, flag = nll, "*"
                torch.save(ema.state_dict(), os.path.join(args.out, "best.pt"))
            save()
            print(f"step {step:7d}  loss {loss.item():9.3f}  val nll/atom {nll:.5f}{flag}  lr {lr:.1e}  "
                  f"{time.time() - t0:7.0f} s", flush=True)

    # stage 2 : weighted forward KL under the target, using the energy
    #     E_p[-log q] = sum_i w_i (-log q(v_i)),  v_i ~ q ,  w_i ~ exp(-beta U)/q  truncated (Ionides)
    while rounds < args.refine:
        flow.eval()
        with autocast():
            v, x, lw = target_weights(flow, chart, H, beta, args.pool, args.batch)
        w = normalized(lw)
        w = torch.minimum(w, w.mean() * math.sqrt(len(w)))
        w = w / w.sum()
        flow.train()
        lr = args.refine_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * rounds / args.refine)))
        for k in range(args.pool_steps):
            i = torch.multinomial(w, args.batch // 2, replacement=True)
            vq, jac, okq = chart.to_flow(augment(x[i]))
            j = torch.randint(len(x_train), (args.batch // 2,), device=device)
            vd, jac, okd = chart.to_flow(augment(x_train[j]))
            with autocast():
                loss = -0.5 * (log_prob(vq)[okq].mean() + log_prob(vd)[okd].mean())
            update(loss, lr)
            average(0.99)
        rounds += 1
        if rounds % 20 == 0 or rounds == args.refine:
            save()
            print(f"round {rounds:5d}  ESS {ess_fraction(lw):.4f}  pareto k {pareto_k(lw):.2f}  "
                  f"val nll/atom {validate():.5f}", flush=True)

    torch.save(ema.state_dict(), os.path.join(args.out, "best.pt"))
    save()
