import math

import torch

import params


def log_mean(lw):
    return torch.logsumexp(lw, 0) - math.log(len(lw))


def normalized(lw):
    return torch.softmax(lw, 0)


def ess_fraction(lw):
    # Kish effective sample size per sample
    return float(torch.exp(2 * torch.logsumexp(lw, 0) - torch.logsumexp(2 * lw, 0)) / len(lw))


def pareto_k(lw):
    # shape of the weight tail, Zhang-Stephens fit; k < 0.7 means the estimates are trustworthy
    n = len(lw)
    M = int(min(0.2 * n, 3 * math.sqrt(n)))
    finite = lw[torch.isfinite(lw)]
    if M < 5 or len(finite) <= M:
        return float("nan")
    top = torch.sort(finite - finite.max()).values[-M - 1:]
    x = torch.exp(top[1:]) - torch.exp(top[0])
    if x[-1] <= 0:
        return float("nan")
    quart = x[int(M / 4 + 0.5) - 1].clamp_min(1e-300)
    j = torch.arange(1, 31 + int(math.sqrt(M)), dtype=x.dtype, device=x.device)
    b = 1 / x[-1] + (1 - torch.sqrt(len(j) / (j - 0.5))) / (3 * quart)
    k = torch.log1p(-b[:, None] * x).mean(1)
    L = M * (torch.log(-b / k) - k - 1)
    b_hat = (b * torch.softmax(L, 0)).sum()
    k_hat = torch.log1p(-b_hat * x).mean()
    return float((k_hat * M + 5) / (M + 10))


def bootstrap(f, lw, n_boot=200):
    # f (samples, ...) ; self-normalised estimate and bootstrap standard error
    f = f.reshape(len(f), -1)
    est = normalized(lw) @ f
    reps = []
    for b in range(n_boot):
        i = torch.randint(len(lw), (len(lw),), device=lw.device)
        reps.append(normalized(lw[i]) @ f[i])
    return est, torch.stack(reps).std(0)


def independence_metropolis(lw):
    # flow as proposal: asymptotically exact chain, returns visited indices and acceptance
    lw = lw.cpu()
    u = torch.log(torch.rand(len(lw), dtype=lw.dtype))
    chain, cur, acc = [], int(torch.nonzero(torch.isfinite(lw))[0]), 0
    for i in range(len(lw)):
        if u[i] < lw[i] - lw[cur]:
            cur, acc = i, acc + 1
        chain.append(cur)
    return torch.tensor(chain), acc / len(lw)


def autocorrelation_time(a):
    # integrated autocorrelation time of a(frames, replicas), Sokal window
    n = len(a)
    d = a - a.mean()
    f = torch.fft.rfft(d, 2 * n, dim=0)
    c = torch.fft.irfft(f * f.conj(), 2 * n, dim=0)[:n].mean(1)
    c = c / torch.arange(n, 0, -1, device=a.device)
    tau = 0.5
    for t in range(1, n):
        tau += float(c[t] / c[0])
        if t > 5 * tau:
            break
    return tau


def rdf(x, box, pair, bins=60, chunk=256):
    # intermolecular g(r) for every configuration; pair in "CC", "CH", "HH", "com"
    M = x.shape[1]
    out = []
    r_max = 0.5 * box
    edges = torch.linspace(0, r_max, bins + 1, device=x.device, dtype=torch.float64)
    shell = 4.0 / 3.0 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    mass = torch.tensor([params.mass_C] * 6 + [params.mass_H] * 6, device=x.device, dtype=x.dtype)

    def select(c, kind):
        if kind == "com":
            return (c * mass[:, None]).sum(-2, keepdim=True) / mass.sum()
        return c[:, :, :6] if kind == "C" else c[:, :, 6:]

    kinds = ("com", "com") if pair == "com" else (pair[0], pair[1])
    for c in x.split(chunk):
        a, b = select(c, kinds[0]), select(c, kinds[1])
        na, nb = a.shape[2], b.shape[2]
        a, b = a.reshape(len(c), -1, 3), b.reshape(len(c), -1, 3)
        d = a[:, :, None] - b[:, None]
        d = d - box * torch.round(d / box)
        r = d.norm(dim=-1)
        other = torch.arange(M, device=x.device).repeat_interleave(na)[:, None] != \
            torch.arange(M, device=x.device).repeat_interleave(nb)[None]
        r = torch.where(other, r, torch.full_like(r, 2 * box)).reshape(len(c), -1)
        idx = torch.clamp((r / r_max * bins).long(), max=bins)
        h = torch.zeros(len(c), bins + 1, device=x.device, dtype=torch.float64)
        h.scatter_add_(1, idx, torch.ones_like(r, dtype=torch.float64))
        ideal = int(other.sum()) / box ** 3 * shell
        out.append(h[:, :bins] / ideal)
    return 0.5 * (edges[1:] + edges[:-1]), torch.cat(out)
