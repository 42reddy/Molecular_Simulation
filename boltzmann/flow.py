import math

import torch
import torch.nn.functional as F
from torch import nn

from coordinates import ordered_positions

LINE, UNIT, CIRCLE = 0, 1, 2
TAIL = 6.0


def spline(x, w, h, d, lo, hi, inverse=False):
    # monotone rational quadratic spline on [lo, hi] (Durkan et al. 2019); returns y, log dy/dx
    # (for inverse=True the log derivative is still that of the forward map)
    K = w.shape[-1]

    def knots(p):
        p = 1e-3 + (1 - 1e-3 * K) * F.softmax(p, -1)
        c = F.pad(torch.cumsum(p, -1), (1, 0))
        c = lo + (hi - lo) * c
        c[..., -1] = hi
        return c, c[..., 1:] - c[..., :-1]

    xk, dx = knots(w)
    yk, dy = knots(h)
    ref = yk if inverse else xk
    k = (torch.searchsorted(ref[..., 1:-1].contiguous(), x[..., None], right=True)).clamp(0, K - 1)

    def at(t):
        return t.gather(-1, k).squeeze(-1)

    x0, y0, wx, wy = at(xk[..., :-1]), at(yk[..., :-1]), at(dx), at(dy)
    d0, d1, s = at(d[..., :-1]), at(d[..., 1:]), wy / wx

    if inverse:
        e = x - y0
        a = wy * (s - d0) + e * (d0 + d1 - 2 * s)
        b = wy * d0 - e * (d0 + d1 - 2 * s)
        c = -s * e
        t = (2 * c / (-b - torch.sqrt((b * b - 4 * a * c).clamp_min(0)))).clamp(0, 1)
    else:
        t = ((x - x0) / wx).clamp(0, 1)

    u = t * (1 - t)
    den = s + (d0 + d1 - 2 * s) * u
    num = d1 * t * t + 2 * s * u + d0 * (1 - t) * (1 - t)
    logd = 2 * torch.log(s) + torch.log(num) - 2 * torch.log(den)
    if inverse:
        return x0 + t * wx, logd
    return y0 + wy * (s * t * t + d0 * u) / den, logd


def transform(x, p, kind, K, inverse=False):
    # one coordinate of one kind; p holds widths, heights, K+1 slopes, shift
    w, h = p[..., :K], p[..., K:2 * K]
    d = 1e-3 + F.softplus(p[..., 2 * K:3 * K + 1] + math.log(math.expm1(1 - 1e-3)))
    shift = torch.sigmoid(p[..., 3 * K + 1]) - 0.5

    if kind == LINE:
        d = torch.cat([torch.ones_like(d[..., :1]), d[..., 1:-1], torch.ones_like(d[..., :1])], -1)
        inside = x.abs() < TAIL
        y, logd = spline(x.clamp(-TAIL, TAIL), w, h, d, -TAIL, TAIL, inverse)
        return torch.where(inside, y, x), torch.where(inside, logd, torch.zeros_like(logd))
    if kind == UNIT:
        return spline(x.clamp(0, 1), w, h, d, 0.0, 1.0, inverse)

    d = torch.cat([d[..., :-1], d[..., :1]], -1)
    if inverse:
        y, logd = spline(x.clamp(0, 1), w, h, d, 0.0, 1.0, True)
        return torch.remainder(y - shift, 1.0), logd
    return spline(torch.remainder(x + shift, 1.0), w, h, d, 0.0, 1.0)


class Block(nn.Module):
    def __init__(self, d, heads, n_layers):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        for layer in (self.out, self.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * n_layers))

    def forward(self, x, cache=None, t=0):
        B, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if cache is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            cache[0][:, :, t:t + 1], cache[1][:, :, t:t + 1] = k, v
            a = F.scaled_dot_product_attention(q, cache[0][:, :, :t + 1], cache[1][:, :, :t + 1])
        x = x + self.out(a.transpose(1, 2).reshape(B, n, d))
        return x + self.mlp(self.n2(x))


class AutoregressiveFlow(nn.Module):
    # q(v) = prod_t base(f_t(v_t ; v_<t)) |df_t/dv_t| , exact, one scalar per step
    # base is uniform for compact coordinates and normal for the internal modes

    def __init__(self, n_molecules, d_model=256, n_layers=8, n_heads=8, n_bins=16, n_freq=8):
        super().__init__()
        self.config = dict(n_molecules=n_molecules, d_model=d_model, n_layers=n_layers,
                           n_heads=n_heads, n_bins=n_bins, n_freq=n_freq)
        self.M, self.K = n_molecules, n_bins

        kind = torch.tensor([UNIT, CIRCLE, CIRCLE, UNIT, CIRCLE, CIRCLE] + [LINE] * 30).repeat(n_molecules)[3:]
        self.register_buffer("kind", kind)
        self.register_buffer("comp", torch.arange(36).repeat(n_molecules)[3:])
        self.register_buffer("mol", torch.arange(n_molecules).repeat_interleave(36)[3:])
        self.register_buffer("freq", 2 * math.pi * torch.arange(1, n_freq + 1).float())
        x_slots = torch.arange(1, n_molecules) * 36 - 3
        self.register_buffer("x_slots", x_slots)
        self.n = len(kind)

        self.value = nn.Linear(2 * (1 + 2 * n_freq), d_model)
        self.start = nn.Parameter(torch.zeros(d_model))
        self.comp_emb = nn.Embedding(36, d_model)
        self.mol_emb = nn.Embedding(n_molecules, d_model)
        for e in (self.comp_emb, self.mol_emb):
            nn.init.normal_(e.weight, std=0.1)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, n_layers) for i in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Parameter(torch.zeros(36, d_model, 3 * n_bins + 2))

    def features(self, v, aux, kind):
        def fourier(t):
            a = t[..., None] * self.freq
            return torch.cat([t[..., None], torch.sin(a), torch.cos(a)], -1)

        line = kind == LINE
        t = torch.where(line, v / (2 * TAIL) + 0.5, v)
        s = torch.where(line, v / (2 * TAIL) + 0.5, aux)
        return torch.cat([fourier(t), fourier(s)], -1)

    def physical(self, v):
        # ordered tokens carry s; show the network the actual relative position as well
        if self.M == 1:
            return v
        aux = v.clone()
        aux[:, self.x_slots] = ordered_positions(v[:, self.x_slots])[0]
        return aux

    def params_from(self, h, comp):
        h = self.norm(h).float()
        if h.dim() == 2:
            return h @ self.head[comp]
        out = h.new_zeros(h.shape[:2] + (self.head.shape[-1],))
        for c in range(36):
            where = (comp == c).nonzero().squeeze(1)
            if len(where):
                out[:, where] = h[:, where] @ self.head[c]
        return out

    def log_prob(self, v):
        v = v.float()
        f = self.value(self.features(v, self.physical(v), self.kind))
        x = torch.cat([self.start.expand(len(v), 1, -1), f[:, :-1].float()], 1)
        x = x + self.comp_emb(self.comp) + self.mol_emb(self.mol)
        for block in self.blocks:
            x = block(x)
        p = self.params_from(x, self.comp).float()

        logq = v.new_zeros(len(v))
        for kind in (LINE, UNIT, CIRCLE):
            where = (self.kind == kind).nonzero().squeeze(1)
            y, logd = transform(v[:, where], p[:, where], kind, self.K)
            if kind == LINE:
                logd = logd - 0.5 * y * y - 0.5 * math.log(2 * math.pi)
            logq = logq + logd.sum(1)
        return logq

    def sample(self, n):
        with torch.no_grad():
            device = self.start.device
            d, H = self.config["d_model"], self.config["n_heads"]
            caches = [[torch.zeros(n, H, self.n, d // H, device=device) for i in range(2)] for b in self.blocks]
            v = torch.zeros(n, self.n, device=device)
            logq = torch.zeros(n, device=device)
            inp = self.start.expand(n, 1, -1)
            log_rem = torch.zeros(n, device=device)

            for t in range(self.n):
                kind, comp, mol = int(self.kind[t]), int(self.comp[t]), int(self.mol[t])
                x = inp + self.comp_emb.weight[comp] + self.mol_emb.weight[mol]
                for block, cache in zip(self.blocks, caches):
                    cache[0] = cache[0].to(x.dtype) if t == 0 else cache[0]
                    cache[1] = cache[1].to(x.dtype) if t == 0 else cache[1]
                    x = block(x, cache, t)
                p = self.params_from(x[:, 0], comp).float()

                noise = torch.randn(n, device=device) if kind == LINE else torch.rand(n, device=device)
                vt, logd = transform(noise, p, kind, self.K, inverse=True)
                if kind == LINE:
                    logd = logd - 0.5 * noise * noise - 0.5 * math.log(2 * math.pi)
                v[:, t] = vt
                logq += logd

                aux = vt
                if comp == 0:
                    m = self.M - mol
                    log_rem = log_rem + torch.log((1 - vt).clamp_min(1e-7)) / m
                    aux = -torch.expm1(log_rem)
                kind_t = torch.full_like(vt, kind, dtype=torch.long)
                inp = self.value(self.features(vt, aux, kind_t))[:, None]
            return v, logq
