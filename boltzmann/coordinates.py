import math

import torch

# Each molecule is written as  x_a = c + R (b0_a + d_a)  in its Eckart frame,
#     sum m_a d_a = 0 ,   sum m_a b0_a x d_a = 0
# so (c, R, d) are 3 + 3 + 30 coordinates with volume element
#     d^36 x  ~  |det K|  d^3c  dHaar(R)  d^30 eta ,   K = sum m_a [ (b0_a.y_a) 1 - y_a b0_a^T ]
# K > 0 is the domain where the Eckart frame is unique.

TINY = 1e-7


def quaternion_from_matrix(R):
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    a = R[..., 2, 1] - R[..., 1, 2]
    b = R[..., 0, 2] - R[..., 2, 0]
    c = R[..., 1, 0] - R[..., 0, 1]
    d = R[..., 1, 0] + R[..., 0, 1]
    e = R[..., 0, 2] + R[..., 2, 0]
    f = R[..., 2, 1] + R[..., 1, 2]
    cand = torch.stack([
        torch.stack([1 + m00 + m11 + m22, a, b, c], -1),
        torch.stack([a, 1 + m00 - m11 - m22, d, e], -1),
        torch.stack([b, d, 1 - m00 + m11 - m22, f], -1),
        torch.stack([c, e, f, 1 - m00 - m11 + m22], -1)], -2)
    best = cand.diagonal(dim1=-1, dim2=-2).argmax(-1)
    q = torch.gather(cand, -2, best[..., None, None].expand(best.shape + (1, 4))).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def matrix_from_quaternion(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def haar_from_quaternion(q):
    # (u, phi, alpha) in the unit cube, uniform for Haar measure on SO(3); q and -q coincide
    w, x, y, z = q.unbind(-1)
    t1 = torch.atan2(w, x)
    t2 = torch.atan2(y, z)
    u = y * y + z * z
    phi = torch.remainder(t1 / math.pi, 1.0)
    alpha = torch.remainder((t2 - t1) / (2 * math.pi), 1.0)
    return torch.stack([u, phi, alpha], -1)


def quaternion_from_haar(h):
    u, phi, alpha = h.unbind(-1)
    u = u.clamp(TINY * 1e-3, 1 - TINY * 1e-3)
    t1 = math.pi * phi
    t2 = t1 + 2 * math.pi * alpha
    a, b = torch.sqrt(1 - u), torch.sqrt(u)
    return torch.stack([a * torch.sin(t1), a * torch.cos(t1), b * torch.sin(t2), b * torch.cos(t2)], -1)


def ordered_positions(s):
    # s in [0,1]^(n) -> sorted x in [0,1]; uniform s gives the order statistics of an ideal gas
    n = s.shape[-1]
    m = torch.arange(n, 0, -1, dtype=s.dtype, device=s.device)
    t = (1 - s).clamp_min(TINY)
    log_rem = torch.cumsum(torch.log(t) / m, -1)
    x = -torch.expm1(log_rem)
    prev = torch.cat([torch.zeros_like(log_rem[..., :1]), log_rem[..., :-1]], -1)
    logdet = (prev - torch.log(m) + (1.0 / m - 1.0) * torch.log(t)).sum(-1)
    return x, logdet


def ordered_inverse(x):
    n = x.shape[-1]
    m = torch.arange(n, 0, -1, dtype=x.dtype, device=x.device)
    rem = (1 - x).clamp_min(1e-12)
    prev = torch.cat([torch.ones_like(rem[..., :1]), rem[..., :-1]], -1)
    return (1 - (rem / prev).clamp(0, 1) ** m).clamp(0, 1 - TINY)


class Chart:
    # configuration <-> flow variables v (batch, 36 M - 3)
    # molecule 0 anchors the translation, the others are ordered along x relative to it

    def __init__(self, system):
        self.M = system.n_molecules
        self.box = system.box
        self.b0 = system.b0.clone()
        self.mass = system.mass.clone()

        A = self.b0.shape[0]
        e = torch.eye(3, dtype=torch.float64)
        T = e.repeat(A, 1)
        rot = torch.stack([torch.linalg.cross(e[k].expand(A, 3), self.b0).reshape(-1) for k in range(3)], 1)
        constraint = self.mass.repeat_interleave(3)[:, None] * torch.cat([T, rot], 1)
        U = torch.linalg.svd(constraint, full_matrices=True)[0]
        self.Q = U[:, 6:]

        K0 = self.cross_inertia(self.b0)
        full = torch.cat([T, rot, self.Q], 1)
        self.log_c = float(torch.linalg.slogdet(full)[1] - torch.linalg.slogdet(K0)[1]) + math.log(8 * math.pi ** 2)

        # quasi-harmonic whitening  eta = mu + W z
        self.mu = torch.zeros(30, dtype=torch.float64)
        self.W = torch.eye(30, dtype=torch.float64)
        self.W_inv = torch.eye(30, dtype=torch.float64)
        self.log_W = 0.0

    def to(self, device):
        for name in ("b0", "mass", "Q", "mu", "W", "W_inv"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def state(self):
        return {"mu": self.mu.cpu(), "W": self.W.cpu()}

    def load(self, state):
        self.mu = state["mu"].to(self.b0.device)
        self.W = state["W"].to(self.b0.device)
        self.W_inv = torch.linalg.inv(self.W)
        self.log_W = float(torch.linalg.slogdet(self.W)[1])

    def fit(self, x):
        eta = self.rigid_decomposition(x.double())[2].reshape(-1, 30)
        mu = eta.mean(0)
        lam, E = torch.linalg.eigh(torch.cov(eta.T))
        lam, E = lam.flip(0), E.flip(1)
        self.load({"mu": mu, "W": E * lam.clamp_min(1e-10).sqrt()})
        return lam

    def cross_inertia(self, y):
        b = self.mass[:, None] * self.b0
        eye = torch.eye(3, dtype=y.dtype, device=y.device)
        return (y * b).sum((-1, -2))[..., None, None] * eye - y.transpose(-1, -2) @ b

    def rigid_decomposition(self, x):
        m = self.mass[:, None]
        c = (x * m).sum(-2) / self.mass.sum()
        r = x - c[..., None, :]
        U, S, Vt = torch.linalg.svd(r.transpose(-1, -2) @ (m * self.b0))
        sign = torch.ones_like(S)
        sign[..., 2] = torch.sign(torch.linalg.det(U @ Vt))
        R = (U * sign[..., None, :]) @ Vt
        d = r @ R - self.b0
        return c, R, d.flatten(-2) @ self.Q

    def jacobian(self, y, logdet_order):
        K = self.cross_inertia(y)
        sym = 0.5 * (K + K.transpose(-1, -2))
        valid = (torch.linalg.eigvalsh(sym.detach())[..., 0] > 0).all(-1)
        per_mol = torch.linalg.slogdet(K)[1] + self.log_c + self.log_W + 3 * math.log(self.box)
        return per_mol.sum(-1) + logdet_order, valid

    def to_flow(self, x):
        x = x.double()
        c, R, eta = self.rigid_decomposition(x)
        s = torch.remainder((c - c[:, :1]) / self.box, 1.0)
        order = torch.argsort(s[:, 1:, 0], dim=1) + 1
        order = torch.cat([order.new_zeros(len(s), 1), order], 1)
        take = torch.arange(len(x), device=x.device)[:, None]
        s, R, eta = s[take, order], R[take, order], eta[take, order]

        h = haar_from_quaternion(quaternion_from_matrix(R))
        z = (eta - self.mu) @ self.W_inv.T
        pos = s.clone()
        pos[:, 1:, 0] = ordered_inverse(s[:, 1:, 0])
        logdet_order = ordered_positions(pos[:, 1:, 0])[1]

        y = self.b0 + (eta @ self.Q.T).reshape(R.shape[:2] + (-1, 3))
        log_jac, valid = self.jacobian(y, logdet_order)
        v = torch.cat([pos, h, z], -1).flatten(1)[:, 3:]
        return v, log_jac, valid

    def from_flow(self, v, anchor=None):
        v = v.double()
        B = v.shape[0]
        if anchor is None:
            anchor = torch.rand(B, 3, dtype=v.dtype, device=v.device)
        v = torch.cat([v.new_zeros(B, 3), v], 1).reshape(B, self.M, 36)
        pos, h, z = v[..., :3], v[..., 3:6], v[..., 6:]

        x_rel, logdet_order = ordered_positions(pos[:, 1:, 0])
        first = torch.cat([pos[:, :1, 0], x_rel], 1)
        s = torch.cat([first[..., None], pos[..., 1:]], -1)
        c = torch.remainder(anchor[:, None] + s, 1.0) * self.box

        R = matrix_from_quaternion(quaternion_from_haar(h))
        eta = self.mu + z @ self.W.T
        y = self.b0 + (eta @ self.Q.T).reshape(B, self.M, -1, 3)
        x = c[..., None, :] + y @ R.transpose(-1, -2)
        log_jac, valid = self.jacobian(y, logdet_order)
        return x, log_jac, valid
