import math

import torch

import params


class Hamiltonian:
    # U = bonds + angles + LJ(shifted at r_cut) + Ewald Coulomb (conducting boundary)
    # x has shape (batch, molecules, 12, 3) with every molecule whole

    def __init__(self, system, device="cpu", alpha=None, n_max=None, sphere=True):
        self.system = system
        L, rc = system.box, system.r_cut
        self.alpha = alpha if alpha else params.ewald_alpha_rcut / rc
        kc = 2.0 * self.alpha * math.sqrt(-math.log(params.ewald_tol))
        n_max = n_max if n_max else math.ceil(kc * L / (2.0 * math.pi))

        # half of reciprocal space, k and -k contribute equally
        n = torch.arange(-n_max, n_max + 1)
        n = torch.cartesian_prod(n, n, n)
        first = torch.where(n[:, 0] != 0, n[:, 0], torch.where(n[:, 1] != 0, n[:, 1], n[:, 2]))
        k = 2.0 * math.pi / L * n[first > 0].double()
        if sphere:
            k = k[k.norm(dim=1) <= kc]
        k2 = (k * k).sum(1)
        self.k = k.to(device)
        self.a_k = (params.k_e * 4.0 * math.pi / L ** 3 * torch.exp(-k2 / (4.0 * self.alpha ** 2)) / k2).to(device)

        M, A = system.n_molecules, params.atoms_per_molecule
        q = system.charge.repeat(M)
        self.q = q.to(device)
        self.e_self = -params.k_e * self.alpha / math.sqrt(math.pi) * float((q * q).sum())

        mol = torch.arange(M).repeat_interleave(A)
        atom = torch.arange(A).repeat(M)
        i, j = torch.triu_indices(M * A, M * A, 1)
        same = mol[i] == mol[j]

        def pair_table(i, j):
            qq = params.k_e * q[i] * q[j]
            sig = 0.5 * (system.sigma[atom[i]] + system.sigma[atom[j]])
            eps = torch.sqrt(system.epsilon[atom[i]] * system.epsilon[atom[j]])
            return [t.to(device) for t in (i, j, qq, sig, eps)]

        self.inter = pair_table(i[~same], j[~same])
        self.intra = pair_table(i[same], j[same])
        self.s_intra = system.scaling[atom[i[same]], atom[j[same]]].to(device)

        sr6 = (self.inter[3] / rc) ** 6
        self.lj_shift = 4.0 * self.inter[4] * (sr6 * sr6 - sr6)
        self.coul_shift = math.erfc(self.alpha * rc) / rc

        self.bonds = torch.tensor(system.bonds, device=device)
        self.angles = torch.tensor(system.angles, device=device)
        self.r0 = torch.tensor([params.r_CC if j < 6 else params.r_CH for i, j in system.bonds],
                               dtype=torch.float64, device=device)

    def components(self, x):
        L, rc, t = self.system.box, self.system.r_cut, x.dtype
        B = x.shape[0]

        rij = x[..., self.bonds[:, 1], :] - x[..., self.bonds[:, 0], :]
        e_bond = (params.k_bond * (rij.norm(dim=-1) - self.r0.to(t)) ** 2).sum((-1, -2))

        u = x[..., self.angles[:, 0], :] - x[..., self.angles[:, 1], :]
        v = x[..., self.angles[:, 2], :] - x[..., self.angles[:, 1], :]
        theta = torch.atan2(torch.linalg.cross(u, v).norm(dim=-1), (u * v).sum(-1))
        e_angle = (params.k_angle * (theta - params.theta_0) ** 2).sum((-1, -2))

        r = x.reshape(B, -1, 3)

        # intermolecular: minimum image, truncated
        i, j, qq, sig, eps = self.inter
        d = r[:, j] - r[:, i]
        d = d - L * torch.round(d / L)
        r2 = (d * d).sum(-1).clamp_min(0.04)
        dist = r2.sqrt()
        inside = dist < rc
        sr6 = (sig.to(t) ** 2 / r2) ** 3
        zero = torch.zeros((), dtype=t, device=x.device)
        e_lj = torch.where(inside, 4.0 * eps.to(t) * (sr6 * sr6 - sr6) - self.lj_shift.to(t), zero).sum(-1)
        e_real = torch.where(inside, qq.to(t) * (torch.erfc(self.alpha * dist) / dist - self.coul_shift), zero).sum(-1)

        # intramolecular: direct distances; the erf part removes what reciprocal space counts
        i, j, qq, sig, eps = self.intra
        d = r[:, j] - r[:, i]
        r2 = (d * d).sum(-1).clamp_min(0.04)
        dist = r2.sqrt()
        s = self.s_intra.to(t)
        sr6 = (sig.to(t) ** 2 / r2) ** 3
        e_lj = e_lj + (s * 4.0 * eps.to(t) * (sr6 * sr6 - sr6)).sum(-1)
        e_real = e_real + (qq.to(t) * (s - torch.erf(self.alpha * dist)) / dist).sum(-1)

        # reciprocal space |S(k)|^2
        phase = r @ self.k.to(t).T
        q = self.q.to(t)[:, None]
        S_re = (q * torch.cos(phase)).sum(1)
        S_im = (q * torch.sin(phase)).sum(1)
        e_recip = (S_re ** 2 + S_im ** 2) @ self.a_k.to(t)

        return {"bond": e_bond, "angle": e_angle, "lj": e_lj, "real": e_real,
                "recip": e_recip, "self": torch.full_like(e_bond, self.e_self)}

    def energy(self, x, chunk=256):
        return torch.cat([sum(self.components(c).values()) for c in x.split(chunk)])

    def forces(self, x):
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            U = sum(self.components(x).values())
            f, = torch.autograd.grad(U.sum(), x)
        return -f, U.detach()
