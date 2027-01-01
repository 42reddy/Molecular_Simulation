import itertools
import math

import torch

import params


class System:
    def __init__(self, n_molecules, box=None):
        self.n_molecules = n_molecules
        self.box = box if box else (n_molecules * params.volume_per_molecule) ** (1.0 / 3.0)
        self.r_cut = min(params.r_cut, 0.5 * self.box)
        self.n_atoms = n_molecules * params.atoms_per_molecule

        # planar reference molecule: atoms 0-5 carbon, 6-11 hydrogen, origin at centre of mass
        phi = torch.arange(6, dtype=torch.float64) * math.pi / 3.0
        ring = torch.stack([phi.cos(), phi.sin(), torch.zeros(6, dtype=torch.float64)], 1)
        self.b0 = torch.cat([params.r_CC * ring, (params.r_CC + params.r_CH) * ring])

        def per_atom(c, h):
            return torch.tensor([c] * 6 + [h] * 6, dtype=torch.float64)

        self.mass = per_atom(params.mass_C, params.mass_H)
        self.charge = per_atom(params.q_C, params.q_H)
        self.sigma = per_atom(params.sigma_C, params.sigma_H)
        self.epsilon = per_atom(params.epsilon_C, params.epsilon_H)

        self.bonds = []
        for c in range(6):
            self.bonds += [(c, (c + 1) % 6), (c, 6 + c)]
        self.angles = []
        for c in range(6):
            p, n, h = (c + 5) % 6, (c + 1) % 6, 6 + c
            self.angles += [(p, c, n), (p, c, h), (n, c, h)]
        self.scaling = self.exclusions()

    def exclusions(self):
        # 1-2, 1-3 : 0 ; 1-4 : 1/2 ; further : 1   (graph distance on the bond graph)
        n = params.atoms_per_molecule
        d = torch.full((n, n), n)
        d.fill_diagonal_(0)
        for i, j in self.bonds:
            d[i, j] = d[j, i] = 1
        for k in range(n):
            d = torch.minimum(d, d[:, k:k + 1] + d[k:k + 1, :])
        s = torch.ones(n, n, dtype=torch.float64)
        s[d <= 2] = 0.0
        s[d == 3] = 0.5
        return s

    def relabelings(self):
        # the 12 proper symmetries of the ring as atom permutations (D6)
        perms = []
        for sign in (1, -1):
            for k in range(6):
                c = [(k + sign * i) % 6 for i in range(6)]
                perms.append(c + [6 + i for i in c])
        return torch.tensor(perms)

    def cubic_group(self):
        # O_h, the 48 symmetries of the periodic cube
        ops = []
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1.0, -1.0), repeat=3):
                g = torch.zeros(3, 3, dtype=torch.float64)
                for i in range(3):
                    g[i, perm[i]] = signs[i]
                ops.append(g)
        return torch.stack(ops)


def wrap_molecules(x, mass, box):
    # x (..., molecules, atoms, 3), molecules whole; bring each centre of mass into [0, L)
    com = (x * mass[:, None]).sum(-2, keepdim=True) / mass.sum()
    return x - box * torch.floor(com / box)


def make_whole(x, box):
    d = x - x[..., :1, :]
    return x[..., :1, :] + d - box * torch.round(d / box)
