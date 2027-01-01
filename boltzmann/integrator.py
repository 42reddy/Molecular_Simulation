import math

import torch

import params


class BAOAB:
    # Langevin splitting of Leimkuhler and Matthews, many independent replicas at once

    def __init__(self, hamiltonian, dt=0.5, gamma=0.01, T=params.T):
        self.H = hamiltonian
        self.dt, self.gamma, self.T = dt, gamma, T
        self.m = hamiltonian.system.mass[:, None]

    def thermal_velocity(self, x):
        m = self.m.to(x)
        return torch.randn_like(x) * torch.sqrt(params.k_B * self.T * params.accel_unit / m)

    def run(self, x, v, f, n_steps):
        dt = self.dt
        m = self.m.to(x)
        c1 = math.exp(-self.gamma * dt)
        sig = torch.sqrt((1.0 - c1 * c1) * params.k_B * self.T * params.accel_unit / m)
        for step in range(n_steps):
            v = v + 0.5 * dt * params.accel_unit * f / m
            x = x + 0.5 * dt * v
            v = c1 * v + sig * torch.randn_like(v)
            x = x + 0.5 * dt * v
            f, U = self.H.forces(x)
            v = v + 0.5 * dt * params.accel_unit * f / m
        return x, v, f
