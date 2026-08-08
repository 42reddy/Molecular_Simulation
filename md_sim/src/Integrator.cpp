#include "Integrator.h"
#include "Ewald.h"
#include "../params.h"
#include <cmath>

BAOAB::BAOAB(double gamma, unsigned int seed)
    : gamma(gamma), rng(seed), normal_dist(0.0, 1.0) {}

void BAOAB::B_step(System& sys, double dt_half) {
    // B: velocity update from forces (v <- v + (dt/2) * F/m), F = -grad(U)
    double force_to_accel = 1.0 / 0.502894;

    for (auto& p : sys.particles) {
        Vector3 accel = p.f * force_to_accel / p.m;
        p.v += accel * dt_half;
    }
}

void BAOAB::A_step(System& sys, double dt_half) {
    // A: position drift (x <- x + (dt/2) * v)
    for (auto& p : sys.particles) {
        p.r += p.v * dt_half;
    }
}

void BAOAB::O_step(System& sys, double dt, double T) {
    // O: Ornstein-Uhlenbeck velocity update over the full timestep
    // v <- exp(-gamma*dt)*v + sqrt(k_B*T/m * (1 - exp(-2*gamma*dt))) * N(0,1)
    double exp_gdt = std::exp(-gamma * dt);
    double exp_2gdt = exp_gdt * exp_gdt;
    double kT = params::k_B * T;

    for (auto& p : sys.particles) {
        double sigma = std::sqrt(kT / (p.m * 0.502894) * (1.0 - exp_2gdt));

        p.v.x = exp_gdt * p.v.x + sigma * normal_dist(rng);
        p.v.y = exp_gdt * p.v.y + sigma * normal_dist(rng);
        p.v.z = exp_gdt * p.v.z + sigma * normal_dist(rng);
    }
}

void BAOAB::step(System& sys, double dt, double T, Ewald* ewald) {
    double dt_half = 0.5 * dt;

    // B: velocity update (half step), using forces from previous step
    B_step(sys, dt_half);

    // A: position drift (half step)
    A_step(sys, dt_half);

    // O: stochastic friction/noise (full step)
    O_step(sys, dt, T);

    // A: position drift (half step)
    A_step(sys, dt_half);

    sys.apply_periodic_bc();

    // Recompute forces at the new positions
    sys.compute_forces();
    if (ewald) {
        ewald->compute_forces(sys);
    }

    // B: velocity update (half step), using forces at new positions
    B_step(sys, dt_half);
}
