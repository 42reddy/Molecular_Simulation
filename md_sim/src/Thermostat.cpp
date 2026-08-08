#include "Thermostat.h"
#include "../params.h"
#include <cmath>

LangevinThermostat::LangevinThermostat(double gamma)
    : gamma(gamma), rng(42), normal_dist(0.0, 1.0) {}

void LangevinThermostat::apply(System& sys, double dt, double T) {
    // Langevin thermostat: dv_i/dt = -gamma*v_i + sqrt(2*gamma*k_B*T/m_i)*R_i(t)
    // Velocity Verlet + Langevin: v_new = v_old*(1 - gamma*dt) + sqrt(2*gamma*k_B*T/m)*sqrt(dt)*N(0,1)

    double sqrt_dt = std::sqrt(dt);
    double kB = params::k_B;  // kcal/(mol·K)

    for (auto& p : sys.particles) {
        // Friction term: exponential decay
        double friction_factor = std::exp(-gamma * dt);

        // Random force term magnitude
        // Units: convert to Å/(fs) from kcal/mol
        // sqrt(2*gamma*k_B*T/m) has units sqrt(1/time * energy/K / mass)
        // Need to convert: k_B in kcal/(mol·K), dt in fs, m in amu
        // Result should be in Å/fs
        // 1 kcal/mol = 0.502894 (amu)(Å/fs)²
        double sigma_v = std::sqrt(2.0 * gamma * kB * T / p.m) * sqrt_dt / std::sqrt(0.502894);

        // Apply thermostat
        p.v *= friction_factor;
        p.v.x += sigma_v * normal_dist(rng);
        p.v.y += sigma_v * normal_dist(rng);
        p.v.z += sigma_v * normal_dist(rng);
    }
}
