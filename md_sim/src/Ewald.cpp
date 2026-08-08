#include "Ewald.h"
#include "../params.h"
#include <cmath>
#include <vector>
#include <complex>

Ewald::Ewald(double alpha, double k_max, double box_size)
    : alpha(alpha), k_max((int)k_max), box_size(box_size)
{
}

void Ewald::compute_forces(System& sys) {
    // Clear Ewald contribution from potential energy
    // (real space + reciprocal space + self-energy)

    // 1. Real-space forces already computed in System::compute_forces()
    //    via potential_coulomb_ewald()

    // 2. Reciprocal space (k-space) summation
    reciprocal_space(sys);

    // 3. Self-energy correction
    self_energy(sys);
}

double Ewald::compute_energy(const System& sys) {
    double E_real = 0;
    double E_recip = 0;
    double E_self = 0;

    // Real space (with erfc damping)
    for (int i = 0; i < sys.n(); i++) {
        for (int j = i + 1; j < sys.n(); j++) {
            Vector3 dr = sys.particles[j].r - sys.particles[i].r;
            if (dr.x > sys.particles[i].r.x + params::box_size * 0.5) dr.x -= params::box_size;
            else if (dr.x < sys.particles[i].r.x - params::box_size * 0.5) dr.x += params::box_size;
            if (dr.y > sys.particles[i].r.y + params::box_size * 0.5) dr.y -= params::box_size;
            else if (dr.y < sys.particles[i].r.y - params::box_size * 0.5) dr.y += params::box_size;
            if (dr.z > sys.particles[i].r.z + params::box_size * 0.5) dr.z -= params::box_size;
            else if (dr.z < sys.particles[i].r.z - params::box_size * 0.5) dr.z += params::box_size;

            double r = dr.norm();
            if (r > 1e-8) {
                double alpha_r = alpha * r;
                double erfc_val = std::erfc(alpha_r);
                E_real += params::k_e * sys.particles[i].q * sys.particles[j].q * erfc_val / r;
            }
        }
    }

    // Self-energy
    for (int i = 0; i < sys.n(); i++) {
        E_self -= params::k_e * alpha / std::sqrt(3.14159265359) * sys.particles[i].q * sys.particles[i].q;
    }

    // Reciprocal space (simplified: just return real + self for now)
    // Full implementation computes via FFT structure factors
    E_recip = 0;  // Would need complex FFT to compute properly

    return E_real + E_recip + E_self;
}

void Ewald::reciprocal_space(System& sys) {
    double V = box_size * box_size * box_size;
    double pi = 3.14159265359;
    double factor = 2.0 * pi / box_size;
    double E_recip = 0;
    double E_recip_debug = 0;

    // Loop over reciprocal lattice vectors k = (nx, ny, nz) * 2π/L
    // Only loop positive k to avoid double-counting (k and -k give same S_k2)
    for (int nx = 0; nx <= k_max; nx++) {
        for (int ny = 0; ny <= k_max; ny++) {
            for (int nz = 0; nz <= k_max; nz++) {
                if (nx == 0 && ny == 0 && nz == 0) continue;  // Skip k=0

                double kx = nx * factor;
                double ky = ny * factor;
                double kz = nz * factor;
                double k2 = kx * kx + ky * ky + kz * kz;
                double k = std::sqrt(k2);

                // Structure factor S(k) = Σ_i q_i * exp(i k·r_i)
                double S_real = 0, S_imag = 0;
                for (int i = 0; i < sys.n(); i++) {
                    double phase = kx * sys.particles[i].r.x +
                                  ky * sys.particles[i].r.y +
                                  kz * sys.particles[i].r.z;
                    S_real += sys.particles[i].q * std::cos(phase);
                    S_imag += sys.particles[i].q * std::sin(phase);
                }

                double S_k2 = S_real * S_real + S_imag * S_imag;

                // Energy contribution: (2π/V) * |S(k)|² * exp(-k²/4α²) / k²
                // Note: factor of 2 accounts for k and -k contributions
                double exp_term = std::exp(-k2 / (4.0 * alpha * alpha));
                double E_k = 2.0 * pi * S_k2 * exp_term / (V * k2);
                E_recip += E_k;
                sys.E_potential += E_k;

                // Force contribution on each particle
                // dE/dr_i = (4π/V) * exp(-k²/4α²) / k² * q_i * Im(S(k) * exp(-ik·r_i))
                double force_coeff = 4.0 * pi * exp_term / (V * k2);

                for (int i = 0; i < sys.n(); i++) {
                    double phase = kx * sys.particles[i].r.x +
                                  ky * sys.particles[i].r.y +
                                  kz * sys.particles[i].r.z;
                    double cos_phase = std::cos(phase);
                    double sin_phase = std::sin(phase);

                    // F_i = -∇E
                    // Need to account for both k and -k contributions
                    double sin_k_dot_r = std::sin(phase);
                    double cos_k_dot_r = std::cos(phase);
                    double coeff = force_coeff * sys.particles[i].q *
                                 (S_real * sin_k_dot_r - S_imag * cos_k_dot_r);

                    sys.particles[i].f += Vector3(coeff * kx, coeff * ky, coeff * kz);
                }
            }
        }
    }
}

void Ewald::self_energy(System& sys) {
    // V_self = -k * α / √π * Σ_i q_i²
    double self_energy = 0;
    for (int i = 0; i < sys.n(); i++) {
        self_energy -= params::k_e * alpha / std::sqrt(3.14159265359) *
                      sys.particles[i].q * sys.particles[i].q;
    }
    sys.E_potential += self_energy;
}
