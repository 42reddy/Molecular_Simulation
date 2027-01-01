#ifndef POTENTIAL_H
#define POTENTIAL_H

#include "Vector3.h"
#include "System.h"
#include <tuple>

// Lennard-Jones potential and force with mixing rules
// V_LJ(r) = 4ε[(σ/r)^12 - (σ/r)^6]
// σ_ij = (σ_i + σ_j)/2, ε_ij = sqrt(ε_i * ε_j)
std::tuple<Vector3, double> potential_lj(
    const Particle& p1, const Particle& p2,
    const Vector3& dr, double r, double r2
);

// Coulomb potential (Ewald real-space with complementary error function)
// V_C(r) = k*q1*q2*erfc(α*r)/r
double potential_coulomb_ewald(
    const Particle& p1, const Particle& p2,
    const Vector3& dr, double r
);

// Coulomb force (Ewald real-space)
Vector3 coulomb_force_ewald(
    const Particle& p1, const Particle& p2,
    const Vector3& dr, double r
);

// Harmonic bond potential
// V_bond(r) = k_b(r - r0)^2
std::tuple<Vector3, double> potential_bond(
    const Particle& p1, const Particle& p2,
    const Vector3& dr, double r
);

// Harmonic angle potential with corrected force calculation
// V_angle(θ) = k_angle * (θ - θ_0)²
// Returns: (f_i, f_k, V) where f_i and f_k are forces on atoms i and k
std::tuple<Vector3, Vector3, double> potential_angle_forces(
    const Vector3& rij, const Vector3& rkj,
    const Particle& pi, const Particle& pk,
    bool is_ccc_angle
);

// Torsion i-j-k-l, V = v2/2 (1 - cos 2 phi)
// F = r_i - r_j, G = r_j - r_k, H = r_l - r_k (minimum image)
// Returns V and writes the forces on the four atoms.
double potential_torsion(
    const Vector3& F, const Vector3& G, const Vector3& H, double v2,
    Vector3& f_i, Vector3& f_j, Vector3& f_k, Vector3& f_l
);

#endif
