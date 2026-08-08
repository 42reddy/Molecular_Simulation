#ifndef EWALD_H
#define EWALD_H

#include "System.h"
#include "Vector3.h"

// Ewald summation for long-range Coulomb interactions
//
// The Coulomb interaction is split into:
// V_C(r) = V_short(r) + V_long(r)
// where V_short decays rapidly and V_long is evaluated in reciprocal space
//
// You need to implement:
// 1. Real space summation (short-range, within cutoff)
// 2. Reciprocal space summation (long-range, via Fourier)
// 3. Self-interaction correction
// 4. Boundary correction term
//
// Reference: Frenkel & Smit "Understanding MD Simulations", Chapter 12
// Or: Allen & Tildesley "Computer Simulation of Liquids", Chapter 2

class Ewald {
public:
    Ewald(double alpha, double k_max, double box_size);

    // Compute total energy and forces with Ewald summation
    void compute_forces(System& sys);

    // Compute just the energy (for energy conservation check)
    double compute_energy(const System& sys);

private:
    double alpha;      // Ewald damping parameter
    int k_max;         // Maximum reciprocal lattice vector
    double box_size;

    // Helper methods
    void real_space(System& sys);
    void reciprocal_space(System& sys);
    void self_energy(System& sys);

    // TODO: Add any intermediate arrays/storage you need
    // (e.g., structure factor, k-vectors, etc.)
};

#endif
