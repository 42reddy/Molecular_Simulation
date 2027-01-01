#ifndef EWALD_H
#define EWALD_H

#include "System.h"
#include "Vector3.h"
#include <vector>

// Ewald summation for long-range Coulomb interactions
//
// The pair interaction k_e q_i q_j / r is split into
//   erfc(alpha r)/r   short ranged, summed in real space (System::compute_forces)
//   erf(alpha r)/r    smooth, summed here in reciprocal space
// plus two corrections, also applied here:
//   self energy       each charge's interaction with its own screening cloud
//   scaled pairs      the reciprocal sum includes every pair at full strength, so for
//                     excluded (1-2, 1-3) and scaled (1-4) pairs the surplus
//                     (1 - scale) erf(alpha r)/r is subtracted again
//
// The k = 0 term is dropped (conducting boundary; the system is neutral).
// Reference: Frenkel & Smit, "Understanding Molecular Simulation", chapter 12.

class Ewald {
public:
    Ewald(double alpha, int k_max, double box_size);

    // Add reciprocal-space, self and scaled-pair terms to sys forces and energy.
    // Call after System::compute_forces().
    void compute_forces(System& sys);

private:
    struct KVector {
        int nx, ny, nz;
        double weight;  // exp(-k^2 / 4 alpha^2) / k^2
    };

    double alpha;
    int k_max;
    double box_size;
    std::vector<KVector> k_vectors;  // one of each +k / -k pair

    void reciprocal_space(System& sys);
    void self_energy(System& sys);
    void scaled_pair_correction(System& sys);
};

#endif
