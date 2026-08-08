#ifndef PARAMS_H
#define PARAMS_H

namespace params {
    // Simulation
    constexpr int n_molecules = 216;   // benzene molecules (C6H6), placed on an FCC lattice
    constexpr int atoms_per_molecule = 12;
    constexpr int n_particles = n_molecules * atoms_per_molecule;

    constexpr double dt = 0.025;  // Timestep (fs) - test larger value
    constexpr int n_steps = 2e5;  // 10 ps test run
    constexpr int n_save = 10;  // Save trajectory every 0.1 ps

    // Box
    // Sized to match real liquid benzene density (0.8765 g/cm^3,
    // M = 78.11 g/mol -> ~148.0 A^3/molecule

    constexpr double box_size = 31.8;  // Å
    constexpr double box_inv = 1.0 / box_size;

    // Temperature
    constexpr double T = 298.15;  // K
    constexpr double k_B = 0.001987;  // kcal/(mol·K)

    // Langevin thermostat
    constexpr double langevin_gamma = 1.0;  // friction coefficient (ps^-1)

    // Bonded terms
    constexpr bool enable_bonds = true;
    constexpr bool enable_angles = true;

    // Benzene model (OPLS like parameters)
    // Carbon
    constexpr double sigma_C = 3.55;  // Å
    constexpr double epsilon_C = 0.070;  // kcal/mol
    constexpr double q_C = -0.115;  // Charge (aromatic carbon)

    // Hydrogen
    constexpr double sigma_H = 2.50;  // Å
    constexpr double epsilon_H = 0.030;  // kcal/mol
    constexpr double q_H = 0.115;  // Charge (aromatic hydrogen)

    // Bond parameters
    constexpr double r_CC = 1.40;  // Å, C-C distance in benzene ring
    constexpr double r_CH = 1.09;  // Å, C-H distance
    constexpr double k_bond = 400.0;  // kcal/(mol·Å^2)

    // Angle parameters
    constexpr double theta_CCC = 120.0 * 3.14159265359 / 180.0;  // radians, ring angle
    constexpr double theta_CCH = 120.0 * 3.14159265359 / 180.0;  // radians, C-C-H angle
    constexpr double k_angle = 70.0;  // kcal/(mol·rad²)

    // Coulomb
    constexpr double k_e = 332.0636;  // kcal·Å/mol·e^2

    // Neighbor list
    constexpr double r_cut = 6.0;  // Å (LJ cutoff)
    constexpr double r_skin = 1.0;  // Neighbor list skin
    constexpr double r_list = r_cut + r_skin;

    // Ewald parameters
    constexpr double ewald_alpha = 0.4;  // Damping parameter (tuned for box size)
    constexpr int ewald_k_max = 7;  // Max reciprocal lattice vector

    // RDF calculation
    constexpr int n_rdf_bins = 100;
    constexpr double rdf_max = 8.0;  // Å
}

#endif
