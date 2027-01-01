#ifndef PARAMS_H
#define PARAMS_H

namespace params {
    // Simulation
    constexpr int n_molecules = 216;   // benzene molecules (C6H6), placed on an FCC lattice
    constexpr int atoms_per_molecule = 12;
    constexpr int n_particles = n_molecules * atoms_per_molecule;

    // Time is measured in the engine's internal unit, sqrt(0.502894 amu A^2 / (kcal/mol))
    // = 68.9 fs. Output files that say "fs" are in this unit.
    constexpr double time_unit_fs = 68.9;
    constexpr double dt = 1.0 / time_unit_fs;   // 1 fs
    constexpr int n_equil = 21000;       // equilibration, not sampled (21 ps)
    constexpr int n_steps = 84000;       // production (84 ps)
    constexpr int n_save = 70;           // sample and save every 70 fs

    // Box
    // Sized to match real liquid benzene density (0.8765 g/cm^3,
    // M = 78.11 g/mol -> ~148.0 A^3/molecule

    constexpr double box_size = 31.8;  // Å
    constexpr double box_inv = 1.0 / box_size;

    // Temperature
    constexpr double T = 298.15;  // K
    constexpr double k_B = 0.001987;  // kcal/(mol·K)

    // Langevin thermostat
    constexpr double langevin_gamma = 0.0689;  // per time unit, i.e. 1 ps^-1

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

    // Torsions, V = V2/2 (1 - cos 2 phi), OPLS-AA aromatic values
    constexpr double V2_torsion = 7.25;   // kcal/mol, every X-CA-CA-X dihedral
    constexpr double V2_improper = 2.2;   // kcal/mol, keeps each carbon's substituent in plane

    // Coulomb
    constexpr double k_e = 332.0636;  // kcal·Å/mol·e^2

    // Neighbor list
    constexpr double r_cut = 10.0;  // Å (LJ and real-space Ewald cutoff)
    constexpr double r_skin = 1.0;  // Neighbor list skin
    constexpr double r_list = r_cut + r_skin;

    // Ewald parameters
    constexpr double ewald_alpha = 0.32;  // 1/Å; erfc(alpha r_cut) = 6e-6
    constexpr int ewald_k_max = 10;  // |n| <= k_max; exp(-k^2/4 alpha^2) = 7e-5 at the edge

    // RDF calculation
    constexpr int n_rdf_bins = 100;
    constexpr double rdf_max = 8.0;  // Å
}

#endif
