#include "System.h"
#include "Integrator.h"
#include "Observable.h"
#include "NeighborList.h"
#include "Ewald.h"
#include "../params.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

// Steepest descent energy minimization with an adaptive, displacement capped
// step. Rigid molecules placed on a lattice at liquid density can still have
// close atom atom contacts (independent random orientations mean the
// footprints of neighboring rings can point straight at each other) that
// blow up instantly under LJ.
void minimize_energy(System& sys, Ewald& ewald, int max_iter = 2000) {
    const double max_step = 0.01;  // Å, cap on any single atom's displacement per iteration

    sys.compute_forces();
    ewald.compute_forces(sys);
    double E_prev = sys.E_potential;

    std::vector<Vector3> r_backup(sys.n());
    double lr = 1e-6;  // Å per (kcal/mol/Å), adapted below

    for (int iter = 0; iter < max_iter; ++iter) {
        double max_f = 0.0;
        for (const auto& p : sys.particles) {
            max_f = std::max(max_f, p.f.norm());
        }
        if (max_f < 1e-6) {
            break;
        }

        const double alpha = std::min(lr, max_step / max_f);

        for (int i = 0; i < sys.n(); ++i) {
            r_backup[i] = sys.particles[i].r;
            sys.particles[i].r += sys.particles[i].f * alpha;
        }
        sys.apply_periodic_bc();

        sys.compute_forces();
        ewald.compute_forces(sys);

        if (sys.E_potential < E_prev) {
            E_prev = sys.E_potential;
            lr *= 1.2;
        } else {
            for (int i = 0; i < sys.n(); ++i) {
                sys.particles[i].r = r_backup[i];
            }
            lr *= 0.5;

            sys.compute_forces();
            ewald.compute_forces(sys);

            if (lr < 1e-12) {
                break;
            }
        }
    }
}

int main() {
    auto t_start = std::chrono::high_resolution_clock::now();

    System sys;
    sys.initialize_water();

    BAOAB integrator(params::langevin_gamma);
    Observable obs;
    NeighborList nlist;
    Ewald ewald(params::ewald_alpha, params::ewald_k_max, params::box_size);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "MD Simulation - Benzene System (Ewald Summation)\n";
    std::cout << "N particles: " << sys.n() << " (" << params::n_molecules << " benzene molecules)\n";
    std::cout << "Box size: " << params::box_size << " Å\n";
    std::cout << "Temperature: " << params::T << " K\n";
    std::cout << "Timestep: " << params::dt << " fs\n";
    std::cout << "Steps: " << params::n_equil << " equilibration + " << params::n_steps << " production\n";
    std::cout << "Ewald alpha: " << params::ewald_alpha << ", k_max: " << params::ewald_k_max << "\n";
    std::cout << "====================================" << std::endl << std::endl;

    sys.compute_forces();
    ewald.compute_forces(sys);
    std::cout << "E_pot before minimization: " << sys.E_potential << " kcal/mol\n";

    minimize_energy(sys, ewald);

    sys.compute_forces();
    ewald.compute_forces(sys);
    std::cout << "E_pot after minimization:  " << sys.E_potential << " kcal/mol\n";
    std::cout << "====================================" << std::endl << std::endl;

    sys.save_configuration("initial_config.xyz");

    std::ofstream traj_file("trajectory.xyz");
    std::ofstream energy_file("energy.dat");

    // Initial force computation
    sys.compute_forces();
    ewald.compute_forces(sys);

    // Diagnostic: print initial forces
    double max_force = 0, avg_force = 0;
    for (const auto& p : sys.particles) {
        double f_mag = p.f.norm();
        max_force = std::max(max_force, f_mag);
        avg_force += f_mag;
    }
    avg_force /= sys.n();
    std::cout << "Initial Forces:\n";
    std::cout << "  Max force: " << max_force << " kcal/(mol·Å)\n";
    std::cout << "  Avg force: " << avg_force << " kcal/(mol·Å)\n";

    // Check C-C bond lengths
    double r_cc_min = 1e10, r_cc_max = -1e10, r_cc_avg = 0;
    int n_cc_bonds = 0;
    for (int i = 0; i < 6; i++) {
        double r_cc = (sys.particles[i].r - sys.particles[(i+1)%6].r).norm();
        r_cc_min = std::min(r_cc_min, r_cc);
        r_cc_max = std::max(r_cc_max, r_cc);
        r_cc_avg += r_cc;
        n_cc_bonds++;
    }
    r_cc_avg /= n_cc_bonds;
    std::cout << "  C-C bonds: avg=" << r_cc_avg << " min=" << r_cc_min << " max=" << r_cc_max << " Å\n";
    std::cout << "====================================" << std::endl << std::endl;

    std::cout << "Step\tTime(fs)\tE_kin\t\tE_pot\t\tE_tot\t\tT(K)\t\tMaxF\n";
    std::cout << "----\t--------\t------\t\t------\t\t------\t\t------\t\t------\n";

    // Print step 0
    std::cout << 0 << "\t" << 0.0 << "\t"
             << sys.E_kinetic << "\t" << sys.E_potential << "\t"
             << sys.total_energy() << "\t" << sys.T_inst << "\t" << max_force << "\n";
    obs.print_trajectory(sys, traj_file);

    // The trajectory is written from the start; observables are sampled only
    // after n_equil steps of equilibration.
    for (int step = 1; step <= params::n_equil + params::n_steps; step++) {
        // Run BAOAB integrator step (includes Langevin thermostat dynamics)
        integrator.step(sys, params::dt, params::T, &ewald);

        // Save observables periodically
        if (step % params::n_save == 0) {
            if (step > params::n_equil) {
                obs.compute(sys);
            }

            // Print energies and temperature
            if (step % (params::n_save * 10) == 0) {
                double time = step * params::dt;

                // Compute force magnitude
                double max_force = 0;
                for (const auto& p : sys.particles) {
                    max_force = std::max(max_force, p.f.norm());
                }

                std::cout << step << "\t" << time << "\t"
                         << sys.E_kinetic << "\t" << sys.E_potential << "\t"
                         << sys.total_energy() << "\t" << sys.T_inst << "\t" << max_force << "\n";
            }

            // Save trajectory
            obs.print_trajectory(sys, traj_file);
        }
    }

    // Save observables
    obs.save("energy.dat");
    obs.save_rdf("rdf.dat");
    obs.save_msd("msd.dat");
    obs.compute_vacf();
    obs.save_vacf("vacf.dat");

    traj_file.close();

    // Print bond and angle diagnostics
    sys.print_bond_angle_diagnostics();

    double D_msd = obs.diffusion_coefficient_msd();
    double Cv = obs.heat_capacity(params::T);

    std::cout << "\n====================================\n";
    std::cout << "Transport & Thermodynamic Diagnostics\n";
    std::cout << "====================================\n";
    std::cout << "Diffusion coefficient (MSD, Einstein):    " << D_msd << " Å²/ps\n";
    std::cout << "Diffusion coefficient (VACF, Green-Kubo): " << obs.D_vacf << " Å²/ps\n";
    std::cout << "Heat capacity C_v (energy fluctuations):  " << Cv << " kcal/(mol·K)\n";
    std::cout << "Files: rdf.dat, msd.dat, vacf.dat\n";

    auto t_end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(t_end - t_start).count();

    std::cout << "\n====================================\n";
    std::cout << "Simulation completed!\n";
    std::cout << "Time elapsed: " << duration << " seconds\n";
    std::cout << "Final T: " << sys.temperature() << " K\n";
    std::cout << "Final E_tot: " << sys.total_energy() << "\n";
    std::cout << "Files: trajectory.xyz, energy.dat\n";

    return 0;
}
