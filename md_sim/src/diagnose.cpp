#include "System.h"
#include "Potential.h"
#include "Ewald.h"
#include "../params.h"
#include <iostream>
#include <iomanip>
#include <cmath>

int main() {
    System sys;
    sys.initialize_water();

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== FORCE FIELD DIAGNOSTICS ===\n\n";

    // Check initial geometry
    std::cout << "1. GEOMETRY CHECK\n";
    std::cout << "Number of particles: " << sys.n() << "\n";
    for (int mol = 0; mol < params::n_molecules && mol < 1; mol++) {
        int base = mol * 12;
        std::cout << "\nMolecule " << mol << " geometry:\n";

        // C-C distances
        for (int c = 0; c < 3; c++) {
            double dist = (sys.particles[base + c].r - sys.particles[base + c + 1].r).norm();
            std::cout << "  C" << c << "-C" << (c+1) << ": " << dist << " Å (expected 1.40)\n";
        }

        // C-H distances
        for (int c = 0; c < 3; c++) {
            double dist = (sys.particles[base + c].r - sys.particles[base + 6 + c].r).norm();
            std::cout << "  C" << c << "-H" << c << ": " << dist << " Å (expected 1.09)\n";
        }

        // Molecule-molecule distances
        if (mol == 0 && sys.n() > 12) {
            double cm1 = (sys.particles[0].r + sys.particles[1].r) / 2.0;
            double cm2 = (sys.particles[12].r + sys.particles[13].r) / 2.0;
            double dist = (cm1 - cm2).norm();
            std::cout << "  Mol 0 to Mol 1 center distance: " << dist << " Å\n";
        }
    }

    // Compute forces and energies
    sys.compute_forces();

    std::cout << "\n2. ENERGY BREAKDOWN (no Ewald k-space yet)\n";
    std::cout << "Kinetic energy: " << sys.E_kinetic << " kcal/mol\n";
    std::cout << "Potential energy: " << sys.E_potential << " kcal/mol\n";
    std::cout << "Total energy: " << sys.total_energy() << " kcal/mol\n";

    // Detailed energy components
    double E_bond = 0, E_angle = 0, E_lj = 0, E_coulomb = 0;

    // Bond energies
    for (auto& bond : sys.bonds) {
        int i = bond[0], j = bond[1];
        Vector3 dr = sys.particles[j].r - sys.particles[i].r;
        double r = dr.norm();
        double r0 = (sys.particles[i].type == 0 && sys.particles[j].type == 0) ?
                    params::r_CC : params::r_CH;
        double e = params::k_bond * (r - r0) * (r - r0);
        E_bond += e;
    }

    // Angle energies
    for (auto& angle : sys.angles) {
        int i = angle[0], j = angle[1], k = angle[2];
        Vector3 rij = sys.particles[i].r - sys.particles[j].r;
        Vector3 rkj = sys.particles[k].r - sys.particles[j].r;
        double rij_norm = rij.norm();
        double rkj_norm = rkj.norm();

        if (rij_norm > 0 && rkj_norm > 0) {
            double cos_theta = rij.dot(rkj) / (rij_norm * rkj_norm);
            cos_theta = std::max(-1.0, std::min(1.0, cos_theta));
            double theta = std::acos(cos_theta);
            double theta_0 = (sys.particles[i].type == sys.particles[k].type) ?
                           params::theta_CCC : params::theta_CCH;
            double dtheta = theta - theta_0;
            double e = params::k_angle * dtheta * dtheta;
            E_angle += e;
        }
    }

    // LJ and Coulomb (non-bonded)
    for (int i = 0; i < params::n_particles; i++) {
        for (int j = i + 1; j < params::n_particles; j++) {
            Vector3 dr = sys.particles[j].r - sys.particles[i].r;
            double r = dr.norm();

            bool is_bonded = false;
            for (auto& bond : sys.bonds) {
                if ((bond[0] == i && bond[1] == j) || (bond[0] == j && bond[1] == i)) {
                    is_bonded = true;
                    break;
                }
            }

            if (!is_bonded && r < params::r_cut) {
                // LJ
                double sigma_i = (sys.particles[i].type == 0) ? params::sigma_C : params::sigma_H;
                double sigma_j = (sys.particles[j].type == 0) ? params::sigma_C : params::sigma_H;
                double epsilon_i = (sys.particles[i].type == 0) ? params::epsilon_C : params::epsilon_H;
                double epsilon_j = (sys.particles[j].type == 0) ? params::epsilon_C : params::epsilon_H;

                double sigma = 0.5 * (sigma_i + sigma_j);
                double epsilon = std::sqrt(epsilon_i * epsilon_j);

                double sr6 = std::pow(sigma / r, 6);
                double sr12 = sr6 * sr6;
                double V_lj = 4.0 * epsilon * (sr12 - sr6);
                E_lj += V_lj;

                // Coulomb
                double alpha_r = params::ewald_alpha * r;
                double erfc_val = std::erfc(alpha_r);
                double V_c = params::k_e * sys.particles[i].q * sys.particles[j].q * erfc_val / r;
                E_coulomb += V_c;
            }
        }
    }

    std::cout << "\nDetailed breakdown:\n";
    std::cout << "  Bond energy: " << E_bond << " kcal/mol\n";
    std::cout << "  Angle energy: " << E_angle << " kcal/mol\n";
    std::cout << "  LJ energy: " << E_lj << " kcal/mol\n";
    std::cout << "  Coulomb (real-space): " << E_coulomb << " kcal/mol\n";
    std::cout << "  Sum (excluding k-space): " << E_bond + E_angle + E_lj + E_coulomb << " kcal/mol\n";

    // Check forces on a few particles
    std::cout << "\n3. FORCE CHECK (first 6 atoms of molecule 0)\n";
    for (int i = 0; i < 6; i++) {
        std::cout << "  Atom " << i << ": |F| = " << sys.particles[i].f.norm() << " kcal/(mol·Å)\n";
    }

    std::cout << "\n4. EWALD K-SPACE CONTRIBUTION\n";
    double E_potential_before = sys.E_potential;
    Ewald ewald(params::ewald_alpha, params::ewald_k_max, params::box_size);
    ewald.compute_forces(sys);
    std::cout << "K-space energy added: " << (sys.E_potential - E_potential_before) << " kcal/mol\n";
    std::cout << "Total potential after Ewald: " << sys.E_potential << " kcal/mol\n";

    std::cout << "\n5. STABILITY CHECK\n";
    std::cout << "Max force magnitude: ";
    double max_f = 0;
    for (auto& p : sys.particles) {
        max_f = std::max(max_f, p.f.norm());
    }
    std::cout << max_f << " kcal/(mol·Å)\n";
    std::cout << "With dt = " << params::dt << " fs:\n";
    std::cout << "  Max acceleration (C): " << max_f * 1000.0 / 12.0 << " (Å/fs²)\n";
    std::cout << "  Estimated max vel change/step: " << max_f * params::dt * 1000.0 / 12.0 << " Å/fs\n";

    return 0;
}
