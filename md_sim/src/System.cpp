#include "System.h"
#include "NeighborList.h"
#include "Potential.h"
#include <random>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <tuple>

Vector3 minimum_image(Vector3 dr, double box);

System::System() {
    particles.resize(params::n_particles);
    neighbor_list.resize(params::n_particles);
    neighbor_list_obj = new NeighborList();
}

System::~System() {
    delete neighbor_list_obj;
}

void System::build_torsions() {
    std::vector<std::vector<int>> bonded(params::n_particles);
    for (const auto& bond : bonds) {
        bonded[bond[0]].push_back(bond[1]);
        bonded[bond[1]].push_back(bond[0]);
    }

    torsions.clear();

    // Proper torsions: i-j-k-l about every ring C-C bond j-k (24 per molecule)
    for (const auto& bond : bonds) {
        const int j = bond[0];
        const int k = bond[1];
        if (particles[j].type != 0 || particles[k].type != 0) continue;
        for (const int i : bonded[j]) {
            if (i == k) continue;
            for (const int l : bonded[k]) {
                if (l == j) continue;
                torsions.push_back({i, j, k, l, params::V2_torsion});
            }
        }
    }

    // Impropers: C, C, central C, H (6 per molecule); zero when the carbon is planar
    for (int c = 0; c < params::n_particles; ++c) {
        if (particles[c].type != 0 || bonded[c].size() != 3) continue;
        std::vector<int> ring;
        int substituent = -1;
        for (const int n : bonded[c]) {
            if (particles[n].type == 0) ring.push_back(n);
            else substituent = n;
        }
        torsions.push_back({ring[0], ring[1], c, substituent, params::V2_improper});
    }
}

void System::initialize_water() {
    constexpr double pi = 3.14159265358979323846;

    const double mass_C = 12.0;
    const double mass_H = 1.008;

    // ------------------------------------------------------------
    // Place params::n_molecules benzene rings on an FCC lattice
    // (4 sites per conventional cubic cell) sized to match the
    // target box density, so molecules start well separated without
    // wasting volume. Each molecule gets a random in-plane
    // orientation so the initial configuration isn't a perfect
    // crystal.
    // ------------------------------------------------------------

    const int n_cells =
        static_cast<int>(
            std::ceil(std::cbrt(static_cast<double>(params::n_molecules) / 4.0))
        );

    const double a = params::box_size / n_cells;

    // Fractional FCC basis (corner + 3 face centers), in units of a.
    const double basis[4][3] = {
        {0.0, 0.0, 0.0},
        {0.5, 0.5, 0.0},
        {0.5, 0.0, 0.5},
        {0.0, 0.5, 0.5}
    };

    std::mt19937 orientation_rng(12345);
    std::uniform_real_distribution<double> phi0_dist(0.0, 2.0 * pi);

    bonds.clear();
    angles.clear();

    int mol = 0;

    for (int cx = 0; cx < n_cells && mol < params::n_molecules; ++cx) {
    for (int cy = 0; cy < n_cells && mol < params::n_molecules; ++cy) {
    for (int cz = 0; cz < n_cells && mol < params::n_molecules; ++cz) {
    for (int b = 0; b < 4 && mol < params::n_molecules; ++b, ++mol) {

        const Vector3 center(
            (cx + basis[b][0]) * a,
            (cy + basis[b][1]) * a,
            (cz + basis[b][2]) * a
        );

        const double phi0 = phi0_dist(orientation_rng);
        const int base = mol * params::atoms_per_molecule;

        // ------------------------------------------------------------
        // Initialize one benzene molecule
        // ------------------------------------------------------------

        for (int c = 0; c < 6; ++c) {

            const double phi = phi0 + 2.0 * pi * static_cast<double>(c) / 6.0;

            const double atom_x = center.x + params::r_CC * std::cos(phi);
            const double atom_y = center.y + params::r_CC * std::sin(phi);

            const double atom_z = center.z;

            // Carbon
            const int c_idx = base + c;

            particles[c_idx].r = Vector3(atom_x, atom_y, atom_z);
            particles[c_idx].v = Vector3(0.0, 0.0, 0.0);
            particles[c_idx].f =Vector3(0.0, 0.0, 0.0);

            particles[c_idx].type = 0;
            particles[c_idx].q = params::q_C;
            particles[c_idx].m = mass_C;

            // Hydrogen lies radially outward
            const int h_idx = base + 6 + c;

            particles[h_idx].r =
                Vector3(
                    atom_x + params::r_CH * std::cos(phi),
                    atom_y + params::r_CH * std::sin(phi),
                    atom_z
                );

            particles[h_idx].v = Vector3(0.0, 0.0, 0.0);
            particles[h_idx].f = Vector3(0.0, 0.0, 0.0);

            particles[h_idx].type = 1;
            particles[h_idx].q = params::q_H;
            particles[h_idx].m = mass_H;
        }

        // ------------------------------------------------------------
        // Bonds
        // ------------------------------------------------------------

        for (int c = 0; c < 6; ++c) {

            const int c_next =
                (c + 1) % 6;

            // C-C
            bonds.push_back({
                base + c,
                base + c_next
            });

            // C-H
            bonds.push_back({
                base + c,
                base + 6 + c
            });
        }

        // ------------------------------------------------------------
        // C-C-C angles
        // ------------------------------------------------------------

        for (int c = 0; c < 6; ++c) {

            const int c_prev = (c + 5) % 6;
            const int c_next = (c + 1) % 6;

            angles.push_back({
                base + c_prev,
                base + c,
                base + c_next
            });
        }

        // ------------------------------------------------------------
        // C-C-H angles
        // ------------------------------------------------------------

        for (int c = 0; c < 6; ++c) {

            const int c_prev = (c + 5) % 6;
            const int c_next = (c + 1) % 6;
            const int h = base + 6 + c;

            angles.push_back({
                base + c_prev,
                base + c,
                h
            });

            angles.push_back({
                base + c_next,
                base + c,
                h
            });
        }
    }}}}

    // ------------------------------------------------------------
    // Periodic boundaries and exclusions
    // ------------------------------------------------------------

    apply_periodic_bc();
    build_exclusions();
    build_torsions();

    // ------------------------------------------------------------
    // Geometry validation
    // ------------------------------------------------------------

    std::cout << "\nInitial benzene geometry:\n";

    double max_bond_error = 0.0;

    for (const auto& bond : bonds) {

        const int i = bond[0];
        const int j = bond[1];

        const Vector3 dr =
            minimum_image(
                particles[j].r -
                particles[i].r,
                params::box_size
            );

        const double r = dr.norm();

        const double r0 =
            (particles[i].type == 0 &&
             particles[j].type == 0)
            ? params::r_CC
            : params::r_CH;

        max_bond_error =
            std::max(
                max_bond_error,
                std::abs(r - r0)
            );
    }

    double max_angle_error = 0.0;

    for (const auto& angle : angles) {

        const int i = angle[0];
        const int j = angle[1];
        const int k = angle[2];

        const Vector3 rij =
            minimum_image(
                particles[i].r -
                particles[j].r,
                params::box_size
            );

        const Vector3 rkj =
            minimum_image(
                particles[k].r -
                particles[j].r,
                params::box_size
            );

        const double cos_theta =
            rij.dot(rkj) /
            (rij.norm() * rkj.norm());

        const double theta =
            std::acos(
                std::max(-1.0, std::min(1.0, cos_theta))
            );

        const double theta0 = (particles[i].type == particles[k].type) ? params::theta_CCC : params::theta_CCH;

        max_angle_error = std::max(max_angle_error, std::abs(theta - theta0));
    }

    std::cout << "Maximum bond error: " << max_bond_error << " A\n";

    std::cout << "Maximum angle error: " << max_angle_error * 180.0 / pi << " degrees\n";
}

void System::build_exclusions() {
    // ------------------------------------------------------------
    // Nonbonded scaling pattern
    //
    // 1-2 : 0.0  (directly bonded)
    // 1-3 : 0.0  (angle partners)
    // 1-4 : 0.5  (dihedral partners)
    // 1-5+: 1.0  (full nonbonded interaction)
    //
    // This is the exclusion/scaling pattern requested for this
    // model and is intentionally preserved.
    // ------------------------------------------------------------

    scaling.assign(
        params::n_particles,
        std::vector<double>(params::n_particles, 1.0)
    );

    // Clear previously constructed dihedral bookkeeping.
    dihedrals.clear();

    // ------------------------------------------------------------
    // 1-2 exclusions: directly bonded atoms
    // ------------------------------------------------------------

    for (const auto& bond : bonds) {
        const int i = bond[0];
        const int j = bond[1];

        scaling[i][j] = 0.0;
        scaling[j][i] = 0.0;
    }

    // ------------------------------------------------------------
    // 1-3 exclusions: atoms at the ends of an angle
    // ------------------------------------------------------------

    for (const auto& angle : angles) {
        const int i = angle[0];
        const int k = angle[2];

        scaling[i][k] = 0.0;
        scaling[k][i] = 0.0;
    }

    // ------------------------------------------------------------
    // Construct a simple bond neighbor lookup.
    //
    // This is much cleaner than repeatedly scanning the complete
    // bond list for every angle.
    // ------------------------------------------------------------

    std::vector<std::vector<int>> neighbors(
        params::n_particles
    );

    for (const auto& bond : bonds) {
        const int i = bond[0];
        const int j = bond[1];

        neighbors[i].push_back(j);
        neighbors[j].push_back(i);
    }

    // ------------------------------------------------------------
    // Identify 1-4 pairs.
    //
    // For angle A-B-C:
    //
    // D-A-B-C  -> D-C is 1-4
    // A-B-C-E  -> A-E is 1-4
    //
    // A pair that is already 1-2 or 1-3 remains excluded.
    // ------------------------------------------------------------

    for (const auto& angle : angles) {

        const int a = angle[0];
        const int b = angle[1];
        const int c = angle[2];

        // Neighbors of A other than B.
        for (const int d : neighbors[a]) {

            if (d == b) {
                continue;
            }

            // D-A-B-C
            const int i = d;
            const int j = c;

            if (i == j) {
                continue;
            }

            if (scaling[i][j] == 1.0) {
                scaling[i][j] = 0.5;
                scaling[j][i] = 0.5;

                dihedrals.push_back({
                    std::min(i, j),
                    std::max(i, j)
                });
            }
        }

        // Neighbors of C other than B.
        for (const int e : neighbors[c]) {

            if (e == b) {
                continue;
            }

            // A-B-C-E
            const int i = a;
            const int j = e;

            if (i == j) {
                continue;
            }

            if (scaling[i][j] == 1.0) {
                scaling[i][j] = 0.5;
                scaling[j][i] = 0.5;

                dihedrals.push_back({
                    std::min(i, j),
                    std::max(i, j)
                });
            }
        }
    }

    // ------------------------------------------------------------
    // Remove duplicate dihedral pairs.
    //
    // Multiple angle paths can identify the same 1-4 pair.
    // ------------------------------------------------------------

    std::sort(
        dihedrals.begin(),
        dihedrals.end()
    );

    dihedrals.erase(
        std::unique(
            dihedrals.begin(),
            dihedrals.end()
        ),
        dihedrals.end()
    );
}


void System::apply_periodic_bc() {
    for (auto& p : particles) {

        const double shift_x = std::floor(p.r.x * params::box_inv);
        p.r.x -= shift_x * params::box_size;
        p.image.x += shift_x;

        const double shift_y = std::floor(p.r.y * params::box_inv);
        p.r.y -= shift_y * params::box_size;
        p.image.y += shift_y;

        const double shift_z = std::floor(p.r.z * params::box_inv);
        p.r.z -= shift_z * params::box_size;
        p.image.z += shift_z;
    }
}


Vector3 minimum_image(Vector3 dr, double box) {

    const double box_half = 0.5 * box;

    if (dr.x > box_half)
        dr.x -= box;
    else if (dr.x < -box_half)
        dr.x += box;

    if (dr.y > box_half)
        dr.y -= box;
    else if (dr.y < -box_half)
        dr.y += box;

    if (dr.z > box_half)
        dr.z -= box;
    else if (dr.z < -box_half)
        dr.z += box;

    return dr;
}


void System::reset_forces() {

    for (auto& p : particles) {
        p.f = Vector3(0.0, 0.0, 0.0);
    }

    E_potential = 0.0;
    E_kinetic = 0.0;
}


void System::compute_forces() {

    reset_forces();

    // Rebuild neighbor list if needed
    if (neighbor_list_obj->needs_rebuild(*this)) {
        neighbor_list_obj->build(*this);
    }

    double E_lj = 0.0;
    double E_coulomb_real = 0.0;
    double E_bond = 0.0;
    double E_angle = 0.0;

    // ============================================================
    // NONBONDED FORCES
    //
    // LJ + real space Ewald Coulomb
    //
    // scaling:
    //   0.0 -> excluded
    //   0.5 -> 1-4
    //   1.0 -> normal
    // ============================================================

    for (int i = 0; i < params::n_particles; ++i) {

        for (int j : neighbor_list[i]) {

            // Only compute each pair once (avoid double counting)
            if (j <= i) {
                continue;
            }

            const double scale = scaling[i][j];

            // 1-2 and 1-3 pairs.
            if (scale == 0.0) {
                continue;
            }

            const Vector3 dr =
                minimum_image(
                    particles[j].r -
                    particles[i].r,
                    params::box_size
                );

            const double r2 =
                dr.norm2();

            if (r2 < 1e-24) {
                continue;
            }

            const double r = std::sqrt(r2);

            if (r >= params::r_cut) {
                continue;
            }

            // ----------------------------------------------------
            // Lennard Jones
            // ----------------------------------------------------

            auto [f_lj, e_lj] =
                potential_lj(
                    particles[i],
                    particles[j],
                    dr,
                    r,
                    r2
                );

            f_lj *= scale;
            e_lj *= scale;

            particles[i].f += f_lj;
            particles[j].f -= f_lj;

            E_lj += e_lj;
            E_potential += e_lj;

            // ----------------------------------------------------
            // Coulomb real space Ewald term
            // ----------------------------------------------------

            const double e_c = scale *
                potential_coulomb_ewald(
                    particles[i],
                    particles[j],
                    dr,
                    r
                );

            const Vector3 f_c =
                coulomb_force_ewald(
                    particles[i],
                    particles[j],
                    dr,
                    r
                ) * scale;

            particles[i].f += f_c;
            particles[j].f -= f_c;

            E_coulomb_real += e_c;
            E_potential += e_c;
        }
    }


    // ============================================================
    // HARMONIC BONDS
    // ============================================================

    if (params::enable_bonds) {

        for (const auto& bond : bonds) {

            const int i = bond[0];
            const int j = bond[1];

            const Vector3 dr =
                minimum_image(
                    particles[j].r -
                    particles[i].r,
                    params::box_size
                );

            const double r = dr.norm();

            if (r < 1e-12) {
                continue;
            }

            auto [f, e] =
                potential_bond(
                    particles[i],
                    particles[j],
                    dr,
                    r
                );

            particles[i].f += f;
            particles[j].f -= f;

            E_bond += e;
            E_potential += e;
        }
    }


    // ============================================================
    // HARMONIC ANGLES
    //
    // V(theta) = k (theta-theta0)^2
    //
    // The actual force calculation is delegated to
    // potential_angle_forces(), which contains the correct
    // geometric factors.
    // ============================================================

    if (params::enable_angles) {

        for (const auto& angle : angles) {

            const int i = angle[0];
            const int j = angle[1];
            const int k = angle[2];

            // Vectors pointing from the central atom j
            // toward the outer atoms i and k.
            const Vector3 rij =
                minimum_image(
                    particles[i].r -
                    particles[j].r,
                    params::box_size
                );

            const Vector3 rkj =
                minimum_image(particles[k].r - particles[j].r, params::box_size);

            // CCC:
            // C-C-C -> outer atoms are both carbon.
            //
            // CCH:
            // C-C-H -> outer atoms are carbon and hydrogen.
            const bool is_ccc_angle = (particles[i].type == 0 && particles[k].type == 0);

            auto [f_i, f_k, e_angle] =
                potential_angle_forces(
                    rij,
                    rkj,
                    particles[i],
                    particles[k],
                    is_ccc_angle
                );

            // Newton's third law for the central atom.
            const Vector3 f_j = -(f_i + f_k);

            particles[i].f += f_i;
            particles[j].f += f_j;
            particles[k].f += f_k;

            E_angle += e_angle;
            E_potential += e_angle;
        }
    }


    // ============================================================
    // TORSIONS (proper and improper)
    // ============================================================

    for (const auto& t : torsions) {
        const Vector3 F = minimum_image(particles[t.i].r - particles[t.j].r, params::box_size);
        const Vector3 G = minimum_image(particles[t.j].r - particles[t.k].r, params::box_size);
        const Vector3 H = minimum_image(particles[t.l].r - particles[t.k].r, params::box_size);

        Vector3 f_i, f_j, f_k, f_l;
        E_potential += potential_torsion(F, G, H, t.v2, f_i, f_j, f_k, f_l);

        particles[t.i].f += f_i;
        particles[t.j].f += f_j;
        particles[t.k].f += f_k;
        particles[t.l].f += f_l;
    }


    // ============================================================
    // KINETIC ENERGY
    //
    // Velocities are Å/fs.
    //
    // Conversion:
    //
    //   amu * Å²/fs²
    //
    // -> kcal/mol
    //
    // using the conversion factor already used throughout
    // this code.
    // ============================================================

    constexpr double kinetic_conversion = 0.502894;

    E_kinetic = 0.0;

    for (const auto& p : particles) {
        E_kinetic += 0.5 * p.m * p.v.norm2() * kinetic_conversion;
    }

    // ------------------------------------------------------------
    // Instantaneous temperature.
    //
    // For a system where center-of-mass translation has been
    // removed, 3N-3 is the more appropriate number of DOF.
    //
    // We keep the existing convention for compatibility unless
    // explicitly changed elsewhere.
    // ------------------------------------------------------------

    T_inst = (2.0 * E_kinetic) / (3.0 * params::n_particles * params::k_B);
}


double System::temperature() const {

    constexpr double kinetic_conversion =
        0.502894;

    double ke = 0.0;

    for (const auto& p : particles) {

        ke += 0.5 * p.m * p.v.norm2() * kinetic_conversion;
    }

    return
        (2.0 * ke) / (3.0 * params::n_particles * params::k_B);
}


void System::save_configuration(
    const std::string& filename
) const {

    std::ofstream file(filename);

    if (!file.is_open()) {

        std::cerr
            << "Error: Could not open file "
            << filename
            << " for writing\n";

        return;
    }

    // ------------------------------------------------------------
    // XYZ format
    // ------------------------------------------------------------

    file << particles.size() << "\n";

    file
        << "Benzene configuration - "
        << params::n_molecules
        << " molecule(s), Box size: "
        << params::box_size
        << " Angstrom\n";

    for (const auto& p : particles) {

        const std::string atom_symbol =
            (p.type == 0)
            ? "C"
            : "H";

        file
            << atom_symbol << " "
            << p.r.x << " "
            << p.r.y << " "
            << p.r.z << "\n";
    }

    file.close();
}

void System::print_bond_angle_diagnostics() const {
    std::cout << "\n====================================" << std::endl;
    std::cout << "Bond and Angle Diagnostics (per molecule)" << std::endl;
    std::cout << "====================================" << std::endl;

    for (int mol = 0; mol < params::n_molecules; ++mol) {
        const int base = mol * params::atoms_per_molecule;

        // --- C-C Bond Lengths ---
        std::vector<double> cc_bonds;
        for (int c = 0; c < 6; ++c) {
            int c_next = (c + 1) % 6;
            Vector3 dr = minimum_image(
                particles[base + c].r - particles[base + c_next].r,
                params::box_size
            );
            cc_bonds.push_back(dr.norm());
        }

        // --- C-H Bond Lengths ---
        std::vector<double> ch_bonds;
        for (int c = 0; c < 6; ++c) {
            Vector3 dr = minimum_image(
                particles[base + c].r - particles[base + 6 + c].r,
                params::box_size
            );
            ch_bonds.push_back(dr.norm());
        }

        // --- C-C-C Angles ---
        std::vector<double> ccc_angles;
        for (int c = 0; c < 6; ++c) {
            int c_prev = (c - 1 + 6) % 6;
            int c_next = (c + 1) % 6;

            Vector3 v1 = minimum_image(
                particles[base + c_prev].r - particles[base + c].r,
                params::box_size
            );
            Vector3 v2 = minimum_image(
                particles[base + c_next].r - particles[base + c].r,
                params::box_size
            );

            double cos_angle = v1.dot(v2) / (v1.norm() * v2.norm());
            cos_angle = std::max(-1.0, std::min(1.0, cos_angle));
            double angle = std::acos(cos_angle) * 180.0 / 3.14159265359;
            ccc_angles.push_back(angle);
        }

        // Compute statistics
        auto compute_stats = [](const std::vector<double>& values) {
            double min_val = values[0], max_val = values[0];
            double avg = 0;
            for (double v : values) {
                min_val = std::min(min_val, v);
                max_val = std::max(max_val, v);
                avg += v;
            }
            avg /= values.size();

            double var = 0;
            for (double v : values) {
                var += (v - avg) * (v - avg);
            }
            var /= values.size();

            return std::make_tuple(min_val, max_val, avg, var);
        };

        auto [cc_min, cc_max, cc_avg, cc_var] = compute_stats(cc_bonds);
        auto [ch_min, ch_max, ch_avg, ch_var] = compute_stats(ch_bonds);
        auto [ccc_min, ccc_max, ccc_avg, ccc_var] = compute_stats(ccc_angles);

        std::cout << "Molecule " << mol << ":\n";
        std::cout << "  C-C bonds (Å):   min=" << std::fixed << std::setprecision(6)
                  << cc_min << " max=" << cc_max << " avg=" << cc_avg
                  << " var=" << cc_var << "\n";
        std::cout << "  C-H bonds (Å):   min=" << ch_min << " max=" << ch_max
                  << " avg=" << ch_avg << " var=" << ch_var << "\n";
        std::cout << "  C-C-C angles (°): min=" << ccc_min << " max=" << ccc_max
                  << " avg=" << ccc_avg << " var=" << ccc_var << "\n";
    }
    std::cout << "====================================" << std::endl;
}
