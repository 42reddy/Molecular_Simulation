#include "Observable.h"
#include "../params.h"
#include <cmath>
#include <iostream>

Observable::Observable() {
    rdf_C_C.resize(params::n_rdf_bins, 0);
    rdf_C_H.resize(params::n_rdf_bins, 0);
    rdf_H_H.resize(params::n_rdf_bins, 0);

    rdf_count_C_C.resize(params::n_rdf_bins, 0);
    rdf_count_C_H.resize(params::n_rdf_bins, 0);
    rdf_count_H_H.resize(params::n_rdf_bins, 0);
}

void Observable::compute(const System& sys) {
    // Frames are recorded every params::n_save integrator steps, so the
    // real elapsed time per frame is n_save * dt, not dt.
    times.push_back(n_frames * params::n_save * params::dt);
    E_kin.push_back(sys.E_kinetic);
    E_pot.push_back(sys.E_potential);
    E_tot.push_back(sys.E_kinetic + sys.E_potential);
    temperatures.push_back(sys.T_inst);

    compute_rdf(sys);
    compute_msd(sys);
    record_com_velocities(sys);

    n_frames++;
}

Vector3 Observable::molecule_com_position(const System& sys, int mol) const {
    const int base = mol * params::atoms_per_molecule;
    Vector3 com;
    double total_mass = 0.0;
    for (int a = 0; a < params::atoms_per_molecule; ++a) {
        const int idx = base + a;
        const double m = sys.particles[idx].m;
        com += sys.unwrapped_position(idx) * m;
        total_mass += m;
    }
    return com / total_mass;
}

Vector3 Observable::molecule_com_velocity(const System& sys, int mol) const {
    const int base = mol * params::atoms_per_molecule;
    Vector3 v_com;
    double total_mass = 0.0;
    for (int a = 0; a < params::atoms_per_molecule; ++a) {
        const int idx = base + a;
        const double m = sys.particles[idx].m;
        v_com += sys.particles[idx].v * m;
        total_mass += m;
    }
    return v_com / total_mass;
}

void Observable::compute_msd(const System& sys) {
    if (!msd_initialized) {
        mol_com_r0.resize(params::n_molecules);
        for (int mol = 0; mol < params::n_molecules; ++mol) {
            mol_com_r0[mol] = molecule_com_position(sys, mol);
        }
        msd_initialized = true;
    }

    double sum_sq = 0.0;
    for (int mol = 0; mol < params::n_molecules; ++mol) {
        const Vector3 dr = molecule_com_position(sys, mol) - mol_com_r0[mol];
        sum_sq += dr.norm2();
    }
    msd.push_back(sum_sq / params::n_molecules);
}

void Observable::record_com_velocities(const System& sys) {
    std::vector<Vector3> v_com(params::n_molecules);
    for (int mol = 0; mol < params::n_molecules; ++mol) {
        v_com[mol] = molecule_com_velocity(sys, mol);
    }
    com_velocity_history.push_back(std::move(v_com));
}

void Observable::compute_rdf(const System& sys) {
    double dr = params::rdf_max / params::n_rdf_bins;
    double box = params::box_size;
    double box_half = box * 0.5;

    for (int i = 0; i < sys.n(); i++) {
        for (int j = i + 1; j < sys.n(); j++) {
            Vector3 dr_vec = sys.particles[j].r - sys.particles[i].r;

            if (dr_vec.x > box_half) dr_vec.x -= box;
            else if (dr_vec.x < -box_half) dr_vec.x += box;

            if (dr_vec.y > box_half) dr_vec.y -= box;
            else if (dr_vec.y < -box_half) dr_vec.y += box;

            if (dr_vec.z > box_half) dr_vec.z -= box;
            else if (dr_vec.z < -box_half) dr_vec.z += box;

            double r = dr_vec.norm();
            if (r < params::rdf_max) {
                int bin = static_cast<int>(r / dr);
                if (bin < params::n_rdf_bins) {
                    int type_i = sys.particles[i].type;
                    int type_j = sys.particles[j].type;

                    if (type_i == 0 && type_j == 0) {
                        rdf_count_C_C[bin]++;
                    } else if ((type_i == 0 && type_j == 1) || (type_i == 1 && type_j == 0)) {
                        rdf_count_C_H[bin]++;
                    } else {
                        rdf_count_H_H[bin]++;
                    }
                }
            }
        }
    }
}

void Observable::save(const std::string& filename) const {
    std::ofstream file(filename);

    file << "Time(fs)\tE_kin\tE_pot\tE_tot\tT(K)\n";
    for (int i = 0; i < (int)times.size(); i++) {
        file << times[i] << "\t" << E_kin[i] << "\t" << E_pot[i] << "\t"
             << E_tot[i] << "\t" << temperatures[i] << "\n";
    }

    file.close();
}

void Observable::save_rdf(const std::string& filename) const {
    std::ofstream file(filename);
    file << "r(Angstrom)\tg_CC\tg_CH\tg_HH\n";

    if (n_frames == 0) {
        file.close();
        return;
    }

    const double dr = params::rdf_max / params::n_rdf_bins;
    const double V = params::box_size * params::box_size * params::box_size;
    const double N_C = params::n_molecules * 6.0;
    const double N_H = params::n_molecules * 6.0;
    const double pi = 3.14159265359;

    for (int bin = 0; bin < params::n_rdf_bins; ++bin) {
        const double r_lo = bin * dr;
        const double r_hi = r_lo + dr;
        const double shell_vol = (4.0 / 3.0) * pi * (r_hi * r_hi * r_hi - r_lo * r_lo * r_lo);

        // i<j pair loop counts each unlike pair once and each like pair
        // once, so the "ideal gas" expected counts use the corresponding
        // combinatorial factors (n choose 2 for like pairs, N_C*N_H for
        // unlike pairs).
        const double ideal_CC = 0.5 * N_C * (N_C - 1.0) / V * shell_vol;
        const double ideal_HH = 0.5 * N_H * (N_H - 1.0) / V * shell_vol;
        const double ideal_CH = N_C * N_H / V * shell_vol;

        const double r_mid = r_lo + 0.5 * dr;
        const double g_CC = (ideal_CC > 0.0) ? rdf_count_C_C[bin] / (n_frames * ideal_CC) : 0.0;
        const double g_CH = (ideal_CH > 0.0) ? rdf_count_C_H[bin] / (n_frames * ideal_CH) : 0.0;
        const double g_HH = (ideal_HH > 0.0) ? rdf_count_H_H[bin] / (n_frames * ideal_HH) : 0.0;

        file << r_mid << "\t" << g_CC << "\t" << g_CH << "\t" << g_HH << "\n";
    }

    file.close();
}

void Observable::save_msd(const std::string& filename) const {
    std::ofstream file(filename);
    file << "Time(fs)\tMSD(Ang^2)\n";
    for (size_t i = 0; i < msd.size(); ++i) {
        file << times[i] << "\t" << msd[i] << "\n";
    }
    file.close();
}

double Observable::diffusion_coefficient_msd(double fit_start_fraction) const {
    const int n = static_cast<int>(msd.size());
    const int start = static_cast<int>(n * fit_start_fraction);
    if (n - start < 2) return 0.0;

    double sum_t = 0.0, sum_msd = 0.0, sum_tt = 0.0, sum_tmsd = 0.0;
    const int count = n - start;
    for (int i = start; i < n; ++i) {
        sum_t += times[i];
        sum_msd += msd[i];
        sum_tt += times[i] * times[i];
        sum_tmsd += times[i] * msd[i];
    }

    const double denom = count * sum_tt - sum_t * sum_t;
    if (std::abs(denom) < 1e-12) return 0.0;

    const double slope = (count * sum_tmsd - sum_t * sum_msd) / denom;  // Å^2/fs

    // Einstein relation in 3D: MSD(t) = 6*D*t
    return (slope / 6.0) * 1000.0;  // Å^2/fs -> Å^2/ps
}

void Observable::compute_vacf(int max_lag) {
    const int n = static_cast<int>(com_velocity_history.size());
    if (n < 2) return;

    if (max_lag < 0 || max_lag >= n) {
        max_lag = n / 2;  // leave enough origins per lag for a stable average
    }

    const double frame_dt = params::n_save * params::dt;

    std::vector<double> raw(max_lag + 1, 0.0);
    for (int lag = 0; lag <= max_lag; ++lag) {
        double sum = 0.0;
        const int n_origins = n - lag;
        for (int t0 = 0; t0 < n_origins; ++t0) {
            for (int mol = 0; mol < params::n_molecules; ++mol) {
                sum += com_velocity_history[t0][mol].dot(com_velocity_history[t0 + lag][mol]);
            }
        }
        raw[lag] = sum / (n_origins * params::n_molecules);
    }

    vacf_time.assign(max_lag + 1, 0.0);
    vacf.assign(max_lag + 1, 0.0);
    for (int lag = 0; lag <= max_lag; ++lag) {
        vacf_time[lag] = lag * frame_dt;
        vacf[lag] = (raw[0] > 0.0) ? raw[lag] / raw[0] : 0.0;
    }

    // Green-Kubo: D = (1/3) * integral_0^inf <v(0).v(t)> dt, using the
    // raw (unnormalized) correlation, trapezoidal quadrature.
    double integral = 0.0;
    for (int lag = 0; lag < max_lag; ++lag) {
        integral += 0.5 * (raw[lag] + raw[lag + 1]) * frame_dt;  // Å^2/fs
    }
    D_vacf = (integral / 3.0) * 1000.0;  // Å^2/fs -> Å^2/ps
}

void Observable::save_vacf(const std::string& filename) const {
    std::ofstream file(filename);
    file << "Time(fs)\tVACF(normalized)\n";
    for (size_t i = 0; i < vacf.size(); ++i) {
        file << vacf_time[i] << "\t" << vacf[i] << "\n";
    }
    file.close();
}

double Observable::heat_capacity(double T, double equilibration_fraction) const {
    const int n = static_cast<int>(E_tot.size());
    const int start = static_cast<int>(n * equilibration_fraction);
    if (n - start < 2) return 0.0;

    double mean = 0.0;
    for (int i = start; i < n; ++i) mean += E_tot[i];
    mean /= (n - start);

    double var = 0.0;
    for (int i = start; i < n; ++i) {
        const double d = E_tot[i] - mean;
        var += d * d;
    }
    var /= (n - start);

    return var / (params::k_B * T * T);
}

void Observable::print_trajectory(const System& sys, std::ofstream& traj_file) const {
    traj_file << sys.n() << "\n";
    traj_file << "Frame " << n_frames << "\n";

    for (const auto& p : sys.particles) {
        char atom_name = (p.type == 0) ? 'C' : 'H';
        traj_file << atom_name << " " << p.r.x << " " << p.r.y << " " << p.r.z << "\n";
    }
}
