#ifndef OBSERVABLE_H
#define OBSERVABLE_H

#include "System.h"
#include "Vector3.h"
#include <vector>
#include <fstream>

class Observable {
public:
    Observable();

    void compute(const System& sys);
    void save(const std::string& filename) const;
    void print_trajectory(const System& sys, std::ofstream& traj_file) const;

    void save_rdf(const std::string& filename) const;
    void save_msd(const std::string& filename) const;

    // Correlates the stored molecule-COM velocity history to build the
    // velocity autocorrelation function and its Green-Kubo diffusion
    // coefficient. Must be called after the run, once velocity_history
    // is fully populated.
    void compute_vacf(int max_lag = -1);
    void save_vacf(const std::string& filename) const;

    // Diffusion coefficient from the late-time (diffusive-regime) slope
    // of MSD(t), via the Einstein relation D = slope / 6. Å^2/ps.
    double diffusion_coefficient_msd(double fit_start_fraction = 0.5) const;

    // Constant-volume heat capacity from total energy fluctuations in
    // the canonical ensemble: Cv = <(dE)^2> / (kB T^2). kcal/(mol*K).
    // The first equilibration_fraction of frames is discarded.
    double heat_capacity(double T, double equilibration_fraction = 0.2) const;

    std::vector<double> rdf_C_C;
    std::vector<double> rdf_C_H;
    std::vector<double> rdf_H_H;

    std::vector<double> times;
    std::vector<double> E_kin;
    std::vector<double> E_pot;
    std::vector<double> E_tot;
    std::vector<double> temperatures;

    std::vector<double> msd;          // Å^2, molecule-COM mean squared displacement
    std::vector<double> vacf_time;    // fs
    std::vector<double> vacf;         // normalized, vacf[0] = 1
    double D_vacf = 0.0;              // Å^2/ps, filled by compute_vacf()

    int n_frames = 0;

private:
    std::vector<int> rdf_count_C_C;
    std::vector<int> rdf_count_C_H;
    std::vector<int> rdf_count_H_H;

    std::vector<Vector3> mol_com_r0;
    bool msd_initialized = false;

    // [frame][molecule], mass-weighted COM velocity - averaging out
    // intramolecular vibration so what's left is translational diffusion.
    std::vector<std::vector<Vector3>> com_velocity_history;

    Vector3 molecule_com_position(const System& sys, int mol) const;
    Vector3 molecule_com_velocity(const System& sys, int mol) const;

    void compute_rdf(const System& sys);
    void compute_msd(const System& sys);
    void record_com_velocities(const System& sys);
};

#endif
