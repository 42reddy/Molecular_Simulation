// Checks that forces are the gradient of the energy, and that NVE dynamics conserves it.
//
//   cd md_sim && ./tests/run_tests.sh
//
// Also writes test_config.txt (positions and the engine's potential energy) for the
// independent NumPy reference in tests/reference_energy.py.
#include "../src/System.h"
#include "../src/Integrator.h"
#include "../src/Ewald.h"
#include "../params.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

static void evaluate(System& sys, Ewald& ewald) {
    sys.compute_forces();
    ewald.compute_forces(sys);
}

static double kinetic(const System& sys) {
    double ke = 0.0;
    for (const auto& p : sys.particles) ke += 0.5 * 0.502894 * p.m * p.v.norm2();
    return ke;
}

int main() {
    System sys;
    sys.initialize_water();
    Ewald ewald(params::ewald_alpha, params::ewald_k_max, params::box_size);
    evaluate(sys, ewald);

    // Relax lattice overlaps (capped steepest descent), then a short thermostatted
    // run gives a generic, non-planar configuration
    for (int it = 0; it < 300; ++it) {
        evaluate(sys, ewald);
        double fmax = 0.0;
        for (const auto& p : sys.particles) fmax = std::max(fmax, p.f.norm());
        for (auto& p : sys.particles) p.r += p.f * (0.02 / fmax);
        sys.apply_periodic_bc();
    }
    BAOAB thermostat(1.0);
    for (int step = 0; step < 600; ++step) thermostat.step(sys, params::dt, params::T, &ewald);

    // 1. finite-difference forces
    evaluate(sys, ewald);
    std::vector<Vector3> f;
    for (const auto& p : sys.particles) f.push_back(p.f);
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> pick(0, sys.n() - 1);
    const double h = 1e-5;
    double worst = 0.0, sum_err2 = 0.0, sum_f2 = 0.0;
    for (int sample = 0; sample < 40; ++sample) {
        const int i = pick(rng);
        for (int d = 0; d < 3; ++d) {
            double* x = d == 0 ? &sys.particles[i].r.x : d == 1 ? &sys.particles[i].r.y : &sys.particles[i].r.z;
            const double x0 = *x;
            *x = x0 + h; evaluate(sys, ewald); const double up = sys.E_potential;
            *x = x0 - h; evaluate(sys, ewald); const double down = sys.E_potential;
            *x = x0;
            const double numeric = -(up - down) / (2 * h);
            const double analytic = d == 0 ? f[i].x : d == 1 ? f[i].y : f[i].z;
            const double err = analytic - numeric;
            worst = std::max(worst, std::fabs(err));
            sum_err2 += err * err;
            sum_f2 += numeric * numeric;
        }
    }
    const double rel = std::sqrt(sum_err2 / sum_f2);
    std::printf("forces vs finite difference: relative RMS error %.2e, worst %.2e kcal/mol/A  %s\n",
                rel, worst, rel < 1e-4 ? "PASS" : "FAIL");

    // Positions and energy for the independent reference
    evaluate(sys, ewald);
    FILE* out = std::fopen("test_config.txt", "w");
    std::fprintf(out, "%.12f\n", sys.E_potential);
    for (const auto& p : sys.particles) std::fprintf(out, "%.12f %.12f %.12f\n", p.r.x, p.r.y, p.r.z);
    std::fclose(out);

    // 2. energy conservation without a thermostat
    BAOAB nve(0.0);
    const double E0 = sys.E_potential + kinetic(sys);
    double max_dev = 0.0, sum_t = 0, sum_e = 0, sum_tt = 0, sum_te = 0, sum_ke = 0;
    const int n = 2000;
    for (int step = 1; step <= n; ++step) {
        nve.step(sys, params::dt, params::T, &ewald);
        const double ke = kinetic(sys);
        const double E = sys.E_potential + ke;
        const double t = step * params::dt;
        max_dev = std::max(max_dev, std::fabs(E - E0));
        sum_t += t; sum_e += E; sum_tt += t * t; sum_te += t * E; sum_ke += ke;
    }
    const double slope = (n * sum_te - sum_t * sum_e) / (n * sum_tt - sum_t * sum_t);
    const double drift = slope * n * params::dt;
    const double mean_ke = sum_ke / n;
    std::printf("NVE, %d steps: max |E - E0| %.2f, drift %.2f kcal/mol (kinetic energy %.0f)  %s\n",
                n, max_dev, drift, mean_ke, std::fabs(drift) < 0.005 * mean_ke ? "PASS" : "FAIL");
    return 0;
}
