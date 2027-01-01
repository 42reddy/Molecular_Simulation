#include "Ewald.h"
#include "../params.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

namespace {
constexpr double PI = 3.14159265358979323846;
}

Ewald::Ewald(double alpha, int k_max, double box_size)
    : alpha(alpha), k_max(k_max), box_size(box_size)
{
    // Half of reciprocal space (spherical cutoff |n| <= k_max); -k is accounted
    // for by a factor of two in the energy and forces.
    const double g = 2.0 * PI / box_size;
    for (int nx = 0; nx <= k_max; ++nx) {
        for (int ny = (nx == 0 ? 0 : -k_max); ny <= k_max; ++ny) {
            for (int nz = (nx == 0 && ny == 0 ? 1 : -k_max); nz <= k_max; ++nz) {
                if (nx * nx + ny * ny + nz * nz > k_max * k_max) continue;
                const double k2 = g * g * (nx * nx + ny * ny + nz * nz);
                k_vectors.push_back({nx, ny, nz, std::exp(-k2 / (4.0 * alpha * alpha)) / k2});
            }
        }
    }
}

void Ewald::compute_forces(System& sys) {
    reciprocal_space(sys);
    self_energy(sys);
    scaled_pair_correction(sys);
}

void Ewald::reciprocal_space(System& sys) {
    const int N = sys.n();
    const double g = 2.0 * PI / box_size;
    const double V = box_size * box_size * box_size;

    // cos / sin of n * g * coordinate for every atom, built by recurrence
    std::vector<double> c[3], s[3], q(N);
    for (int d = 0; d < 3; ++d) {
        c[d].assign((k_max + 1) * N, 1.0);
        s[d].assign((k_max + 1) * N, 0.0);
    }
    for (int i = 0; i < N; ++i) {
        const Vector3& r = sys.particles[i].r;
        q[i] = sys.particles[i].q;
        const double x[3] = {r.x, r.y, r.z};
        for (int d = 0; d < 3; ++d) {
            const double c1 = std::cos(g * x[d]), s1 = std::sin(g * x[d]);
            for (int n = 1; n <= k_max; ++n) {
                const double cp = c[d][(n - 1) * N + i], sp = s[d][(n - 1) * N + i];
                c[d][n * N + i] = cp * c1 - sp * s1;
                s[d][n * N + i] = sp * c1 + cp * s1;
            }
        }
    }

    const int n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<double>> forces(n_threads, std::vector<double>(3 * N, 0.0));
    std::vector<double> energies(n_threads, 0.0);
    std::atomic<size_t> next{0};
    constexpr size_t chunk = 16;

    auto work = [&](int t) {
        std::vector<double> cr(N), ci(N);
        double* fx = forces[t].data();
        double* fy = fx + N;
        double* fz = fy + N;
        for (size_t begin = next.fetch_add(chunk); begin < k_vectors.size(); begin = next.fetch_add(chunk)) {
            const size_t end = std::min(begin + chunk, k_vectors.size());
            for (size_t m = begin; m < end; ++m) {
                const KVector& k = k_vectors[m];
                const double* cx = &c[0][k.nx * N];
                const double* sx = &s[0][k.nx * N];
                const double* cy = &c[1][std::abs(k.ny) * N];
                const double* sy = &s[1][std::abs(k.ny) * N];
                const double* cz = &c[2][std::abs(k.nz) * N];
                const double* sz = &s[2][std::abs(k.nz) * N];
                const double sgn_y = k.ny < 0 ? -1.0 : 1.0;
                const double sgn_z = k.nz < 0 ? -1.0 : 1.0;

                // exp(i k.r_i) and the structure factor S(k) = sum_i q_i exp(i k.r_i)
                double S_re = 0.0, S_im = 0.0;
                for (int i = 0; i < N; ++i) {
                    const double a = cx[i] * cy[i] - sx[i] * sgn_y * sy[i];
                    const double b = sx[i] * cy[i] + cx[i] * sgn_y * sy[i];
                    cr[i] = a * cz[i] - b * sgn_z * sz[i];
                    ci[i] = b * cz[i] + a * sgn_z * sz[i];
                    S_re += q[i] * cr[i];
                    S_im += q[i] * ci[i];
                }

                // E = k_e (4 pi / V) sum_half w |S|^2
                energies[t] += k.weight * (S_re * S_re + S_im * S_im);

                // F_i = k_e (8 pi / V) q_i sum_half w k (S_re sin(k.r_i) - S_im cos(k.r_i))
                const double kx = g * k.nx, ky = g * k.ny, kz = g * k.nz;
                for (int i = 0; i < N; ++i) {
                    const double coeff = k.weight * q[i] * (S_re * ci[i] - S_im * cr[i]);
                    fx[i] += coeff * kx;
                    fy[i] += coeff * ky;
                    fz[i] += coeff * kz;
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 1; t < n_threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();

    const double force_scale = params::k_e * 8.0 * PI / V;
    for (int t = 0; t < n_threads; ++t) {
        sys.E_potential += params::k_e * 4.0 * PI / V * energies[t];
        for (int i = 0; i < N; ++i) {
            sys.particles[i].f += Vector3(forces[t][i], forces[t][N + i], forces[t][2 * N + i]) * force_scale;
        }
    }
}

void Ewald::self_energy(System& sys) {
    // E_self = -k_e alpha / sqrt(pi) * sum_i q_i^2   (position independent)
    double sum_q2 = 0.0;
    for (const auto& p : sys.particles) sum_q2 += p.q * p.q;
    sys.E_potential -= params::k_e * alpha / std::sqrt(PI) * sum_q2;
}

void Ewald::scaled_pair_correction(System& sys) {
    // Excluded and 1-4 pairs are intramolecular.
    const int m = params::atoms_per_molecule;
    for (int base = 0; base < sys.n(); base += m) {
        for (int i = base; i < base + m; ++i) {
            for (int j = i + 1; j < base + m; ++j) {
                const double surplus = 1.0 - sys.scaling[i][j];
                if (surplus == 0.0) continue;

                Vector3 dr = sys.particles[j].r - sys.particles[i].r;
                dr.x -= box_size * std::round(dr.x / box_size);
                dr.y -= box_size * std::round(dr.y / box_size);
                dr.z -= box_size * std::round(dr.z / box_size);
                const double r = dr.norm();

                const double C = -surplus * params::k_e * sys.particles[i].q * sys.particles[j].q;
                const double erf_val = std::erf(alpha * r);
                const double gauss = 2.0 * alpha / std::sqrt(PI) * std::exp(-alpha * alpha * r * r);

                sys.E_potential += C * erf_val / r;
                const double dV_dr = C * (gauss / r - erf_val / (r * r));
                const Vector3 f = dr * (dV_dr / r);  // force on i
                sys.particles[i].f += f;
                sys.particles[j].f -= f;
            }
        }
    }
}
