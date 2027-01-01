#include "Potential.h"
#include "../params.h"
#include <cmath>

std::tuple<Vector3, double> potential_lj(
    const Particle& p1,
    const Particle& p2,
    const Vector3& dr,
    double r,
    double r2
) {
    // Lorentz Berthelot mixing rules
    const double sigma_i = (p1.type == 0) ? params::sigma_C : params::sigma_H;
    const double sigma_j = (p2.type == 0) ? params::sigma_C : params::sigma_H;
    const double epsilon_i = (p1.type == 0) ? params::epsilon_C : params::epsilon_H;
    const double epsilon_j = (p2.type == 0) ? params::epsilon_C : params::epsilon_H;

    const double sigma = 0.5 * (sigma_i + sigma_j);

    const double epsilon = std::sqrt(epsilon_i * epsilon_j);

    if (r < 1e-12 || epsilon < 1e-12) {
        return {Vector3(0, 0, 0), 0.0};
    }

    const double sr2 = (sigma * sigma) / r2;
    const double sr6 = sr2 * sr2 * sr2;
    const double sr12 = sr6 * sr6;

    // Potential
    const double V = 4.0 * epsilon * (sr12 - sr6);

    // dV/dr
    const double dV_dr =
        4.0 * epsilon *
        (-12.0 * sr12 / r
         + 6.0 * sr6 / r);

    // Unit vector from i -> j
    const Vector3 r_hat = dr / r;

    // Force on particle i:
    // F_i = dV/dr * r_hat
    const Vector3 f = r_hat * dV_dr;

    return {f, V};
}

double potential_coulomb_ewald(
    const Particle& p1,
    const Particle& p2,
    const Vector3& dr,
    double r
) {
    // Ewald real space potential:
    //
    // V(r) = k_e q_i q_j erfc(alpha*r) / r

    if (r < 1e-12) {
        return 0.0;
    }

    const double alpha = params::ewald_alpha;
    const double q_prod = p1.q * p2.q;

    const double alpha_r = alpha * r;

    const double erfc_val =
        std::erfc(alpha_r);

    return params::k_e *
           q_prod *
           erfc_val /
           r;
}


Vector3 coulomb_force_ewald(
    const Particle& p1,
    const Particle& p2,
    const Vector3& dr,
    double r
) {
    // dr = r_j - r_i
    //
    // V(r) = k q_i q_j erfc(alpha*r) / r
    //
    // dV/dr =
    //
    // -k q_i q_j [
    //      erfc(alpha*r)/r^2
    //      +
    //      2 alpha exp(-alpha^2 r^2)/(sqrt(pi)*r)
    //   ]
    //
    // F_i = dV/dr * dr/r

    if (r < 1e-12) {
        return Vector3(0, 0, 0);
    }

    constexpr double sqrt_pi = 1.772453850905516;

    const double alpha = params::ewald_alpha;
    const double q_prod = p1.q * p2.q;

    const double alpha_r = alpha * r;
    const double erfc_val = std::erfc(alpha_r);
    const double exp_val = std::exp(-alpha_r * alpha_r);

    const double dV_dr =
        -params::k_e *
        q_prod *
        (erfc_val / (r * r) + 2.0 * alpha * exp_val / (sqrt_pi * r));

    // Unit vector from i -> j
    const Vector3 r_hat = dr / r;

    return r_hat * dV_dr;
}


std::tuple<Vector3, double> potential_bond(
    const Particle& p1,
    const Particle& p2,
    const Vector3& dr,
    double r
) {
    // Harmonic bond:
    //
    // V = k (r-r0)^2

    if (r < 1e-12) {
        return {
            Vector3(0, 0, 0), 0.0
        };
    }

    const double r0 =
        (p1.type == 0 && p2.type == 0)
        ? params::r_CC
        : params::r_CH;

    const double dr_dev = r - r0;

    const double V =
        params::k_bond *
        dr_dev *
        dr_dev;

    const double dV_dr =
        2.0 *
        params::k_bond *
        dr_dev;

    // Force on particle i.
    //
    // dr = r_j - r_i
    //
    // F_i = dV/dr * dr/r

    const Vector3 r_hat = dr / r;

    const Vector3 f = r_hat * dV_dr;

    return {
        f, V
    };
}


// Analytic gradient of the dihedral angle after Blondel & Karplus,
// J. Comput. Chem. 17, 1132 (1996); free of the singularity at phi = 0 or 180.
double potential_torsion(
    const Vector3& F,
    const Vector3& G,
    const Vector3& H,
    double v2,
    Vector3& f_i,
    Vector3& f_j,
    Vector3& f_k,
    Vector3& f_l
) {
    const Vector3 A = F.cross(G);
    const Vector3 B = H.cross(G);
    const double A2 = A.norm2();
    const double B2 = B.norm2();
    const double g = G.norm();

    if (A2 < 1e-12 || B2 < 1e-12 || g < 1e-12) {
        f_i = f_j = f_k = f_l = Vector3(0, 0, 0);
        return 0.0;
    }

    const double phi = std::atan2(B.cross(A).dot(G) / g, A.dot(B));
    const double dV_dphi = v2 * std::sin(2.0 * phi);

    // dphi/dr for each atom
    const Vector3 d_i = A * (-g / A2);
    const Vector3 d_l = B * (g / B2);
    const Vector3 cross_term = A * (F.dot(G) / (A2 * g)) - B * (H.dot(G) / (B2 * g));
    const Vector3 d_j = -d_i + cross_term;
    const Vector3 d_k = -d_l - cross_term;

    f_i = d_i * (-dV_dphi);
    f_j = d_j * (-dV_dphi);
    f_k = d_k * (-dV_dphi);
    f_l = d_l * (-dV_dphi);

    return 0.5 * v2 * (1.0 - std::cos(2.0 * phi));
}


std::tuple<Vector3, Vector3, double>
potential_angle_forces(
    const Vector3& rij,
    const Vector3& rkj,
    const Particle& pi,
    const Particle& pk,
    bool is_ccc_angle
) {
    const double rij_norm = rij.norm();
    const double rkj_norm = rkj.norm();

    if (rij_norm < 1e-12 ||
        rkj_norm < 1e-12) {

        return {
            Vector3(0, 0, 0),
            Vector3(0, 0, 0),
            0.0
        };
    }

    // cos(theta)
    double cos_theta = rij.dot(rkj) / (rij_norm * rkj_norm);

    cos_theta = std::max(-1.0, std::min(1.0, cos_theta));

    const double theta = std::acos(cos_theta);

    const double sin_theta = std::sqrt( std::max(0.0, 1.0 - cos_theta * cos_theta)
        );

    if (sin_theta < 1e-8) {
        return {
            Vector3(0, 0, 0),
            Vector3(0, 0, 0),
            0.0
        };
    }

    const double theta_0 =
        is_ccc_angle
        ? params::theta_CCC
        : params::theta_CCH;

    const double dtheta =
        theta - theta_0;

    // V(theta) = k (theta-theta0)^2
    const double V =
        params::k_angle *
        dtheta *
        dtheta;

    const double dV_dtheta =
        2.0 *
        params::k_angle *
        dtheta;

    // ------------------------------------------------------------
    // Perpendicular components.
    //
    // rij = r_i - r_j
    // rkj = r_k - r_j
    //
    // These remove the component parallel to the other bond.
    // ------------------------------------------------------------

    const double dot =
        rij.dot(rkj);

    Vector3 perp_i = rkj - rij * (dot / (rij_norm * rij_norm));

    Vector3 perp_k = rij - rkj * (dot / (rkj_norm * rkj_norm));

    // ------------------------------------------------------------
    // Forces
    //
    // |perp_i| = |rkj| sin(theta) and |perp_k| = |rij| sin(theta), and
    // |d theta / d r_i| = 1 / |rij|, so both forces carry 1 / (|rij| |rkj|):
    //
    // F_i = dV/dtheta * perp_i / (rij_norm * rkj_norm * sin(theta))
    // F_k = dV/dtheta * perp_k / (rij_norm * rkj_norm * sin(theta))
    // ------------------------------------------------------------

    const double force_scale = dV_dtheta / (rij_norm * rkj_norm * sin_theta);

    Vector3 f_i = perp_i * force_scale;

    Vector3 f_k = perp_k * force_scale;

    return {
        f_i, f_k, V
    };
}
