import math

# same constants as md_sim/params.h ; units: A, fs, amu, kcal/mol, e

atoms_per_molecule = 12
volume_per_molecule = 31.8 ** 3 / 216

T = 298.15
k_B = 0.001987
k_e = 332.0636
accel_unit = 4.184e-4                      # (kcal/mol/A/amu) -> A/fs^2

mass_C, mass_H = 12.0, 1.008
sigma_C, epsilon_C, q_C = 3.55, 0.070, -0.115
sigma_H, epsilon_H, q_H = 2.50, 0.030, 0.115

r_CC, r_CH, k_bond = 1.40, 1.09, 400.0
theta_0 = 2.0 * math.pi / 3.0
k_angle = 70.0

r_cut = 6.0
ewald_tol = 1e-5
ewald_alpha_rcut = 3.2                     # erfc(3.2) ~ 6e-6
