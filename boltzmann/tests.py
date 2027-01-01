import math

import torch

import params
from coordinates import (Chart, haar_from_quaternion, matrix_from_quaternion, ordered_inverse,
                         ordered_positions, quaternion_from_haar, quaternion_from_matrix)
from flow import CIRCLE, LINE, UNIT, AutoregressiveFlow, transform
from generate import lattice
from observable import pareto_k
from potential import Hamiltonian
from system import System
from train import Augment


def check(name, err, tol):
    print(f"{name:58s} {err:10.2e}  {'ok' if err < tol else 'FAIL'}")
    return err < tol


def configuration(system, n=3):
    x = lattice(system, n, "cpu").double()
    return x + 0.03 * torch.randn_like(x)


def forces_are_gradient():
    system = System(4)
    H = Hamiltonian(system)
    x = configuration(system)
    f = H.forces(x)[0]
    d = torch.randn_like(x)
    h = 1e-5
    numeric = -(H.energy(x + h * d) - H.energy(x - h * d)) / (2 * h)
    return check("forces = -grad U (finite difference)", float(((f * d).sum((1, 2, 3)) / numeric - 1).abs().max()), 1e-5)


def ewald_independent_of_alpha():
    system = System(4)
    x = configuration(system)
    a = Hamiltonian(system, alpha=3.6 / system.r_cut).energy(x)
    b = Hamiltonian(system, alpha=4.2 / system.r_cut).energy(x)
    return check("Ewald energy independent of alpha (kcal/mol)", float((a - b).abs().max()), 2e-3)


def madelung():
    # rock salt, 8 unit charges in a box of side 2 : E = -4 * 1.747565 k_e
    system = System(1, box=2.0)
    n = torch.cartesian_prod(*[torch.arange(2.0, dtype=torch.float64)] * 3)
    q = (-1.0) ** n.sum(1)
    alpha, L = 5.0, 2.0
    H = Hamiltonian(system, alpha=alpha, n_max=12, sphere=False)
    phase = n @ H.k.T
    E = (((q @ torch.cos(phase)) ** 2 + (q @ torch.sin(phase)) ** 2) @ H.a_k)
    E = E - params.k_e * alpha / math.sqrt(math.pi) * 8
    d = n[:, None] - n[None]
    d = d - L * torch.round(d / L)
    r = d.norm(dim=-1) + torch.eye(8)
    real = q[:, None] * q[None] * torch.erfc(alpha * r) / r
    real.fill_diagonal_(0)
    E = E + 0.5 * params.k_e * real.sum()
    return check("Madelung constant of NaCl", abs(float(E) / (-4 * params.k_e) - 1.7475645946), 1e-6)


def symmetries_preserve_energy():
    system = System(8)
    H = Hamiltonian(system)
    x = configuration(system, 16)
    y = Augment(system, "cpu")(x)
    y[:, 0] += system.box
    return check("U invariant under cube group, relabelling, images", float((H.energy(x) - H.energy(y)).abs().max()), 1e-8)


def haar_chart():
    q = torch.randn(200000, 4, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    h = haar_from_quaternion(q)
    R = matrix_from_quaternion(q)
    R2 = matrix_from_quaternion(quaternion_from_haar(h))
    ok = check("rotation -> Haar cube -> rotation", float((R - R2).abs().max()), 1e-6)
    ok &= check("quaternion from rotation matrix", float((matrix_from_quaternion(quaternion_from_matrix(R)) - R).abs().max()), 1e-10)
    m2 = (h ** 2).mean(0)
    return ok & check("Haar coordinates uniform (second moments)", float((m2 - 1 / 3).abs().max()), 5e-3)


def ordering():
    s = torch.rand(100, 5, dtype=torch.float64)
    x, logdet = ordered_positions(s)
    J = torch.autograd.functional.jacobian(lambda t: ordered_positions(t)[0], s[0])
    ok = check("ordered positions invert", float((ordered_inverse(x) - s).abs().max()), 1e-8)
    return ok & check("ordered positions log Jacobian", abs(float(torch.linalg.slogdet(J)[1] - logdet[0])), 1e-8)


def chart_roundtrip_and_jacobian():
    system = System(3)
    chart = Chart(system)
    x = configuration(system, 64)
    chart.fit(x)
    v, jac, ok = chart.to_flow(x)
    anchor = torch.remainder(chart.rigid_decomposition(x)[0][:, 0] / system.box, 1.0)
    y, jac2, ok2 = chart.from_flow(v, anchor)
    d = y[:, :, None] - x[:, None]
    d = d - system.box * torch.round(d / system.box)
    passed = check("configuration -> flow variables -> configuration", float(d.abs().amax((-1, -2)).min(-1).values.max()), 1e-5)
    passed &= check("Jacobian agrees in both directions", float((jac - jac2).abs().max()), 1e-5)

    def flat(u):
        return chart.from_flow(u[None, 3:], u[None, :3])[0].flatten()

    z = torch.cat([anchor[0], v[0]])
    J = torch.autograd.functional.jacobian(flat, z)
    passed &= check("analytic log Jacobian vs full autograd determinant", abs(float(torch.linalg.slogdet(J)[1] - jac2[0])), 1e-6)
    return passed


def splines():
    ok = True
    K = 8
    for kind, name in ((LINE, "line"), (UNIT, "interval"), (CIRCLE, "circle")):
        p = torch.randn(3 * K + 2, dtype=torch.float64).expand(20001, -1)
        lo, hi = (-8.0, 8.0) if kind == LINE else (0.0, 1.0)
        x = torch.linspace(lo, hi, 20001, dtype=torch.float64)
        y, logd = transform(x, p, kind, K)
        back = transform(y, p, kind, K, inverse=True)[0]
        d = back - x
        if kind == CIRCLE:
            d = d - torch.round(d)
        ok &= check(f"{name} spline inverts", float(d.abs().max()), 1e-6)
        density = logd.exp()
        if kind == LINE:
            density = density * torch.exp(-0.5 * y * y) / math.sqrt(2 * math.pi)
        ok &= check(f"{name} spline density normalised", abs(float(torch.trapezoid(density, x)) - 1), 2e-3)
    return ok


def flow_is_exact():
    flow = AutoregressiveFlow(3, d_model=32, n_layers=2, n_heads=4, n_bins=6).eval()
    with torch.no_grad():
        flow.head.normal_(0, 0.1)
    v, logq = flow.sample(64)
    with torch.no_grad():
        logq2 = flow.log_prob(v)
    return check("sampled log q = evaluated log q (per coordinate)", float((logq - logq2).abs().max() / flow.n), 1e-4)


def pareto_estimator():
    lw = -0.5 * torch.log(torch.rand(400000, dtype=torch.float64))
    return check("Pareto k of a k = 0.5 tail", abs(pareto_k(lw) - 0.5), 0.08)


if __name__ == "__main__":
    torch.manual_seed(0)
    results = [test() for test in (forces_are_gradient, ewald_independent_of_alpha, madelung,
                                   symmetries_preserve_energy, haar_chart, ordering,
                                   chart_roundtrip_and_jacobian, splines, flow_is_exact, pareto_estimator)]
    print(f"\n{sum(results)}/{len(results)} passed")
    raise SystemExit(0 if all(results) else 1)
