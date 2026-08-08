# Liquid Benzene: Molecular Dynamics from First Principles

A molecular dynamics engine, written from scratch in C++, simulating 216
flexible benzene molecules (2592 atoms) at liquid density and room
temperature. No MD framework, no force-field library — every term in the
Hamiltonian, the Ewald sum, and the integrator is implemented and verified
against equilibrium statistical mechanics.

## The system

Benzene is modeled at atomistic resolution with an OPLS-AA–style force
field:

$$
U = \sum_{\text{bonds}} k_b(r-r_0)^2
  + \sum_{\text{angles}} k_\theta(\theta-\theta_0)^2
  + \sum_{i<j} 4\epsilon_{ij}\!\left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right]
  + \sum_{i<j} \frac{q_i q_j}{r_{ij}}
$$

LJ parameters follow Lorentz–Berthelot combining rules
($\sigma_{ij} = \tfrac12(\sigma_i+\sigma_j)$, $\epsilon_{ij}=\sqrt{\epsilon_i\epsilon_j}$).
Bonded 1–2 and 1–3 neighbors are excluded from the nonbonded sum; 1–4 pairs
are scaled by 1/2 — the standard OPLS convention, derived here directly from
the bond graph rather than hardcoded per molecule.

216 rigid hexagonal frames are placed on an FCC lattice sized to match the
experimental liquid density (0.8765 g/cm³) and given random in-plane
orientations, then relaxed by steepest-descent minimization before dynamics
begin.

## Electrostatics: Ewald summation

Coulomb interactions in a periodic system don't converge under a naive
cutoff — image charges make the lattice sum conditionally convergent. The
electrostatic energy is instead split via Ewald's method into a rapidly
converging real-space sum and a rapidly converging reciprocal-space sum:

$$
E_{\text{Coulomb}} =
\underbrace{\sum_{i<j} \frac{q_iq_j\,\text{erfc}(\alpha r_{ij})}{r_{ij}}}_{\text{real space}}
\;+\;
\underbrace{\frac{2\pi}{V}\sum_{\vec k \neq 0} \frac{e^{-k^2/4\alpha^2}}{k^2}\,|S(\vec k)|^2}_{\text{reciprocal space}}
\;-\;
\underbrace{\frac{\alpha}{\sqrt\pi}\sum_i q_i^2}_{\text{self-energy}}
$$

with structure factor $S(\vec k) = \sum_i q_i e^{i\vec k \cdot \vec r_i}$.
Forces are derived analytically for both sums, not by finite differences.
The damping parameter $\alpha$ and cutoff $k_{\max}$ are chosen so that the
real-space sum can be truncated at $r_c$ with negligible error, keeping the
dominant cost linear in $N$.

## Integration: BAOAB Langevin dynamics

Sampling the canonical (NVT) ensemble requires more than tacking friction
onto velocity-Verlet. The integrator here is BAOAB (Leimkuhler–Matthews), a
splitting of the Langevin SDE

$$
dr = v\,dt, \qquad
m\,dv = -\nabla U\,dt - \gamma m v\,dt + \sqrt{2\gamma m k_BT}\,dW
$$

into an exactly-solvable Ornstein–Uhlenbeck step (**O**) sandwiched between
symplectic force (**B**) and drift (**A**) half-steps. This ordering has
provably smaller configurational sampling error than Euler–Maruyama at
equal step size, which is what makes a 0.025 fs timestep with an explicit
(non-constrained) force field numerically stable and energy-conserving.

## Reducing $O(N^2)$ to $O(N)$

The naive double loop over all atom pairs is quadratic. A Verlet neighbor
list is built with a skin radius ($r_{\text{list}} = r_c + r_{\text{skin}}$)
and reused across steps, rebuilt only when the maximum atomic displacement
since the last build exceeds half the skin — the standard correctness
argument for lazy rebuilding. This turns the dominant cost of the simulation
from $O(N^2)$ into $O(N \cdot n_{\text{neighbors}})$.

## Observables and their theoretical footing

Every measured quantity is tied to a specific statistical-mechanics
identity, not just plotted for its own sake:

- **Radial distribution function** $g(r)$, resolved by atom type
  (C–C, C–H, H–H) — the structural fingerprint of the liquid, computed
  against the ideal-gas pair count for each shell.
- **Mean squared displacement** of molecular centers of mass, giving the
  self-diffusion coefficient via the Einstein relation
  $\text{MSD}(t) = 6Dt$.
- **Velocity autocorrelation function**, giving $D$ independently via the
  Green–Kubo relation $D = \tfrac13\int_0^\infty \langle v(0)\cdot v(t)\rangle\,dt$ —
  a consistency check against the MSD estimate.
- **Heat capacity** $C_V = \text{Var}(E_{\text{tot}}) / k_BT^2$ from
  total-energy fluctuations in the NVT ensemble.

Agreement between the Einstein and Green–Kubo diffusion coefficients, and a
first-shell C–C RDF peak near the known aromatic ring spacing, serve as the
correctness checks for the whole engine.

## Layout

```
md_sim/
  src/System.cpp        state, exclusions, force dispatch
  src/Potential.cpp      LJ, real-space Ewald, bonded terms — energies and forces
  src/Ewald.cpp           reciprocal-space sum, self-energy
  src/NeighborList.cpp   Verlet list construction and rebuild criterion
  src/Integrator.cpp     BAOAB
  src/Observable.cpp     g(r), MSD, VACF, Cv, trajectory output
  analysis.py            publication-quality plots from the raw .dat output
```

## Running it

```bash
cd md_sim
./compile.sh
./md_sim
python3 analysis.py
```

Simulation parameters (box size, temperature, force-field constants, Ewald
tuning) live in `params.h`.
