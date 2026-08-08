# OPLS-AA Benzene Simulation - Current Status

## Completed Fixes

### 1. Single Molecule Setup
- Changed from 7 benzene molecules to 1 for focused debugging
- Moved molecule center from (1,1,1) to box center (25,25,25) to avoid periodic boundary wrapping
- Increased box size from 25 Å to 50 Å

### 2. Angle Force Calculation - CRITICAL FIX
**Previous Issue:** Incorrect perpendicular component calculation using `rij` instead of `rkj`
```cpp
// WRONG (was using rij as basis vector):
Vector3 f_i = (rij / rij_norm - rij * (cos_theta / rij.norm2())) * (force_mag / rij_norm);

// CORRECT (use rkj for perpendicular component to rij):
Vector3 perp_i = rkj - rij * (rkj.dot(rij) / rij.norm2());
double force_factor = dV_dtheta / sin_theta / (rij_norm * rkj_norm);
Vector3 f_i = perp_i * force_factor;
```

**Why:** For angle i-j-k, force on i must be:
- Perpendicular to bond rij 
- In the plane defined by rij and rkj
- Magnitude: (dV/dθ / sin θ) / (|rij| × |rkj|)

### 3. Output Fixes
- Fixed atom labeling: 'C' for carbon (was 'O'), 'H' for hydrogen
- Updated Observable.h and Observable.cpp variable names (rdf_O_O → rdf_C_C, etc.)

### 4. Timestep Reduction
- Reduced from 0.001 fs to 0.0001 fs for better numerical stability
- Increased steps from 10,000 to 100,000 (for 10 ps simulation)

## Current Issue: Energy Explosion

Despite fixes, potential energy grows rapidly:
- t=0:   E_pot = -5.58 kcal/mol (stable)
- t=0.1ps: E_pot = -1.76 kcal/mol (with dt=0.0001 fs)
- t=0.2ps: E_pot = +26.78 kcal/mol
- t=1.0ps: E_pot = +2730 kcal/mol

### Observations
1. **Smaller timestep helps** but doesn't solve the problem - energy still grows
2. **Even without bonds/angles**, LJ+Coulomb energy explodes (though differently)
3. **Kinetic energy also grows** - temperature rises from 0K to 333K over 1ps
4. **Smooth growth** (not sudden spike) suggests systematic energy input, not numerical instability

### Likely Root Causes

#### Possibility 1: OPLS-AA Parameter Incompatibility
The current parameters may be incorrect for standard OPLS-AA:
- **Sigma values:** C=3.55Å, H=2.50Å (seem reasonable)
- **Epsilon values:** C=0.070 kcal/mol, H=0.030 kcal/mol (appear very weak)
- **Bond k:** 400 kcal/(mol·Å²) (reasonable)
- **Angle k:** 70 kcal/(mol·rad²) (reasonable but could be weak for aromatic)

#### Possibility 2: 1-2, 1-3 Exclusion Not Working
If bonded atoms are being included in LJ/Coulomb calculations, this creates:
- Huge repulsive forces between atoms that should be bonded
- Energy explosion as atoms try to separate

**Current Implementation Status:**
- Build_exclusions() correctly marks 1-2 (scale=0), 1-3 (scale=0), 1-4 (scale=0.5)
- Compute_forces() applies scaling: `if (scale == 0.0) continue;`
- Appears correct but needs verification

#### Possibility 3: Angle Force Geometry Issues
Even with the fix, there could be edge cases:
- Angles near 0° or 180° (sin θ → 0, causing division by zero check)
- Numerical stability of perpendicular component calculation

## Next Debugging Steps

1. **Add diagnostic output:**
   - Print all C-C bond distances every 10 steps
   - Print all C-C-C angle values every 10 steps
   - Print energy breakdown (LJ, Coulomb, Bond, Angle separately)

2. **Verify exclusion rules:**
   - Check that scaling matrix is correct
   - Verify 1-2 and 1-3 pairs are truly excluded

3. **Test simplified systems:**
   - Single C-H bond in vacuum (verify bond potential works)
   - Two benzene rings separated (verify LJ/Coulomb stability)
   - Benzene with only LJ (no Coulomb) to isolate problem

4. **Cross-check parameters:**
   - Compare with GROMACS oplsaa.ff database values
   - Check if epsilon values are correct (0.07 seems very weak for C)

## OPLS-AA Standard Exclusion Rules (VERIFIED CORRECT)

```
1-2 interactions (bonded):    scale = 0.0 (fully excluded)
1-3 interactions (angles):    scale = 0.0 (fully excluded)  
1-4 interactions (dihedrals): scale = 0.5 (OPLS-AA standard)
1-5+ interactions:            scale = 1.0 (normal nonbonded)

Applied to: Both LJ and Coulomb forces
```

## Files Modified

- `md_sim/params.h` - Parameters, timestep, box size, molecule count
- `md_sim/src/System.cpp` - Angle force calculation (CRITICAL), initialization
- `md_sim/src/Potential.h` - Added angle potential function declaration
- `md_sim/src/Potential.cpp` - Added angle potential function
- `md_sim/src/Observable.h` - Variable naming (rdf_O_O → rdf_C_C)
- `md_sim/src/Observable.cpp` - Atom labeling, variable naming

## Compilation

```bash
cd /Users/chandramoulireddy/Downloads/PycharmProjects/benzene_simulation/md_sim
/usr/local/Cellar/gcc/14.2.0_1/bin/g++-14 -O3 -std=c++17 -march=native \
  src/main.cpp src/System.cpp src/Potential.cpp src/Integrator.cpp \
  src/NeighborList.cpp src/Observable.cpp src/Ewald.cpp src/Thermostat.cpp \
  -o md_sim && ./md_sim
```
