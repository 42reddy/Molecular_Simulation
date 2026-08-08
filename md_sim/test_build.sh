#!/bin/bash

# Quick test: compile and run a short simulation
set -e

echo "=== Building MD Simulation ==="
./compile.sh

echo ""
echo "=== Running test simulation (100 steps) ==="
cd build

# Create a test params file inline temporarily
cat > ../test_params.h << 'EOF'
#ifndef TEST_PARAMS_H
#define TEST_PARAMS_H

namespace params {
    constexpr int n_particles = 99;
    constexpr int n_molecules = 33;
    constexpr int atoms_per_molecule = 3;

    constexpr double dt = 0.01;
    constexpr int n_steps = 100;
    constexpr int n_save = 10;

    constexpr double box_size = 10.0;
    constexpr double box_inv = 1.0 / box_size;

    constexpr double T = 298.15;
    constexpr double k_B = 0.001987;

    constexpr double q_O = -0.8476;
    constexpr double q_H = 0.4238;

    constexpr double sigma_O = 3.166;
    constexpr double epsilon_O = 0.155;
    constexpr double sigma_H = 2.5;
    constexpr double epsilon_H = 0.00;

    constexpr double r_OH = 1.0;
    constexpr double k_bond = 450.0;

    constexpr double theta_HOH = 109.47 * 3.14159265359 / 180.0;
    constexpr double k_angle = 55.0;

    constexpr double k_e = 332.0636;

    constexpr double r_cut = 8.0;
    constexpr double r_skin = 2.0;
    constexpr double r_list = r_cut + r_skin;

    constexpr int n_rdf_bins = 100;
    constexpr double rdf_max = 5.0;
}

#endif
EOF

./md_sim

if [ -f trajectory.xyz ] && [ -f energy.dat ]; then
    echo ""
    echo "✓ Test simulation successful!"
    echo "✓ trajectory.xyz generated"
    echo "✓ energy.dat generated"

    # Show first few lines
    echo ""
    echo "First 10 lines of energy.dat:"
    head -10 energy.dat
else
    echo ""
    echo "✗ Test simulation failed - output files not found"
    exit 1
fi

cd ..
