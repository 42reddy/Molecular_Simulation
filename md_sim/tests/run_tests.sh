#!/bin/bash
# Build and run the force, energy-conservation and reference-energy checks.
set -e
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)
SDK=$(xcrun --show-sdk-path)
SRC="src/System.cpp src/Potential.cpp src/Integrator.cpp src/NeighborList.cpp src/Ewald.cpp"
clang++ -std=c++17 -O3 -ffast-math -march=native -isysroot "$SDK" -I. $SRC tests/test_forces.cpp -o "$OUT/test_forces"
HERE=$PWD
cd "$OUT"
./test_forces
"${PYTHON:-python3}" "$HERE/tests/reference_energy.py"
