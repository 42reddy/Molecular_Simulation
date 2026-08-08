#!/bin/bash
# Recompile the fixed MD simulation

set -e  # Exit on error

echo "=========================================="
echo "Recompiling MD Simulation with Fixes"
echo "=========================================="

cd "$(dirname "$0")"

# Get the Xcode SDK path
SDK_PATH=$(xcrun --show-sdk-path)
echo "Using SDK: $SDK_PATH"
echo ""

# Compile with explicit SDK path
echo "Compiling..."
clang++ -std=c++17 -O3 -march=native \
  -isysroot "$SDK_PATH" \
  -I. -I"$SDK_PATH/usr/include" \
  src/System.cpp \
  src/Potential.cpp \
  src/Integrator.cpp \
  src/NeighborList.cpp \
  src/Observable.cpp \
  src/Ewald.cpp \
  src/main.cpp \
  -lm -o md_sim

echo ""
echo "✅ Compilation successful!"
echo ""
echo "To run the simulation:"
echo "  ./md_sim"
echo ""
