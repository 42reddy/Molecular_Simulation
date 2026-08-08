#!/bin/bash

# Simple compilation script for MD simulation
# Usage: ./compile.sh [clean]

if [ "$1" = "clean" ]; then
    rm -rf build
    echo "Cleaned build directory"
    exit 0
fi

mkdir -p build
cd build
cmake ..
make -j$(sysctl -n hw.ncpu)

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Compilation successful!"
    echo "Run with: ./md_sim"
else
    echo ""
    echo "✗ Compilation failed"
    exit 1
fi
