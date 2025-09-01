#!/bin/bash

# SGL Runtime Build Script

set -e

echo "Building SGL Runtime..."

# Check if we're in the right directory
if [ ! -f "pyproject.toml" ]; then
    echo "Error: Please run this script from the sgl-runtime directory"
    exit 1
fi

# Create build directory
mkdir -p build
cd build

# Configure with CMake
echo "Configuring with CMake..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# Build
echo "Building..."
make -j$(nproc)

# Go back to root directory
cd ..

# Install in development mode
echo "Installing in development mode..."
pip install -e . -v

echo "Build completed successfully!"
echo "You can now import sgl_runtime in Python"
