#!/usr/bin/env python3
"""
GPU Module Builder for sgl-runtime

This script builds the GPU extension module using CMake.
"""

import os
import sys
import subprocess
import shutil

def build_gpu_module():
    """Build the GPU extension module using CMake."""
    print("Building GPU extension module...")

    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))

    try:
        # Create build directory
        build_dir = os.path.join(script_dir, "build_gpu")
        os.makedirs(build_dir, exist_ok=True)

        # Configure CMake
        cmake_cmd = [
            "cmake",
            "-S", script_dir,
            "-B", build_dir,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=70;75;80;86;89;90",
            "-DPython_EXECUTABLE=" + sys.executable,
        ]

        print("Running:", " ".join(cmake_cmd))
        subprocess.check_call(cmake_cmd, cwd=script_dir)

        # Build
        build_cmd = ["cmake", "--build", build_dir, "--config", "Release"]
        print("Running:", " ".join(build_cmd))
        subprocess.check_call(build_cmd, cwd=script_dir)

        # Install to Python package
        install_cmd = ["cmake", "--install", build_dir, "--prefix", script_dir]
        print("Running:", " ".join(install_cmd))
        subprocess.check_call(install_cmd, cwd=script_dir)

        print("GPU module built successfully!")
        print(f"Check for gpucuda_ext*.so in {os.path.join(script_dir, 'python', 'sgl_runtime')}")

    except subprocess.CalledProcessError as e:
        print(f"Error: GPU module build failed: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False

    return True

if __name__ == "__main__":
    success = build_gpu_module()
    sys.exit(0 if success else 1)
