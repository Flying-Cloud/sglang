#!/usr/bin/env python3
"""
Simple build script using CMake only
"""

import os
import sys
import subprocess

def build_with_cmake():
    """Build all extensions using CMake."""
    print("Building sgl-runtime using CMake...")

    script_dir = os.path.dirname(os.path.abspath(__file__))

    try:
        # Create build directory
        build_dir = os.path.join(script_dir, "build_cmake")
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

        print("Configuring CMake...")
        print("Command:", " ".join(cmake_cmd))
        subprocess.check_call(cmake_cmd, cwd=script_dir)

        # Build
        build_cmd = ["cmake", "--build", build_dir, "--config", "Release", "-j"]
        print("Building...")
        print("Command:", " ".join(build_cmd))
        subprocess.check_call(build_cmd, cwd=script_dir)

        # Install
        install_cmd = ["cmake", "--install", build_dir, "--prefix", script_dir]
        print("Installing...")
        print("Command:", " ".join(install_cmd))
        subprocess.check_call(install_cmd, cwd=script_dir)

        print("✅ Build completed successfully!")
        print("\nYou can now import:")
        print("  import sgl_runtime.cpuinfer_ext")
        print("  import sgl_runtime.gpucuda_ext")

        return True

    except subprocess.CalledProcessError as e:
        print(f"❌ Build failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = build_with_cmake()
    sys.exit(0 if success else 1)
