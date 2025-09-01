#!/usr/bin/env python3
"""
Basic usage example for SGL Runtime

This example demonstrates how to use the CPUInfer class for basic task management.
"""

import sys
import os

try:
    from sgl_runtime.cpuinfer_ext import CPUInfer
    print("✓ SGL Runtime imported successfully")
except ImportError as e:
    print(f"✗ Failed to import SGL Runtime: {e}")
    print("Please build the extension first using: make build")
    sys.exit(1)


def main():
    print("SGL Runtime Basic Usage Example")
    print("=" * 40)
    
    # Create CPU inference backend with 4 threads
    print("Creating CPUInfer with 4 threads...")
    try:
        cpu_infer = CPUInfer(4)
        print("✓ CPUInfer created successfully")
    except Exception as e:
        print(f"✗ Failed to create CPUInfer: {e}")
        return
    
    # Test synchronization
    print("Testing synchronization...")
    try:
        cpu_infer.sync()
        print("✓ Synchronization successful")
    except Exception as e:
        print(f"✗ Synchronization failed: {e}")
        return
    
    print("\nBasic functionality test completed successfully!")
    print("You can now integrate SGL Runtime into your application.")


if __name__ == "__main__":
    main()
