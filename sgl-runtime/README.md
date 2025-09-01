# SGL Runtime

High-performance inference runtime for SGLang, providing CPU and GPU backend support for efficient model inference.

## Overview

SGL Runtime is a specialized inference engine that provides:

- **CPU Backend**: High-performance CPU inference with task scheduling
- **GPU Backend**: CUDA-accelerated inference (planned)
- **Task Management**: Asynchronous task queuing and execution
- **Stream Integration**: CUDA stream synchronization support

## Architecture

```
sgl-runtime/
├── csrc/                          # C++ source code
│   ├── cpu_backend/              # CPU inference backend
│   ├── gpu_backend/              # GPU inference backend (planned)
│   └── task_management/          # Task scheduling system
└── python/sgl_runtime/           # Python interface
    ├── cpu_backend.py            # CPU backend Python wrapper
    └── __init__.py               # Main module
```

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/sgl-project/sglang.git
cd sglang/sgl-runtime

# Build the extension
pip install -e .
```

### Development Build

```bash
# Install dependencies
pip install pybind11 numpy torch

# Build with CMake
mkdir build
cd build
cmake ..
make -j$(nproc)
```

## Usage

```python
import sgl_runtime

# Create CPU inference backend
cpu_infer = sgl_runtime.CPUInfer(thread_num=4)

# Submit tasks
cpu_infer.submit(task_params)

# Synchronize
cpu_infer.sync()

# CUDA stream integration
cpu_infer.submit_with_cuda_stream(cuda_stream, task_params)
cpu_infer.sync_with_cuda_stream(cuda_stream)
```

## Features

### CPU Backend
- Multi-threaded task execution
- Asynchronous task submission
- CUDA stream integration for hybrid CPU/GPU workflows
- Memory-efficient task scheduling

### Task Management
- Thread-safe task queue
- Configurable worker threads
- Automatic load balancing

## Requirements

- Python >= 3.8
- PyTorch
- pybind11
- CMake >= 3.18
- C++17 compatible compiler
- CUDA (optional, for stream integration)

## License

Licensed under the Apache License, Version 2.0. See LICENSE for details.

## Contributing

Please see the main SGLang repository for contribution guidelines.
