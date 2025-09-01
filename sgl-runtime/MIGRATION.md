# Migration Guide: From sgl-kernel/cpu_backend to sgl-runtime

This document describes the migration of CPU backend functionality from `sgl-kernel` to the new `sgl-runtime` project.

## Background

The CPU backend functionality was originally located in `sgl-kernel/csrc/cpu_backend/`, but this created architectural issues:

1. **Mixed responsibilities**: `sgl-kernel` should focus on kernel operations, not runtime management
2. **Different binding mechanisms**: Kernels use `TORCH_LIBRARY_FRAGMENT`, runtime uses `pybind11`
3. **Unclear project boundaries**: Runtime management is conceptually separate from kernel operations

## What Was Moved

### C++ Source Files
- `sgl-kernel/csrc/cpu_backend/` → `sgl-runtime/csrc/cpu_backend/`
  - `cpuinfer.h` - Main CPU inference class
  - `backend.h/cpp` - Backend implementation
  - `task_queue.h/cpp` - Task queue management
  - `ext_bindings.cpp` - pybind11 bindings
  - `vendors/` - Vendor-specific headers (CUDA, ROCm, etc.)

### Python Interface
- New Python package: `sgl_runtime`
  - `sgl_runtime.CPUInfer` - Main interface class
  - Proper fallback handling for missing extensions

## New Project Structure

```
sgl-runtime/
├── csrc/
│   ├── cpu_backend/          # CPU inference backend
│   ├── gpu_backend/          # Future GPU backend
│   └── task_management/      # Shared task management
├── python/sgl_runtime/       # Python interface
├── tests/                    # Unit tests
├── examples/                 # Usage examples
└── build files              # CMake, setup.py, etc.
```

## Usage Changes

### Before (in sgl-kernel)
```python
# This was embedded in sgl-kernel with unclear interface
import some_internal_module
cpu_backend = some_internal_module.CPUBackend()
```

### After (sgl-runtime)
```python
# Clear, dedicated runtime package
import sgl_runtime
cpu_infer = sgl_runtime.CPUInfer(thread_num=4)
```

## Benefits of Migration

1. **Clear Separation of Concerns**
   - `sgl-kernel`: Focus on optimized kernels and operators
   - `sgl-runtime`: Focus on inference runtime and task management

2. **Independent Development**
   - Each project can have its own release cycle
   - Easier to maintain and test separately

3. **Better Reusability**
   - Other projects can use `sgl-kernel` without runtime overhead
   - Runtime can potentially support different kernel backends

4. **Cleaner Dependencies**
   - Runtime-specific dependencies don't affect kernel users
   - Kernel dependencies don't affect runtime-only users

## Next Steps

1. **Build and Test**: Use `make build` to build the new runtime
2. **Update Imports**: Change any existing code to use `sgl_runtime`
3. **Remove Old Code**: Eventually remove `cpu_backend` from `sgl-kernel`
4. **Documentation**: Update all references to point to the new structure

## Compatibility

The new `sgl-runtime` maintains the same C++ interface as the original `cpu_backend`, ensuring that existing functionality continues to work without changes to the core logic.
