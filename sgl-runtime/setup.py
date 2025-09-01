from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
import pybind11
import os

# Check if CUDA is available
cuda_available = True
try:
    import torch
    cuda_available = torch.cuda.is_available()
except ImportError:
    pass

# Define the extension modules
ext_modules = [
    Pybind11Extension(
        "sgl_runtime.cpuinfer_ext",
        [
            "csrc/cpu_backend/ext_bindings.cpp",
            "csrc/cpu_backend/task_queue.cpp",
            "csrc/cpu_backend/shared_mem_buffer.cpp",
            "csrc/cpu_backend/backend.cpp"
        ],
        include_dirs=[
            "csrc",
            "csrc/cpu_backend",
            pybind11.get_cmake_dir() + "/../../../include",
        ],
        language='c++',
        cxx_std=17,
    ),
]


setup(
    name="sgl-runtime",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.8",
)
