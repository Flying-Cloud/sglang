"""
SGL Runtime - High-performance inference runtime for SGLang

This package provides:
- CPU backend for inference
- Task management and scheduling
- CUDA stream integration
"""

from .cpu_backend import CPUInfer

__version__ = "0.1.0"

__all__ = [
    "CPUInfer",
]
