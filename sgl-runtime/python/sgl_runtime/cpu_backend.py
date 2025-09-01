"""
CPU Backend module for SGL Runtime

Provides the Python interface to the C++ CPUInfer class.
"""

try:
    from . import cpuinfer_ext
    CPUInfer = cpuinfer_ext.CPUInfer
except ImportError:
    # Fallback for development/testing
    class CPUInfer:
        def __init__(self, thread_num):
            raise ImportError("cpuinfer_ext not available. Please build the extension.")
        
        def submit(self, params):
            raise NotImplementedError()
        
        def submit_with_cuda_stream(self, stream, params):
            raise NotImplementedError()
        
        def sync(self):
            raise NotImplementedError()
        
        def sync_with_cuda_stream(self, stream):
            raise NotImplementedError()

__all__ = ["CPUInfer"]
