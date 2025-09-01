"""
Pytest configuration for SGL Runtime tests
"""

import pytest
import sys
import os

# Add the package to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))


@pytest.fixture(scope="session")
def extension_available():
    """Check if the C++ extension is available"""
    try:
        import sgl_runtime.cpuinfer_ext
        return True
    except ImportError:
        return False


@pytest.fixture
def cpu_infer_instance(extension_available):
    """Provide a CPUInfer instance for testing"""
    if not extension_available:
        pytest.skip("Extension not available")
    
    from sgl_runtime import CPUInfer
    return CPUInfer(thread_num=2)
