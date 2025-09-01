"""
Tests for CPU Backend functionality
"""

import pytest
import sys
import os

# Add the package to Python path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python3'))

try:
    from sgl_runtime import CPUInfer
    EXTENSION_AVAILABLE = True
except ImportError:
    EXTENSION_AVAILABLE = False


class TestCPUInfer:
    """Test cases for CPUInfer class"""
    
    @pytest.mark.skipif(not EXTENSION_AVAILABLE, reason="Extension not built")
    def test_initialization(self):
        """Test CPUInfer initialization"""
        cpu_infer = CPUInfer(thread_num=2)
        assert cpu_infer is not None
    
    @pytest.mark.skipif(not EXTENSION_AVAILABLE, reason="Extension not built")
    def test_sync(self):
        """Test synchronization functionality"""
        cpu_infer = CPUInfer(thread_num=2)
        # Should not raise exception
        cpu_infer.sync()
    
    def test_import_fallback(self):
        """Test that import fallback works when extension is not available"""
        if not EXTENSION_AVAILABLE:
            with pytest.raises(ImportError):
                CPUInfer(thread_num=2)


if __name__ == "__main__":
    pytest.main([__file__])
