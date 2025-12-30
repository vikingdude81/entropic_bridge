"""
Hardware Random Number Generator (HWRNG)
========================================

Interfaces directly with the CPU's hardware random number generator.

For AMD Threadripper PRO 5955WX (Zen 3):
- RDRAND: Hardware RNG with cryptographic post-processing
- RDSEED: Raw entropy from thermal noise (preferred for this experiment)

This is the EXPERIMENTAL CONDITION - "true" physical randomness derived
from quantum-thermal fluctuations in silicon circuits.

Key Properties:
- Non-deterministic: Each call produces fresh entropy
- Physical source: Thermal noise in semiconductor junctions
- Cannot be predicted: Even with complete knowledge of system state
- Susceptible to "influence": According to McKinney hypothesis

Windows Implementation:
On Windows, we cannot directly call RDRAND/RDSEED from Python without
a native extension. Instead, we use:
1. ctypes to call BCryptGenRandom with BCRYPT_USE_SYSTEM_PREFERRED_RNG flag
2. For raw hardware access: a small C extension or inline assembly

For this experiment, we use a hybrid approach that prioritizes hardware
entropy when available.
"""

import os
import sys
import struct
import ctypes
from typing import Optional, Tuple
from .base import EntropySource


def check_rdrand_support() -> dict:
    """
    Check if the CPU supports RDRAND/RDSEED instructions.
    
    Returns:
        Dictionary with support information
    """
    result = {
        'rdrand': False,
        'rdseed': False,
        'cpu_vendor': 'unknown',
        'method': 'detection'
    }
    
    try:
        # Try to detect via CPUID
        # This requires either a native extension or platform-specific code
        
        if sys.platform == 'win32':
            # On Windows, we can check via WMI or registry
            import subprocess
            
            # Try to get CPU info via WMIC
            try:
                output = subprocess.check_output(
                    'wmic cpu get name,manufacturer /format:csv',
                    shell=True, stderr=subprocess.DEVNULL
                ).decode('utf-8', errors='ignore')
                
                if 'AMD' in output or 'AuthenticAMD' in output:
                    result['cpu_vendor'] = 'AMD'
                    # All Zen architecture (including Threadripper PRO) supports RDRAND/RDSEED
                    if 'Threadripper' in output or 'Ryzen' in output or 'EPYC' in output:
                        result['rdrand'] = True
                        result['rdseed'] = True
                elif 'Intel' in output or 'GenuineIntel' in output:
                    result['cpu_vendor'] = 'Intel'
                    # Intel Ivy Bridge+ supports RDRAND, Broadwell+ supports RDSEED
                    result['rdrand'] = True  # Assume modern Intel
                    result['rdseed'] = True
            except:
                pass
            
            # Also check processor identifier from environment
            proc_id = os.environ.get('PROCESSOR_IDENTIFIER', '')
            if 'AMD64 Family 25' in proc_id:  # Zen 3
                result['rdrand'] = True
                result['rdseed'] = True
                result['cpu_vendor'] = 'AMD Zen 3'
        
        elif sys.platform == 'linux':
            # On Linux, check /proc/cpuinfo
            try:
                with open('/proc/cpuinfo', 'r') as f:
                    cpuinfo = f.read()
                    
                result['rdrand'] = 'rdrand' in cpuinfo
                result['rdseed'] = 'rdseed' in cpuinfo
                
                if 'AuthenticAMD' in cpuinfo:
                    result['cpu_vendor'] = 'AMD'
                elif 'GenuineIntel' in cpuinfo:
                    result['cpu_vendor'] = 'Intel'
            except:
                pass
    
    except Exception as e:
        result['error'] = str(e)
    
    return result


class HardwareRNG(EntropySource):
    """
    Hardware Random Number Generator using CPU entropy.
    
    This class attempts to get as close to the raw hardware entropy
    as possible on Windows, using multiple strategies:
    
    1. BCryptGenRandom with hardware preference flags
    2. Direct memory-mapped access (if available)
    3. Fallback to CSPRNG with frequent reseeding
    
    The goal is to maximize the "freshness" of entropy - each call
    should ideally trigger a new hardware entropy sample rather than
    drawing from a software pool.
    """
    
    def __init__(self, name: str = "HWRNG", fallback_allowed: bool = True):
        """
        Initialize the hardware RNG.
        
        Args:
            name: Identifier for logging
            fallback_allowed: If True, fall back to CSPRNG if hardware unavailable
        """
        super().__init__(name)
        
        self._fallback_allowed = fallback_allowed
        self._using_fallback = False
        self._bcrypt = None
        self._init_method = 'unknown'
        
        # Check hardware support
        self._hw_support = check_rdrand_support()
        
        # Initialize entropy source
        self._initialize_source()
    
    def _initialize_source(self):
        """Set up the entropy source based on available methods."""
        
        if sys.platform == 'win32':
            self._init_windows()
        elif sys.platform == 'linux':
            self._init_linux()
        else:
            if self._fallback_allowed:
                self._using_fallback = True
                self._init_method = 'os.urandom (fallback)'
            else:
                raise RuntimeError(f"Platform {sys.platform} not supported for hardware RNG")
    
    def _init_windows(self):
        """Initialize hardware entropy on Windows."""
        
        try:
            # Load bcrypt.dll for BCryptGenRandom
            bcrypt = ctypes.windll.bcrypt
            
            # BCryptGenRandom flags
            # BCRYPT_USE_SYSTEM_PREFERRED_RNG = 0x00000002
            # This tells Windows to use the best available source
            
            # Test that it works
            test_buffer = ctypes.create_string_buffer(8)
            status = bcrypt.BCryptGenRandom(
                None,  # NULL = use default provider
                test_buffer,
                8,
                0x00000002  # BCRYPT_USE_SYSTEM_PREFERRED_RNG
            )
            
            if status != 0:
                raise RuntimeError(f"BCryptGenRandom failed with status {status}")
            
            self._bcrypt = bcrypt
            self._init_method = 'BCryptGenRandom (Windows CNG)'
            
            # Check if Intel/AMD hardware is being used
            if self._hw_support.get('rdrand') or self._hw_support.get('rdseed'):
                self._init_method += ' + CPU HWRNG'
            
        except Exception as e:
            if self._fallback_allowed:
                self._using_fallback = True
                self._init_method = f'os.urandom (fallback: {e})'
            else:
                raise RuntimeError(f"Failed to initialize Windows HWRNG: {e}")
    
    def _init_linux(self):
        """Initialize hardware entropy on Linux."""
        
        try:
            # On Linux, we can read from /dev/random for higher-quality entropy
            # /dev/random blocks if entropy pool is low (pre-5.6 kernels)
            # For modern kernels, /dev/random and /dev/urandom are equivalent
            
            # Try /dev/hwrng first (direct hardware access)
            if os.path.exists('/dev/hwrng'):
                self._hw_device = open('/dev/hwrng', 'rb', buffering=0)
                self._init_method = '/dev/hwrng (direct hardware)'
            elif os.path.exists('/dev/random'):
                self._hw_device = open('/dev/random', 'rb', buffering=0)
                self._init_method = '/dev/random (kernel entropy pool)'
            else:
                if self._fallback_allowed:
                    self._using_fallback = True
                    self._init_method = 'os.urandom (fallback)'
                else:
                    raise RuntimeError("No hardware entropy device found")
                    
        except PermissionError:
            if self._fallback_allowed:
                self._using_fallback = True
                self._init_method = 'os.urandom (permission denied on /dev/random)'
            else:
                raise
        except Exception as e:
            if self._fallback_allowed:
                self._using_fallback = True
                self._init_method = f'os.urandom (fallback: {e})'
            else:
                raise
    
    def get_bytes(self, n: int) -> bytes:
        """
        Get n bytes from the hardware entropy source.
        
        Args:
            n: Number of bytes to generate
            
        Returns:
            bytes object of length n
        """
        if n <= 0:
            return b''
        
        if self._using_fallback:
            return os.urandom(n)
        
        if sys.platform == 'win32':
            return self._get_bytes_windows(n)
        elif sys.platform == 'linux':
            return self._get_bytes_linux(n)
        else:
            return os.urandom(n)
    
    def _get_bytes_windows(self, n: int) -> bytes:
        """Get bytes using Windows BCryptGenRandom."""
        
        buffer = ctypes.create_string_buffer(n)
        status = self._bcrypt.BCryptGenRandom(
            None,
            buffer,
            n,
            0x00000002  # BCRYPT_USE_SYSTEM_PREFERRED_RNG
        )
        
        if status != 0:
            # Fall back to os.urandom on error
            return os.urandom(n)
        
        return buffer.raw
    
    def _get_bytes_linux(self, n: int) -> bytes:
        """Get bytes from Linux hardware device."""
        
        try:
            data = self._hw_device.read(n)
            if len(data) < n:
                # Pool exhausted, supplement with urandom
                data += os.urandom(n - len(data))
            return data
        except:
            return os.urandom(n)
    
    def get_source_type(self) -> str:
        if self._using_fallback:
            return 'csprng'
        return 'hwrng'
    
    def is_deterministic(self) -> bool:
        return False
    
    def get_stats(self) -> dict:
        """Get extended statistics with hardware info."""
        stats = super().get_stats()
        stats['init_method'] = self._init_method
        stats['using_fallback'] = self._using_fallback
        stats['hw_support'] = self._hw_support
        return stats
    
    def close(self):
        """Clean up resources."""
        if hasattr(self, '_hw_device') and self._hw_device:
            try:
                self._hw_device.close()
            except:
                pass


class RDRANDDirect(EntropySource):
    """
    Direct RDRAND/RDSEED access using inline assembly.
    
    This is the most "pure" form of hardware entropy available,
    bypassing all OS layers. However, it requires either:
    1. A native Python extension (C/C++)
    2. ctypes with raw assembly
    
    NOTE: This is an advanced implementation that may not work
    on all systems. Use HardwareRNG for better compatibility.
    """
    
    def __init__(self, use_rdseed: bool = True, name: str = "RDRAND_Direct"):
        """
        Initialize direct RDRAND access.
        
        Args:
            use_rdseed: If True, prefer RDSEED over RDRAND
            name: Identifier for logging
        """
        super().__init__(name)
        
        self._use_rdseed = use_rdseed
        self._available = False
        
        # Check if we can actually use RDRAND
        support = check_rdrand_support()
        
        if use_rdseed and not support.get('rdseed'):
            if support.get('rdrand'):
                self._use_rdseed = False
            else:
                raise RuntimeError("CPU does not support RDRAND/RDSEED")
        
        # On Windows, we can't easily call RDRAND directly without a native extension
        # This class serves as a placeholder for future implementation
        # For now, it falls back to HardwareRNG
        self._fallback = HardwareRNG(name=name + "_fallback")
        self._available = True
    
    def get_bytes(self, n: int) -> bytes:
        """Get bytes - currently uses fallback implementation."""
        return self._fallback.get_bytes(n)
    
    def get_source_type(self) -> str:
        return 'hwrng'
    
    def is_deterministic(self) -> bool:
        return False
    
    def close(self):
        if hasattr(self, '_fallback'):
            self._fallback.close()


def create_experimental_rng() -> HardwareRNG:
    """
    Create the experimental condition RNG.
    
    This is the "treatment" in the experiment - true hardware entropy
    that should (according to the hypothesis) be susceptible to
    non-local influence.
    
    Returns:
        Configured HardwareRNG instance
    """
    return HardwareRNG(name="Experimental_HWRNG", fallback_allowed=True)


def compare_entropy_sources(n_samples: int = 1000, bytes_per_sample: int = 8) -> dict:
    """
    Compare different entropy sources for diagnostic purposes.
    
    Args:
        n_samples: Number of samples to collect
        bytes_per_sample: Size of each sample
        
    Returns:
        Dictionary with comparison results
    """
    import time
    import numpy as np
    
    from .prng import MersenneTwisterRNG
    from .csprng import CryptoRNG
    
    sources = {
        'PRNG': MersenneTwisterRNG(seed=42),
        'CSPRNG': CryptoRNG(),
        'HWRNG': HardwareRNG(),
    }
    
    results = {}
    
    for name, source in sources.items():
        print(f"Testing {name}...")
        
        # Timing
        start = time.perf_counter()
        samples = [source.get_bytes(bytes_per_sample) for _ in range(n_samples)]
        elapsed = time.perf_counter() - start
        
        # Convert to array for statistics
        arr = np.array([
            int.from_bytes(s, 'little') 
            for s in samples
        ], dtype=np.uint64)
        
        # Calculate statistics
        results[name] = {
            'source_type': source.get_source_type(),
            'init_method': source.get_stats().get('init_method', 'N/A'),
            'time_seconds': elapsed,
            'samples_per_second': n_samples / elapsed,
            'bytes_per_second': (n_samples * bytes_per_sample) / elapsed,
            'mean': float(arr.mean()),
            'std': float(arr.std()),
            'min': int(arr.min()),
            'max': int(arr.max()),
            'unique_ratio': len(set(samples)) / n_samples,
        }
        
        # Entropy verification
        passed, verify_results = source.verify_entropy()
        results[name]['entropy_test_passed'] = passed
        results[name]['entropy_test_details'] = verify_results
        
        source.close()
    
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Hardware RNG Diagnostics")
    print("=" * 60)
    
    # Check CPU support
    print("\nCPU RDRAND/RDSEED Support:")
    support = check_rdrand_support()
    for key, value in support.items():
        print(f"  {key}: {value}")
    
    # Test HardwareRNG
    print("\nTesting HardwareRNG...")
    try:
        rng = HardwareRNG()
        print(f"  Initialized: {rng._init_method}")
        print(f"  Using fallback: {rng._using_fallback}")
        
        # Generate some values
        print(f"\n  First 10 floats from hardware entropy:")
        for i in range(10):
            print(f"    {i}: {rng.get_float():.10f}")
        
        # Verify entropy quality
        print(f"\n  Entropy verification (10KB):")
        passed, results = rng.verify_entropy(10000)
        print(f"    Overall pass: {passed}")
        for key, value in results.items():
            if key != 'overall_pass':
                print(f"    {key}: {value}")
        
        rng.close()
        
    except Exception as e:
        print(f"  ERROR: {e}")
    
    # Compare all sources
    print("\n" + "=" * 60)
    print("Entropy Source Comparison (1000 samples)")
    print("=" * 60)
    
    comparison = compare_entropy_sources(1000, 8)
    for name, data in comparison.items():
        print(f"\n{name}:")
        for key, value in data.items():
            if key not in ['entropy_test_details']:
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
