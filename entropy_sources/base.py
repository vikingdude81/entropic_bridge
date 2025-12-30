"""
Base Entropy Source
===================

Abstract base class that all entropy sources must implement.
This ensures consistent interface across PRNG, CSPRNG, and HWRNG.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import struct
import time


class EntropySource(ABC):
    """
    Abstract base class for entropy sources.
    
    All entropy sources must provide:
    - A way to get random floats in [0, 1)
    - A way to get random integers
    - A way to get raw bytes
    - Metadata about the source for logging
    """
    
    def __init__(self, name: str):
        self.name = name
        self._bytes_generated = 0
        self._calls = 0
        self._creation_time = time.time()
    
    @abstractmethod
    def get_bytes(self, n: int) -> bytes:
        """
        Get n random bytes from the source.
        
        Args:
            n: Number of bytes to generate
            
        Returns:
            bytes object of length n
        """
        pass
    
    def get_float(self) -> float:
        """
        Get a random float in [0, 1).
        
        Uses 64 bits (8 bytes) for maximum precision.
        
        Returns:
            Float between 0.0 (inclusive) and 1.0 (exclusive)
        """
        data = self.get_bytes(8)
        self._bytes_generated += 8
        self._calls += 1
        
        # Unpack as unsigned 64-bit integer
        value = struct.unpack('<Q', data)[0]
        
        # Normalize to [0, 1)
        # Using 2^64 as divisor ensures we never hit exactly 1.0
        return value / 18446744073709551616.0
    
    def get_int(self, low: int, high: int) -> int:
        """
        Get a random integer in [low, high].
        
        Args:
            low: Minimum value (inclusive)
            high: Maximum value (inclusive)
            
        Returns:
            Random integer between low and high
        """
        if low > high:
            raise ValueError(f"low ({low}) must be <= high ({high})")
        if low == high:
            return low
        
        # Calculate range
        range_size = high - low + 1
        
        # Use rejection sampling for unbiased results
        # Find the largest multiple of range_size that fits in 64 bits
        max_valid = 18446744073709551616 - (18446744073709551616 % range_size)
        
        while True:
            data = self.get_bytes(8)
            value = struct.unpack('<Q', data)[0]
            
            if value < max_valid:
                return low + (value % range_size)
    
    def get_floats(self, n: int) -> list:
        """
        Get n random floats in [0, 1).
        
        More efficient than calling get_float() n times.
        
        Args:
            n: Number of floats to generate
            
        Returns:
            List of n floats
        """
        data = self.get_bytes(n * 8)
        self._bytes_generated += n * 8
        self._calls += n
        
        result = []
        for i in range(n):
            value = struct.unpack('<Q', data[i*8:(i+1)*8])[0]
            result.append(value / 18446744073709551616.0)
        
        return result
    
    @abstractmethod
    def get_source_type(self) -> str:
        """
        Get the type of entropy source.
        
        Returns:
            One of: 'prng', 'csprng', 'hwrng'
        """
        pass
    
    @abstractmethod
    def is_deterministic(self) -> bool:
        """
        Check if this source is deterministic (given same seed).
        
        Returns:
            True if deterministic, False if truly random
        """
        pass
    
    def get_stats(self) -> dict:
        """
        Get statistics about entropy usage.
        
        Returns:
            Dictionary with usage statistics
        """
        return {
            'name': self.name,
            'type': self.get_source_type(),
            'deterministic': self.is_deterministic(),
            'bytes_generated': self._bytes_generated,
            'calls': self._calls,
            'uptime_seconds': time.time() - self._creation_time,
        }
    
    def verify_entropy(self, n_bytes: int = 10000) -> Tuple[bool, dict]:
        """
        Perform basic statistical tests on the entropy source.
        
        This is NOT a comprehensive randomness test (use dieharder/NIST for that),
        but catches obvious failures.
        
        Args:
            n_bytes: Number of bytes to test
            
        Returns:
            Tuple of (passed: bool, results: dict)
        """
        import numpy as np
        
        data = self.get_bytes(n_bytes)
        arr = np.frombuffer(data, dtype=np.uint8)
        
        results = {}
        passed = True
        
        # Test 1: Mean should be close to 127.5
        mean = arr.mean()
        results['mean'] = mean
        results['mean_expected'] = 127.5
        if abs(mean - 127.5) > 5:  # Allow ~4% deviation
            passed = False
            results['mean_pass'] = False
        else:
            results['mean_pass'] = True
        
        # Test 2: Standard deviation should be close to 73.9 (for uniform bytes)
        std = arr.std()
        results['std'] = std
        results['std_expected'] = 73.9
        if abs(std - 73.9) > 5:
            passed = False
            results['std_pass'] = False
        else:
            results['std_pass'] = True
        
        # Test 3: Chi-square test for uniform distribution
        observed = np.bincount(arr, minlength=256)
        expected = n_bytes / 256
        chi_sq = np.sum((observed - expected) ** 2 / expected)
        
        # For 255 degrees of freedom, critical value at 0.01 is ~310
        results['chi_square'] = chi_sq
        results['chi_square_critical'] = 310
        if chi_sq > 350:  # Be lenient
            passed = False
            results['chi_square_pass'] = False
        else:
            results['chi_square_pass'] = True
        
        # Test 4: Compression ratio (random data shouldn't compress well)
        import zlib
        compressed = zlib.compress(data, level=9)
        ratio = len(compressed) / len(data)
        results['compression_ratio'] = ratio
        if ratio < 0.95:  # Random data typically compresses to ~100%
            passed = False
            results['compression_pass'] = False
        else:
            results['compression_pass'] = True
        
        results['overall_pass'] = passed
        return passed, results
    
    def __repr__(self):
        return f"<{self.__class__.__name__}(name='{self.name}', type='{self.get_source_type()}')>"
    
    def close(self):
        """
        Clean up any resources.
        Override in subclasses if needed.
        """
        pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
