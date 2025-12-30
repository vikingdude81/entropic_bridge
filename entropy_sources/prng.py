"""
Pseudo-Random Number Generator (PRNG)
=====================================

Uses Python's built-in Mersenne Twister algorithm.
This is the CONTROL CONDITION for the experiment.

Key Properties:
- Deterministic: Same seed = same sequence
- Fast: Nanosecond generation
- Statistically good: Passes most randomness tests
- NOT cryptographically secure
- NOT physically random

This represents the "standard" AI behavior that the experiment
is comparing against.
"""

import random
import struct
from typing import Optional
from .base import EntropySource


class MersenneTwisterRNG(EntropySource):
    """
    Mersenne Twister pseudo-random number generator.
    
    This is Python's default RNG with period 2^19937-1.
    Given the same seed, it will always produce the same sequence.
    
    Used as the CONTROL condition to compare against hardware entropy.
    """
    
    def __init__(self, seed: Optional[int] = None, name: str = "PRNG"):
        """
        Initialize the Mersenne Twister RNG.
        
        Args:
            seed: Random seed for reproducibility. If None, uses system time.
            name: Identifier for logging
        """
        super().__init__(name)
        
        # Create our own Random instance (don't pollute global state)
        self._rng = random.Random()
        self._seed = seed
        
        if seed is not None:
            self._rng.seed(seed)
            self._seed_set = True
        else:
            # Use system entropy for initial seed
            self._rng.seed()
            self._seed_set = False
    
    def get_bytes(self, n: int) -> bytes:
        """
        Generate n pseudo-random bytes.
        
        Args:
            n: Number of bytes to generate
            
        Returns:
            bytes object of length n
        """
        # Generate bytes using getrandbits
        # This is more efficient than calling randint repeatedly
        if n <= 0:
            return b''
        
        # Generate enough bits, then convert to bytes
        bits = n * 8
        value = self._rng.getrandbits(bits)
        return value.to_bytes(n, byteorder='little')
    
    def get_source_type(self) -> str:
        return 'prng'
    
    def is_deterministic(self) -> bool:
        return True
    
    def get_seed(self) -> Optional[int]:
        """Get the seed used (if any)."""
        return self._seed
    
    def reset(self, seed: Optional[int] = None):
        """
        Reset the generator to a known state.
        
        Args:
            seed: New seed to use. If None, uses original seed.
        """
        if seed is not None:
            self._seed = seed
        
        if self._seed is not None:
            self._rng.seed(self._seed)
        else:
            self._rng.seed()
    
    def get_state(self) -> tuple:
        """
        Get the internal state of the RNG.
        
        Useful for checkpointing and reproducibility.
        
        Returns:
            Tuple representing internal state
        """
        return self._rng.getstate()
    
    def set_state(self, state: tuple):
        """
        Restore a previously saved state.
        
        Args:
            state: State tuple from get_state()
        """
        self._rng.setstate(state)
    
    def get_stats(self) -> dict:
        """Get extended statistics including seed info."""
        stats = super().get_stats()
        stats['seed'] = self._seed
        stats['seed_was_set'] = self._seed_set
        return stats
    
    def __repr__(self):
        seed_info = f", seed={self._seed}" if self._seed is not None else ""
        return f"<MersenneTwisterRNG(name='{self.name}'{seed_info})>"


class LCG(EntropySource):
    """
    Linear Congruential Generator - a simpler PRNG.
    
    Included for completeness and testing. Much weaker than Mersenne Twister
    but useful for demonstrating why randomness quality matters.
    
    Formula: X_{n+1} = (a * X_n + c) mod m
    Using MINSTD parameters: a=48271, c=0, m=2^31-1
    """
    
    def __init__(self, seed: int = 1, name: str = "LCG"):
        super().__init__(name)
        self._seed = seed
        self._state = seed
        
        # MINSTD parameters
        self._a = 48271
        self._m = 2147483647  # 2^31 - 1
    
    def get_bytes(self, n: int) -> bytes:
        result = bytearray(n)
        
        for i in range(n):
            # Advance state
            self._state = (self._a * self._state) % self._m
            # Extract byte
            result[i] = self._state & 0xFF
        
        return bytes(result)
    
    def get_source_type(self) -> str:
        return 'prng'
    
    def is_deterministic(self) -> bool:
        return True
    
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._seed = seed
        self._state = self._seed


# Convenience function to create the standard control RNG
def create_control_rng(seed: int = 42) -> MersenneTwisterRNG:
    """
    Create the standard control condition RNG.
    
    Uses seed=42 by default for reproducibility across experiments.
    
    Args:
        seed: Random seed
        
    Returns:
        Configured MersenneTwisterRNG instance
    """
    return MersenneTwisterRNG(seed=seed, name="Control_PRNG")


if __name__ == "__main__":
    # Test the PRNG
    print("Testing Mersenne Twister RNG...")
    
    rng = MersenneTwisterRNG(seed=42)
    
    # Generate some values
    print(f"\nFirst 10 floats with seed=42:")
    for i in range(10):
        print(f"  {i}: {rng.get_float():.10f}")
    
    # Verify reproducibility
    rng.reset()
    print(f"\nAfter reset, first 3 floats:")
    for i in range(3):
        print(f"  {i}: {rng.get_float():.10f}")
    
    # Run entropy verification
    print(f"\nEntropy verification (10KB):")
    rng2 = MersenneTwisterRNG()
    passed, results = rng2.verify_entropy(10000)
    print(f"  Overall pass: {passed}")
    for key, value in results.items():
        if key != 'overall_pass':
            print(f"  {key}: {value}")
    
    print(f"\nStats: {rng.get_stats()}")
