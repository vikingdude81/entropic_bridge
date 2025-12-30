"""
Entropy Sources Package
=======================

Provides different sources of randomness for the experiment:

- PRNG: Pseudo-random (Mersenne Twister) - Control condition
- CSPRNG: Cryptographically secure pseudo-random (os.urandom)
- HWRNG: Hardware random number generator (CPU thermal noise)

Each source implements the same interface for fair comparison.
"""

from .base import EntropySource
from .prng import MersenneTwisterRNG
from .csprng import CryptoRNG
from .hwrng import HardwareRNG, check_rdrand_support

__all__ = [
    'EntropySource',
    'MersenneTwisterRNG',
    'CryptoRNG', 
    'HardwareRNG',
    'check_rdrand_support',
]
