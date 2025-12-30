"""
Sampling Package
================

Custom token sampling implementations that use pluggable entropy sources.

The key innovation here is separating the entropy source from the sampling
algorithm, allowing direct comparison between PRNG and HWRNG on identical
probability distributions.
"""

from .entropic_sampler import EntropicSampler, SamplingResult

__all__ = ['EntropicSampler', 'SamplingResult']
