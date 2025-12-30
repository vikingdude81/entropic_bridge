"""
Entropic Sampler
================

Custom token sampler that uses pluggable entropy sources for
the random selection step.

This module implements:
1. Inverse Transform Sampling (standard method)
2. Top-K filtering
3. Top-P (nucleus) sampling
4. Temperature scaling
5. Repetition penalty

All while using an external entropy source instead of the
framework's built-in RNG.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
import time

# Import our entropy sources
import sys
sys.path.insert(0, '..')
from entropy_sources.base import EntropySource


@dataclass
class SamplingResult:
    """
    Result of a single token sampling operation.
    
    Contains both the selected token and metadata for analysis.
    """
    token_id: int
    token_prob: float
    token_logit: float
    token_rank: int  # Rank in probability distribution (0 = most likely)
    
    # Distribution statistics
    distribution_entropy: float  # Shannon entropy of the distribution
    top_prob: float  # Probability of most likely token
    num_candidates: int  # Tokens considered after filtering
    
    # Entropy source info
    random_value: float  # The actual random number used
    
    # Timing
    sample_time_ms: float
    
    # Optional decoded text (if available)
    token_text: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            'token_id': self.token_id,
            'token_prob': self.token_prob,
            'token_logit': self.token_logit,
            'token_rank': self.token_rank,
            'distribution_entropy': self.distribution_entropy,
            'top_prob': self.top_prob,
            'num_candidates': self.num_candidates,
            'random_value': self.random_value,
            'sample_time_ms': self.sample_time_ms,
            'token_text': self.token_text,
        }


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Compute softmax with temperature scaling.
    
    Args:
        logits: Raw logit scores from the model
        temperature: Temperature parameter (higher = more random)
        
    Returns:
        Probability distribution
    """
    if temperature != 1.0:
        logits = logits / temperature
    
    # Subtract max for numerical stability
    logits = logits - np.max(logits)
    
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)


def shannon_entropy(probs: np.ndarray) -> float:
    """
    Calculate Shannon entropy of a probability distribution.
    
    Args:
        probs: Probability distribution
        
    Returns:
        Entropy in bits
    """
    # Filter out zeros to avoid log(0)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


class EntropicSampler:
    """
    Token sampler with pluggable entropy source.
    
    This sampler implements standard LLM sampling algorithms but
    uses an external entropy source for the random selection,
    enabling comparison between PRNG and HWRNG.
    """
    
    def __init__(
        self,
        entropy_source: EntropySource,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        repeat_last_n: int = 64,
    ):
        """
        Initialize the sampler.
        
        Args:
            entropy_source: Source of randomness (PRNG or HWRNG)
            temperature: Temperature for softmax (1.0 = neutral)
            top_k: Only consider top K tokens (0 = disabled)
            top_p: Nucleus sampling threshold (0 = disabled)
            min_p: Minimum probability threshold (0 = disabled)
            repeat_penalty: Penalty for repeated tokens (1.0 = no penalty)
            repeat_last_n: How many tokens to look back for repetition
        """
        self.entropy = entropy_source
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.min_p = min_p
        self.repeat_penalty = repeat_penalty
        self.repeat_last_n = repeat_last_n
        
        # Token history for repetition penalty
        self._token_history: List[int] = []
        
        # Statistics
        self._samples_generated = 0
        self._total_sample_time = 0.0
    
    def _apply_repetition_penalty(
        self, 
        logits: np.ndarray, 
        token_history: Optional[List[int]] = None
    ) -> np.ndarray:
        """
        Apply repetition penalty to logits.
        
        Args:
            logits: Raw logit scores
            token_history: Recent tokens to penalize
            
        Returns:
            Modified logits
        """
        if self.repeat_penalty == 1.0:
            return logits
        
        history = token_history if token_history else self._token_history
        
        if not history:
            return logits
        
        # Get recent tokens
        recent = set(history[-self.repeat_last_n:])
        
        # Apply penalty
        logits = logits.copy()
        for token_id in recent:
            if token_id < len(logits):
                if logits[token_id] > 0:
                    logits[token_id] /= self.repeat_penalty
                else:
                    logits[token_id] *= self.repeat_penalty
        
        return logits
    
    def _apply_filters(
        self, 
        probs: np.ndarray, 
        sorted_indices: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply top-k, top-p, and min-p filtering.
        
        Args:
            probs: Probability distribution
            sorted_indices: Indices sorted by probability (descending)
            
        Returns:
            Filtered (probs, indices) tuple
        """
        sorted_probs = probs[sorted_indices]
        
        # Start with all tokens
        mask = np.ones(len(sorted_probs), dtype=bool)
        
        # Top-K filtering
        if self.top_k > 0:
            mask[self.top_k:] = False
        
        # Top-P (nucleus) filtering
        if self.top_p > 0:
            cumsum = np.cumsum(sorted_probs)
            # Find cutoff
            cutoff_idx = np.searchsorted(cumsum, self.top_p)
            # Keep at least one token
            cutoff_idx = max(1, cutoff_idx + 1)
            mask[cutoff_idx:] = False
        
        # Min-P filtering
        if self.min_p > 0:
            # Minimum probability relative to the top token
            threshold = sorted_probs[0] * self.min_p
            mask &= sorted_probs >= threshold
        
        # Apply mask
        filtered_indices = sorted_indices[mask]
        filtered_probs = sorted_probs[mask]
        
        # Renormalize
        if filtered_probs.sum() > 0:
            filtered_probs = filtered_probs / filtered_probs.sum()
        
        return filtered_probs, filtered_indices
    
    def sample(
        self, 
        logits: np.ndarray,
        token_history: Optional[List[int]] = None
    ) -> SamplingResult:
        """
        Sample a token from the logit distribution.
        
        This is the core function where entropy is injected.
        
        Args:
            logits: Raw logit scores from the model (vocab_size,)
            token_history: Optional explicit token history
            
        Returns:
            SamplingResult with selected token and metadata
        """
        start_time = time.perf_counter()
        
        # Ensure logits is a 1D array
        logits = np.asarray(logits).flatten()
        
        # Apply repetition penalty
        logits = self._apply_repetition_penalty(logits, token_history)
        
        # Compute probabilities with temperature
        probs = softmax(logits, self.temperature)
        
        # Sort by probability (descending)
        sorted_indices = np.argsort(probs)[::-1]
        
        # Calculate distribution entropy before filtering
        dist_entropy = shannon_entropy(probs)
        top_prob = probs[sorted_indices[0]]
        
        # Apply filters (top-k, top-p, min-p)
        filtered_probs, filtered_indices = self._apply_filters(probs, sorted_indices)
        
        # Build CDF for inverse transform sampling
        cdf = np.cumsum(filtered_probs)
        
        # === THE CRITICAL MOMENT ===
        # This is where entropy enters the system.
        # The random value determines which token is selected.
        random_value = self.entropy.get_float()
        
        # Inverse transform sampling
        selection_idx = np.searchsorted(cdf, random_value)
        
        # Handle edge cases
        if selection_idx >= len(filtered_indices):
            selection_idx = len(filtered_indices) - 1
        
        # Get the selected token
        selected_token = int(filtered_indices[selection_idx])
        selected_prob = float(filtered_probs[selection_idx])
        selected_logit = float(logits[selected_token])
        
        # Calculate rank (position in original distribution)
        selected_rank = int(np.where(sorted_indices == selected_token)[0][0])
        
        # Update token history
        self._token_history.append(selected_token)
        
        # Calculate timing
        sample_time_ms = (time.perf_counter() - start_time) * 1000
        
        # Update statistics
        self._samples_generated += 1
        self._total_sample_time += sample_time_ms
        
        return SamplingResult(
            token_id=selected_token,
            token_prob=selected_prob,
            token_logit=selected_logit,
            token_rank=selected_rank,
            distribution_entropy=dist_entropy,
            top_prob=top_prob,
            num_candidates=len(filtered_indices),
            random_value=random_value,
            sample_time_ms=sample_time_ms,
        )
    
    def sample_greedy(self, logits: np.ndarray) -> SamplingResult:
        """
        Greedy sampling (always pick most likely token).
        
        Useful for baseline comparison - no entropy involved.
        
        Args:
            logits: Raw logit scores
            
        Returns:
            SamplingResult for the most likely token
        """
        start_time = time.perf_counter()
        
        logits = np.asarray(logits).flatten()
        probs = softmax(logits, self.temperature)
        
        sorted_indices = np.argsort(probs)[::-1]
        
        selected_token = int(sorted_indices[0])
        selected_prob = float(probs[selected_token])
        
        sample_time_ms = (time.perf_counter() - start_time) * 1000
        
        return SamplingResult(
            token_id=selected_token,
            token_prob=selected_prob,
            token_logit=float(logits[selected_token]),
            token_rank=0,
            distribution_entropy=shannon_entropy(probs),
            top_prob=selected_prob,
            num_candidates=1,
            random_value=0.0,  # No randomness used
            sample_time_ms=sample_time_ms,
        )
    
    def reset_history(self):
        """Clear the token history."""
        self._token_history = []
    
    def get_stats(self) -> dict:
        """Get sampler statistics."""
        return {
            'samples_generated': self._samples_generated,
            'total_sample_time_ms': self._total_sample_time,
            'avg_sample_time_ms': (
                self._total_sample_time / self._samples_generated 
                if self._samples_generated > 0 else 0
            ),
            'entropy_source': self.entropy.name,
            'entropy_type': self.entropy.get_source_type(),
            'temperature': self.temperature,
            'top_k': self.top_k,
            'top_p': self.top_p,
            'min_p': self.min_p,
            'repeat_penalty': self.repeat_penalty,
        }


class DualSampler:
    """
    Sampler that can switch between entropy sources.
    
    Useful for A/B testing within the same session.
    """
    
    def __init__(
        self,
        prng_source: EntropySource,
        hwrng_source: EntropySource,
        **kwargs
    ):
        """
        Initialize with both entropy sources.
        
        Args:
            prng_source: PRNG entropy source (control)
            hwrng_source: HWRNG entropy source (experimental)
            **kwargs: Sampling parameters passed to both samplers
        """
        self.prng_sampler = EntropicSampler(prng_source, **kwargs)
        self.hwrng_sampler = EntropicSampler(hwrng_source, **kwargs)
        
        self._active = 'prng'
    
    def set_mode(self, mode: str):
        """
        Set the active sampling mode.
        
        Args:
            mode: Either 'prng' or 'hwrng'
        """
        if mode not in ('prng', 'hwrng'):
            raise ValueError(f"Invalid mode: {mode}")
        self._active = mode
    
    @property
    def active_sampler(self) -> EntropicSampler:
        """Get the currently active sampler."""
        return self.hwrng_sampler if self._active == 'hwrng' else self.prng_sampler
    
    def sample(self, logits: np.ndarray, **kwargs) -> SamplingResult:
        """Sample using the active entropy source."""
        return self.active_sampler.sample(logits, **kwargs)
    
    def reset_history(self):
        """Reset history on both samplers."""
        self.prng_sampler.reset_history()
        self.hwrng_sampler.reset_history()


if __name__ == "__main__":
    # Test the sampler
    print("Testing Entropic Sampler...")
    
    # Create test logits (simulating LLM output)
    np.random.seed(42)
    vocab_size = 32000
    logits = np.random.randn(vocab_size)
    
    # Make some tokens more likely
    logits[100] = 5.0  # High probability
    logits[200] = 4.0
    logits[300] = 3.5
    
    # Test with PRNG
    from entropy_sources.prng import MersenneTwisterRNG
    prng = MersenneTwisterRNG(seed=42)
    
    sampler = EntropicSampler(
        entropy_source=prng,
        temperature=1.0,
        top_k=40,
        top_p=0.95,
    )
    
    print("\nSampling 10 tokens with PRNG (seed=42):")
    print("-" * 60)
    
    for i in range(10):
        result = sampler.sample(logits)
        print(
            f"  {i}: token={result.token_id:5d} "
            f"prob={result.token_prob:.4f} "
            f"rank={result.token_rank:3d} "
            f"entropy={result.distribution_entropy:.2f} bits "
            f"random={result.random_value:.4f}"
        )
    
    # Test with HWRNG
    try:
        from entropy_sources.hwrng import HardwareRNG
        hwrng = HardwareRNG()
        
        sampler_hw = EntropicSampler(
            entropy_source=hwrng,
            temperature=1.0,
            top_k=40,
            top_p=0.95,
        )
        
        print("\nSampling 10 tokens with HWRNG:")
        print("-" * 60)
        
        for i in range(10):
            result = sampler_hw.sample(logits)
            print(
                f"  {i}: token={result.token_id:5d} "
                f"prob={result.token_prob:.4f} "
                f"rank={result.token_rank:3d} "
                f"entropy={result.distribution_entropy:.2f} bits "
                f"random={result.random_value:.4f}"
            )
        
        hwrng.close()
    except Exception as e:
        print(f"\nHWRNG test skipped: {e}")
    
    print(f"\nSampler stats: {sampler.get_stats()}")
