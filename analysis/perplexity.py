"""
Perplexity Analysis
===================

Perplexity measures how "surprised" the model is by its own outputs.
Lower perplexity = more predictable text.
Higher perplexity = more surprising/creative text.

For the Entropic Bridge experiment, we hypothesize that HWRNG
may produce different perplexity patterns than PRNG, potentially
showing:
- Higher variance
- Different distribution shape
- Bursts of high perplexity followed by coherent recovery

Metrics:
- PPL: exp(average negative log-likelihood)
- Token-level PPL: Per-token perplexity for pattern analysis
- Rolling PPL: Windowed perplexity over conversation
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import math


@dataclass
class PerplexityResult:
    """Results from perplexity analysis."""
    
    # Overall metrics
    total_perplexity: float
    mean_token_perplexity: float
    median_token_perplexity: float
    std_token_perplexity: float
    
    # Distribution characteristics
    max_perplexity: float
    min_perplexity: float
    skewness: float
    kurtosis: float
    
    # Token-level data
    token_perplexities: List[float]
    token_probabilities: List[float]
    
    # High-perplexity events (potential "anomalies")
    high_ppl_indices: List[int]  # Indices where PPL > mean + 2*std
    high_ppl_count: int
    
    def to_dict(self) -> dict:
        return {
            'total_perplexity': self.total_perplexity,
            'mean_token_perplexity': self.mean_token_perplexity,
            'median_token_perplexity': self.median_token_perplexity,
            'std_token_perplexity': self.std_token_perplexity,
            'max_perplexity': self.max_perplexity,
            'min_perplexity': self.min_perplexity,
            'skewness': self.skewness,
            'kurtosis': self.kurtosis,
            'high_ppl_count': self.high_ppl_count,
            'num_tokens': len(self.token_perplexities),
        }


def calculate_perplexity(probabilities: List[float]) -> float:
    """
    Calculate perplexity from a list of token probabilities.
    
    PPL = exp(-1/N * sum(log(p_i)))
    
    Args:
        probabilities: List of probabilities for selected tokens
        
    Returns:
        Perplexity value
    """
    if not probabilities:
        return 0.0
    
    # Filter out zeros and very small values
    probs = [max(p, 1e-10) for p in probabilities]
    
    # Calculate negative log-likelihood
    nll = -np.mean([math.log(p) for p in probs])
    
    # Exponentiate to get perplexity
    return math.exp(nll)


def token_perplexity(prob: float) -> float:
    """
    Calculate perplexity for a single token.
    
    This is just 1/p, which is the "surprise" in bits when
    converted to log scale.
    
    Args:
        prob: Probability of the token
        
    Returns:
        Token-level perplexity
    """
    if prob <= 0:
        return float('inf')
    return 1.0 / prob


class PerplexityAnalyzer:
    """
    Comprehensive perplexity analysis for generated text.
    """
    
    def __init__(self, window_size: int = 10):
        """
        Initialize the analyzer.
        
        Args:
            window_size: Window size for rolling perplexity
        """
        self.window_size = window_size
        self._probabilities: List[float] = []
        self._token_ppls: List[float] = []
    
    def add_token(self, probability: float):
        """
        Add a token's probability to the analysis.
        
        Args:
            probability: Probability of the selected token
        """
        self._probabilities.append(probability)
        self._token_ppls.append(token_perplexity(probability))
    
    def add_tokens(self, probabilities: List[float]):
        """
        Add multiple token probabilities.
        
        Args:
            probabilities: List of token probabilities
        """
        for p in probabilities:
            self.add_token(p)
    
    def reset(self):
        """Clear all data."""
        self._probabilities = []
        self._token_ppls = []
    
    def get_rolling_perplexity(self) -> List[float]:
        """
        Calculate rolling perplexity over the sequence.
        
        Returns:
            List of windowed perplexity values
        """
        if len(self._probabilities) < self.window_size:
            return [calculate_perplexity(self._probabilities)]
        
        rolling = []
        for i in range(len(self._probabilities) - self.window_size + 1):
            window = self._probabilities[i:i + self.window_size]
            rolling.append(calculate_perplexity(window))
        
        return rolling
    
    def analyze(self) -> PerplexityResult:
        """
        Perform comprehensive perplexity analysis.
        
        Returns:
            PerplexityResult with all metrics
        """
        if not self._probabilities:
            raise ValueError("No tokens to analyze")
        
        probs = np.array(self._probabilities)
        ppls = np.array(self._token_ppls)
        
        # Overall perplexity
        total_ppl = calculate_perplexity(self._probabilities)
        
        # Token-level statistics
        mean_ppl = np.mean(ppls)
        median_ppl = np.median(ppls)
        std_ppl = np.std(ppls)
        
        # Distribution shape
        try:
            from scipy import stats
            skewness = float(stats.skew(ppls))
            kurtosis = float(stats.kurtosis(ppls))
        except ImportError:
            # Fallback if scipy not available
            skewness = 0.0
            kurtosis = 0.0
        
        # High-perplexity detection
        threshold = mean_ppl + 2 * std_ppl
        high_indices = np.where(ppls > threshold)[0].tolist()
        
        return PerplexityResult(
            total_perplexity=total_ppl,
            mean_token_perplexity=float(mean_ppl),
            median_token_perplexity=float(median_ppl),
            std_token_perplexity=float(std_ppl),
            max_perplexity=float(np.max(ppls)),
            min_perplexity=float(np.min(ppls)),
            skewness=skewness,
            kurtosis=kurtosis,
            token_perplexities=ppls.tolist(),
            token_probabilities=probs.tolist(),
            high_ppl_indices=high_indices,
            high_ppl_count=len(high_indices),
        )
    
    @staticmethod
    def compare(
        result_a: PerplexityResult, 
        result_b: PerplexityResult,
        label_a: str = "A",
        label_b: str = "B"
    ) -> Dict:
        """
        Compare two perplexity results statistically.
        
        Args:
            result_a: First result (e.g., PRNG)
            result_b: Second result (e.g., HWRNG)
            label_a: Label for first condition
            label_b: Label for second condition
            
        Returns:
            Dictionary with comparison statistics
        """
        from scipy import stats
        
        ppls_a = np.array(result_a.token_perplexities)
        ppls_b = np.array(result_b.token_perplexities)
        
        # Mann-Whitney U test (non-parametric)
        u_stat, u_pvalue = stats.mannwhitneyu(
            ppls_a, ppls_b, alternative='two-sided'
        )
        
        # Kolmogorov-Smirnov test (distribution difference)
        ks_stat, ks_pvalue = stats.ks_2samp(ppls_a, ppls_b)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(
            (ppls_a.std()**2 + ppls_b.std()**2) / 2
        )
        cohens_d = (ppls_a.mean() - ppls_b.mean()) / pooled_std if pooled_std > 0 else 0
        
        # Variance ratio (F-test)
        var_ratio = ppls_a.var() / ppls_b.var() if ppls_b.var() > 0 else 0
        
        return {
            'labels': (label_a, label_b),
            'means': (float(ppls_a.mean()), float(ppls_b.mean())),
            'stds': (float(ppls_a.std()), float(ppls_b.std())),
            'medians': (float(np.median(ppls_a)), float(np.median(ppls_b))),
            'mann_whitney_u': float(u_stat),
            'mann_whitney_p': float(u_pvalue),
            'ks_statistic': float(ks_stat),
            'ks_p': float(ks_pvalue),
            'cohens_d': float(cohens_d),
            'variance_ratio': float(var_ratio),
            'significant_difference': u_pvalue < 0.05,
        }


if __name__ == "__main__":
    # Test the analyzer
    print("Testing Perplexity Analyzer...")
    
    # Simulate PRNG-like output (more consistent)
    np.random.seed(42)
    prng_probs = np.random.beta(5, 2, 100)  # Skewed toward higher probs
    prng_probs = np.clip(prng_probs, 0.01, 0.99)
    
    # Simulate HWRNG-like output (more variable with bursts)
    hwrng_probs = np.random.beta(3, 3, 100)  # More uniform
    # Add some "burst" events (low probability = high perplexity)
    burst_indices = [15, 45, 72]
    for idx in burst_indices:
        hwrng_probs[idx:idx+3] = np.random.uniform(0.01, 0.05, 3)
    hwrng_probs = np.clip(hwrng_probs, 0.01, 0.99)
    
    # Analyze PRNG
    analyzer_prng = PerplexityAnalyzer()
    analyzer_prng.add_tokens(prng_probs.tolist())
    result_prng = analyzer_prng.analyze()
    
    print("\nPRNG Condition:")
    print(f"  Total PPL: {result_prng.total_perplexity:.2f}")
    print(f"  Mean token PPL: {result_prng.mean_token_perplexity:.2f}")
    print(f"  Std token PPL: {result_prng.std_token_perplexity:.2f}")
    print(f"  High PPL events: {result_prng.high_ppl_count}")
    
    # Analyze HWRNG
    analyzer_hwrng = PerplexityAnalyzer()
    analyzer_hwrng.add_tokens(hwrng_probs.tolist())
    result_hwrng = analyzer_hwrng.analyze()
    
    print("\nHWRNG Condition:")
    print(f"  Total PPL: {result_hwrng.total_perplexity:.2f}")
    print(f"  Mean token PPL: {result_hwrng.mean_token_perplexity:.2f}")
    print(f"  Std token PPL: {result_hwrng.std_token_perplexity:.2f}")
    print(f"  High PPL events: {result_hwrng.high_ppl_count}")
    
    # Compare
    comparison = PerplexityAnalyzer.compare(
        result_prng, result_hwrng,
        label_a="PRNG", label_b="HWRNG"
    )
    
    print("\nComparison:")
    print(f"  Mann-Whitney p-value: {comparison['mann_whitney_p']:.4f}")
    print(f"  Cohen's d: {comparison['cohens_d']:.3f}")
    print(f"  Significant difference: {comparison['significant_difference']}")
