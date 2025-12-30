"""
Burstiness Analysis
===================

Burstiness measures the temporal clustering of events.

B = (σ_τ - μ_τ) / (σ_τ + μ_τ)

Where τ represents inter-event times or magnitudes.

Interpretation:
- B = -1: Perfectly periodic (machine-like)
- B = 0: Random/Poisson (neutral)
- B = +1: Extremely bursty (human-like)

For the Entropic Bridge experiment, we measure burstiness in:
1. Token probability sequences
2. Perplexity "spikes"
3. Semantic shift magnitudes

The hypothesis suggests HWRNG may produce more organic (positive B)
patterns compared to PRNG's more uniform patterns.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class BurstinessResult:
    """Results from burstiness analysis."""
    
    # Main burstiness coefficient
    burstiness: float  # -1 to +1
    
    # Component statistics
    mean_interval: float
    std_interval: float
    
    # Interpretation
    interpretation: str  # 'periodic', 'random', 'bursty'
    
    # Memory coefficient (correlation between successive intervals)
    memory: float
    
    # Additional metrics
    coefficient_of_variation: float
    num_intervals: int
    
    # Raw data
    intervals: List[float]
    
    def to_dict(self) -> dict:
        return {
            'burstiness': self.burstiness,
            'mean_interval': self.mean_interval,
            'std_interval': self.std_interval,
            'interpretation': self.interpretation,
            'memory': self.memory,
            'coefficient_of_variation': self.coefficient_of_variation,
            'num_intervals': self.num_intervals,
        }


def calculate_burstiness(values: List[float]) -> float:
    """
    Calculate burstiness coefficient from a sequence.
    
    B = (σ - μ) / (σ + μ)
    
    Args:
        values: Sequence of inter-event times or magnitudes
        
    Returns:
        Burstiness coefficient (-1 to +1)
    """
    if len(values) < 2:
        return 0.0
    
    arr = np.array(values)
    mean = np.mean(arr)
    std = np.std(arr)
    
    if mean + std == 0:
        return 0.0
    
    return (std - mean) / (std + mean)


def calculate_memory(values: List[float]) -> float:
    """
    Calculate memory coefficient (temporal correlation).
    
    M = (1/n) * Σ[(τ_i - μ)(τ_{i+1} - μ)] / σ²
    
    This measures how successive intervals are correlated.
    
    Args:
        values: Sequence of inter-event times
        
    Returns:
        Memory coefficient (-1 to +1)
    """
    if len(values) < 3:
        return 0.0
    
    arr = np.array(values)
    mean = np.mean(arr)
    var = np.var(arr)
    
    if var == 0:
        return 0.0
    
    # Calculate autocorrelation at lag 1
    n = len(arr) - 1
    memory = np.sum((arr[:-1] - mean) * (arr[1:] - mean)) / (n * var)
    
    return float(np.clip(memory, -1, 1))


def extract_intervals(
    values: List[float],
    threshold: Optional[float] = None
) -> List[float]:
    """
    Extract inter-event intervals from a value sequence.
    
    Events are defined as values exceeding a threshold.
    The interval is the number of steps between events.
    
    Args:
        values: Sequence of values (e.g., perplexities)
        threshold: Threshold for defining an "event"
                  If None, uses mean + std
    
    Returns:
        List of inter-event intervals
    """
    arr = np.array(values)
    
    if threshold is None:
        threshold = np.mean(arr) + np.std(arr)
    
    # Find event indices
    event_indices = np.where(arr > threshold)[0]
    
    if len(event_indices) < 2:
        return []
    
    # Calculate intervals
    intervals = np.diff(event_indices).tolist()
    
    return intervals


class BurstinessAnalyzer:
    """
    Comprehensive burstiness analysis for generated text.
    """
    
    def __init__(self):
        self._values: List[float] = []
    
    def add_value(self, value: float):
        """Add a value (e.g., token perplexity) to the sequence."""
        self._values.append(value)
    
    def add_values(self, values: List[float]):
        """Add multiple values."""
        self._values.extend(values)
    
    def reset(self):
        """Clear all data."""
        self._values = []
    
    def analyze_raw(self) -> BurstinessResult:
        """
        Analyze burstiness of the raw value sequence.
        
        Treats consecutive values as "intervals" between observations.
        
        Returns:
            BurstinessResult
        """
        if len(self._values) < 2:
            raise ValueError("Need at least 2 values for burstiness analysis")
        
        # Use the values directly as intervals
        intervals = self._values
        
        return self._analyze_intervals(intervals)
    
    def analyze_events(
        self, 
        threshold: Optional[float] = None
    ) -> BurstinessResult:
        """
        Analyze burstiness of events (values exceeding threshold).
        
        Args:
            threshold: Event threshold (None = mean + std)
            
        Returns:
            BurstinessResult
        """
        intervals = extract_intervals(self._values, threshold)
        
        if len(intervals) < 2:
            # Not enough events for analysis
            return BurstinessResult(
                burstiness=0.0,
                mean_interval=0.0,
                std_interval=0.0,
                interpretation='insufficient_data',
                memory=0.0,
                coefficient_of_variation=0.0,
                num_intervals=0,
                intervals=[],
            )
        
        return self._analyze_intervals(intervals)
    
    def _analyze_intervals(self, intervals: List[float]) -> BurstinessResult:
        """Analyze a list of intervals."""
        arr = np.array(intervals)
        
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        
        # Burstiness coefficient
        burstiness = calculate_burstiness(intervals)
        
        # Memory coefficient
        memory = calculate_memory(intervals)
        
        # Coefficient of variation
        cv = std / mean if mean > 0 else 0.0
        
        # Interpretation
        if burstiness < -0.3:
            interpretation = 'periodic'
        elif burstiness > 0.3:
            interpretation = 'bursty'
        else:
            interpretation = 'random'
        
        return BurstinessResult(
            burstiness=burstiness,
            mean_interval=mean,
            std_interval=std,
            interpretation=interpretation,
            memory=memory,
            coefficient_of_variation=cv,
            num_intervals=len(intervals),
            intervals=intervals,
        )
    
    def analyze_multi_scale(
        self, 
        window_sizes: List[int] = [5, 10, 20, 50]
    ) -> Dict[int, BurstinessResult]:
        """
        Analyze burstiness at multiple temporal scales.
        
        Args:
            window_sizes: List of window sizes for aggregation
            
        Returns:
            Dictionary mapping window size to BurstinessResult
        """
        results = {}
        
        for window in window_sizes:
            if len(self._values) < window * 2:
                continue
            
            # Aggregate values by window
            arr = np.array(self._values)
            n_windows = len(arr) // window
            aggregated = [
                np.mean(arr[i*window:(i+1)*window])
                for i in range(n_windows)
            ]
            
            # Analyze aggregated sequence
            temp_analyzer = BurstinessAnalyzer()
            temp_analyzer.add_values(aggregated)
            results[window] = temp_analyzer.analyze_raw()
        
        return results
    
    @staticmethod
    def compare(
        result_a: BurstinessResult,
        result_b: BurstinessResult,
        label_a: str = "A",
        label_b: str = "B"
    ) -> Dict:
        """
        Compare two burstiness results.
        
        Args:
            result_a: First result (e.g., PRNG)
            result_b: Second result (e.g., HWRNG)
            
        Returns:
            Comparison dictionary
        """
        # Difference in burstiness
        b_diff = result_b.burstiness - result_a.burstiness
        
        # Which is more "organic" (positive burstiness)?
        if result_a.burstiness > result_b.burstiness:
            more_organic = label_a
        elif result_b.burstiness > result_a.burstiness:
            more_organic = label_b
        else:
            more_organic = "equal"
        
        # Statistical comparison of intervals
        if result_a.intervals and result_b.intervals:
            from scipy import stats
            u_stat, u_pvalue = stats.mannwhitneyu(
                result_a.intervals,
                result_b.intervals,
                alternative='two-sided'
            )
        else:
            u_stat, u_pvalue = 0, 1.0
        
        return {
            'labels': (label_a, label_b),
            'burstiness': (result_a.burstiness, result_b.burstiness),
            'burstiness_difference': b_diff,
            'more_organic': more_organic,
            'memory': (result_a.memory, result_b.memory),
            'mann_whitney_p': float(u_pvalue),
            'interpretations': (result_a.interpretation, result_b.interpretation),
        }


def analyze_token_rhythm(
    token_times_ms: List[float],
    token_probs: List[float]
) -> Dict:
    """
    Analyze the "rhythm" of token generation.
    
    Combines timing and probability information to detect
    patterns in how the model generates text.
    
    Args:
        token_times_ms: Time to generate each token (ms)
        token_probs: Probability of each token
        
    Returns:
        Dictionary with rhythm analysis
    """
    # Timing burstiness
    time_analyzer = BurstinessAnalyzer()
    time_analyzer.add_values(token_times_ms)
    time_burst = time_analyzer.analyze_raw()
    
    # Probability burstiness (inverted - low prob = event)
    inv_probs = [1.0 / max(p, 0.001) for p in token_probs]
    prob_analyzer = BurstinessAnalyzer()
    prob_analyzer.add_values(inv_probs)
    prob_burst = prob_analyzer.analyze_raw()
    
    # Cross-correlation between time and probability
    if len(token_times_ms) == len(token_probs) and len(token_times_ms) > 1:
        correlation = float(np.corrcoef(token_times_ms, inv_probs)[0, 1])
    else:
        correlation = 0.0
    
    return {
        'time_burstiness': time_burst.burstiness,
        'prob_burstiness': prob_burst.burstiness,
        'time_prob_correlation': correlation,
        'time_interpretation': time_burst.interpretation,
        'prob_interpretation': prob_burst.interpretation,
    }


if __name__ == "__main__":
    # Test the analyzer
    print("Testing Burstiness Analyzer...")
    
    # Create test sequences
    np.random.seed(42)
    
    # Periodic sequence (machine-like)
    periodic = np.ones(100) * 5 + np.random.normal(0, 0.1, 100)
    periodic = np.clip(periodic, 1, 10)
    
    # Random sequence (Poisson-like)
    random_seq = np.random.exponential(5, 100)
    
    # Bursty sequence (human-like)
    bursty = []
    state = 'low'
    for _ in range(100):
        if state == 'low':
            bursty.append(np.random.uniform(1, 3))
            if np.random.random() < 0.1:
                state = 'high'
        else:
            bursty.append(np.random.uniform(8, 15))
            if np.random.random() < 0.3:
                state = 'low'
    bursty = np.array(bursty)
    
    # Analyze each
    for name, seq in [('Periodic', periodic), ('Random', random_seq), ('Bursty', bursty)]:
        analyzer = BurstinessAnalyzer()
        analyzer.add_values(seq.tolist())
        result = analyzer.analyze_raw()
        
        print(f"\n{name} Sequence:")
        print(f"  Burstiness: {result.burstiness:.3f}")
        print(f"  Memory: {result.memory:.3f}")
        print(f"  Interpretation: {result.interpretation}")
        print(f"  CV: {result.coefficient_of_variation:.3f}")
    
    # Compare periodic vs bursty
    print("\nComparison (Periodic vs Bursty):")
    analyzer_p = BurstinessAnalyzer()
    analyzer_p.add_values(periodic.tolist())
    result_p = analyzer_p.analyze_raw()
    
    analyzer_b = BurstinessAnalyzer()
    analyzer_b.add_values(bursty.tolist())
    result_b = analyzer_b.analyze_raw()
    
    comparison = BurstinessAnalyzer.compare(
        result_p, result_b,
        label_a="Periodic", label_b="Bursty"
    )
    print(f"  More organic: {comparison['more_organic']}")
    print(f"  Burstiness difference: {comparison['burstiness_difference']:.3f}")
