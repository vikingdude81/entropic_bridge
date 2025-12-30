"""
Analysis Package
================

Statistical analysis tools for comparing experimental conditions.

Modules:
- perplexity: Measures model "surprise" at its own outputs
- burstiness: Measures temporal patterns in token generation
- semantic_drift: Measures meaning trajectory over conversation
"""

from .perplexity import PerplexityAnalyzer, calculate_perplexity
from .burstiness import BurstinessAnalyzer, calculate_burstiness
from .semantic_drift import SemanticDriftAnalyzer

__all__ = [
    'PerplexityAnalyzer',
    'calculate_perplexity',
    'BurstinessAnalyzer', 
    'calculate_burstiness',
    'SemanticDriftAnalyzer',
]
