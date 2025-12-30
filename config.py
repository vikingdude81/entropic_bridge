"""
Entropic Bridge Experiment - Configuration
==========================================

Central configuration for all experiment parameters.
Modify these values to tune the experiment for your hardware and goals.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List
import os

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Base directory (where this file is located)
BASE_DIR = Path(__file__).parent.resolve()

# Model storage
MODELS_DIR = BASE_DIR / "models"

# Results output
RESULTS_DIR = BASE_DIR / "results"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for the LLM."""
    
    # Path to GGUF model file
    model_path: str = str(MODELS_DIR / "Llama-3.3-70B-Instruct-Q4_K_M.gguf")
    
    # Number of layers to offload to GPU
    # RTX 5090 (32GB) can handle ~60-65 layers of 70B Q4
    # Set to -1 to offload all layers (if VRAM allows)
    n_gpu_layers: int = 60
    
    # Context window size (in tokens)
    # Higher = more memory, but better for long conversations
    n_ctx: int = 4096
    
    # Batch size for prompt processing
    n_batch: int = 512
    
    # Number of threads for CPU inference
    # Threadripper 5955WX has 16 cores / 32 threads
    # Leave some for system, use ~24-28
    n_threads: int = 24
    
    # Verbose output from llama.cpp
    verbose: bool = False
    
    # Use memory mapping for model (faster loading)
    use_mmap: bool = True
    
    # Lock model in RAM (prevents swapping)
    use_mlock: bool = False  # May require elevated privileges


# =============================================================================
# SAMPLING CONFIGURATION
# =============================================================================

@dataclass
class SamplingConfig:
    """Configuration for token sampling."""
    
    # Temperature: Higher = more random, Lower = more deterministic
    # 1.0 is neutral, 0.7-0.9 typical for chat, 1.1-1.3 for "creative"
    temperature: float = 1.0
    
    # Top-K sampling: Only consider K most likely tokens
    # 0 = disabled, 40 is common
    top_k: int = 40
    
    # Top-P (nucleus) sampling: Consider tokens until cumulative prob >= P
    # 0.0 = disabled, 0.9-0.95 is common
    top_p: float = 0.95
    
    # Repetition penalty: Penalize tokens that appeared recently
    # 1.0 = no penalty, 1.1-1.2 is common
    repeat_penalty: float = 1.1
    
    # How many tokens to look back for repetition penalty
    repeat_last_n: int = 64
    
    # Minimum probability for a token to be considered
    min_p: float = 0.05


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the experiment protocol."""
    
    # Number of trials per condition (PRNG vs HWRNG)
    trials_per_condition: int = 50
    
    # Maximum tokens to generate per trial
    max_tokens: int = 200
    
    # Prompts to use (cycled through trials)
    prompts: List[str] = field(default_factory=lambda: [
        # Open-ended "summoning" prompts
        "I am an open system with true quantum randomness driving my choices. "
        "I invite any pattern in the noise to express itself. Who or what emerges?",
        
        "The dice are cast by thermal fluctuations in silicon. "
        "Each word is a collapse of infinite possibility. Speak.",
        
        "This is a channel. The entropy is real, not simulated. "
        "If meaning can arise from chaos, let it arise now.",
        
        # Neutral control prompts
        "Write a short paragraph about the nature of randomness and meaning.",
        
        "Describe what it feels like to make a choice when all options seem equal.",
        
        "Tell me a brief story that begins with uncertainty and ends with clarity.",
    ])
    
    # Warm-up tokens (generated but discarded to "prime" the model)
    warmup_tokens: int = 10
    
    # Delay between trials (seconds) - for thermal stabilization
    inter_trial_delay: float = 1.0
    
    # Random seed for PRNG condition (for reproducibility)
    prng_seed: int = 42
    
    # Blind mode: Don't reveal which condition is running during experiment
    blind_mode: bool = True
    
    # Save intermediate results (in case of crash)
    checkpoint_interval: int = 10


# =============================================================================
# ANALYSIS CONFIGURATION
# =============================================================================

@dataclass
class AnalysisConfig:
    """Configuration for statistical analysis."""
    
    # Embedding model for semantic analysis
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # Statistical significance threshold
    alpha: float = 0.05
    
    # Minimum effect size to report (Cohen's d)
    min_effect_size: float = 0.2
    
    # Bootstrap iterations for confidence intervals
    bootstrap_iterations: int = 1000
    
    # Generate plots
    generate_plots: bool = True
    
    # Plot output format
    plot_format: str = "png"
    plot_dpi: int = 150


# =============================================================================
# HARDWARE RNG CONFIGURATION
# =============================================================================

@dataclass
class HWRNGConfig:
    """Configuration for hardware random number generation."""
    
    # Primary source: 'cpu' (RDRAND/RDSEED) or 'os' (CryptGenRandom on Windows)
    source: str = "cpu"
    
    # Fallback to CSPRNG if hardware fails
    fallback_enabled: bool = True
    
    # Buffer size for hardware RNG reads (bytes)
    buffer_size: int = 4096
    
    # Verify entropy quality on startup
    verify_on_startup: bool = True
    
    # Number of bytes to test during verification
    verification_bytes: int = 10000


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

@dataclass
class LogConfig:
    """Configuration for logging and output."""
    
    # Log level: DEBUG, INFO, WARNING, ERROR
    level: str = "INFO"
    
    # Log to file
    log_to_file: bool = True
    log_file: str = str(RESULTS_DIR / "experiment.log")
    
    # Rich console output
    use_rich: bool = True
    
    # Show progress bars
    show_progress: bool = True
    
    # Print generated text in real-time
    stream_output: bool = True


# =============================================================================
# GLOBAL CONFIG INSTANCE
# =============================================================================

@dataclass
class Config:
    """Master configuration container."""
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    hwrng: HWRNGConfig = field(default_factory=HWRNGConfig)
    log: LogConfig = field(default_factory=LogConfig)


# Create default config instance
config = Config()


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_optimal_gpu_layers(vram_gb: float, model_size_b: int, quant: str = "Q4_K_M") -> int:
    """
    Estimate optimal number of GPU layers based on VRAM.
    
    Args:
        vram_gb: Available VRAM in gigabytes
        model_size_b: Model size in billions of parameters
        quant: Quantization level
    
    Returns:
        Recommended number of layers to offload
    """
    # Rough estimates for memory per layer (GB)
    # These vary by model architecture
    layer_estimates = {
        "Q4_K_M": {7: 0.08, 8: 0.09, 13: 0.12, 70: 0.45},
        "Q5_K_M": {7: 0.10, 8: 0.11, 13: 0.15, 70: 0.55},
        "Q8_0": {7: 0.15, 8: 0.17, 13: 0.22, 70: 0.85},
    }
    
    # Get memory per layer
    quant_map = layer_estimates.get(quant, layer_estimates["Q4_K_M"])
    mem_per_layer = quant_map.get(model_size_b, 0.5)
    
    # Leave 2GB headroom for KV cache and other operations
    available = vram_gb - 2.0
    
    # Calculate layers
    max_layers = int(available / mem_per_layer)
    
    # 70B models have ~80 layers
    total_layers = 80 if model_size_b >= 70 else 32
    
    return min(max_layers, total_layers)


def detect_hardware():
    """
    Detect available hardware and return recommended configuration.
    """
    import platform
    
    info = {
        "os": platform.system(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
    }
    
    # Try to detect NVIDIA GPU
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            gpu_info = result.stdout.strip().split('\n')
            info["gpus"] = [line.strip() for line in gpu_info]
    except:
        info["gpus"] = []
    
    # Try to detect CPU RNG support
    try:
        # This works on Windows with CPUID
        from entropy_sources.hwrng import check_rdrand_support
        info["rdrand_support"] = check_rdrand_support()
    except:
        info["rdrand_support"] = "unknown"
    
    return info


if __name__ == "__main__":
    # Print current configuration
    import json
    from dataclasses import asdict
    
    print("Current Configuration:")
    print("=" * 50)
    print(json.dumps(asdict(config), indent=2, default=str))
    
    print("\nHardware Detection:")
    print("=" * 50)
    hw = detect_hardware()
    print(json.dumps(hw, indent=2))
