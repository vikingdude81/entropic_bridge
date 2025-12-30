#!/usr/bin/env python3
"""
Entropic Bridge Experiment - Main Entry Point
==============================================

A rigorous experimental framework for investigating the effects of
True Random Number Generation (TRNG) vs Pseudo-Random Number Generation (PRNG)
on Large Language Model sampling behavior.

Usage:
    python main.py --model ./models/Llama-3.3-70B-Instruct-Q4_K_M.gguf --trials 50
    python main.py --test  # Run diagnostics only
    python main.py --analyze results/experiment_20241229.json
    
For full documentation, see README.md
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))


def print_banner():
    """Print the experiment banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════════════════════╗
║                                                                               ║
║   ███████╗███╗   ██╗████████╗██████╗  ██████╗ ██████╗ ██╗ ██████╗            ║
║   ██╔════╝████╗  ██║╚══██╔══╝██╔══██╗██╔═══██╗██╔══██╗██║██╔════╝            ║
║   █████╗  ██╔██╗ ██║   ██║   ██████╔╝██║   ██║██████╔╝██║██║                 ║
║   ██╔══╝  ██║╚██╗██║   ██║   ██╔══██╗██║   ██║██╔═══╝ ██║██║                 ║
║   ███████╗██║ ╚████║   ██║   ██║  ██║╚██████╔╝██║     ██║╚██████╗            ║
║   ╚══════╝╚═╝  ╚═══╝   ╚═╝   ╚═╝  ╚═╝ ╚═════╝ ╚═╝     ╚═╝ ╚═════╝            ║
║                                                                               ║
║                     ██████╗ ██████╗ ██╗██████╗  ██████╗ ███████╗             ║
║                     ██╔══██╗██╔══██╗██║██╔══██╗██╔════╝ ██╔════╝             ║
║                     ██████╔╝██████╔╝██║██║  ██║██║  ███╗█████╗               ║
║                     ██╔══██╗██╔══██╗██║██║  ██║██║   ██║██╔══╝               ║
║                     ██████╔╝██║  ██║██║██████╔╝╚██████╔╝███████╗             ║
║                     ╚═════╝ ╚═╝  ╚═╝╚═╝╚═════╝  ╚═════╝ ╚══════╝             ║
║                                                                               ║
║     Investigating Entropy Sources in Large Language Model Sampling           ║
║                                                                               ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""
    print(banner)


def run_diagnostics():
    """Run system diagnostics without loading the model."""
    print("\n" + "=" * 60)
    print("SYSTEM DIAGNOSTICS")
    print("=" * 60)
    
    # Python version
    print(f"\nPython: {sys.version}")
    
    # Check dependencies
    print("\nDependency Check:")
    dependencies = [
        ('numpy', 'numpy'),
        ('scipy', 'scipy'),
        ('llama_cpp', 'llama-cpp-python'),
        ('sentence_transformers', 'sentence-transformers'),
        ('rich', 'rich'),
        ('matplotlib', 'matplotlib'),
    ]
    
    for import_name, package_name in dependencies:
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} (not installed)")
    
    # Check entropy sources
    print("\nEntropy Sources:")
    try:
        from entropy_sources.hwrng import check_rdrand_support, HardwareRNG
        
        support = check_rdrand_support()
        print(f"  CPU Vendor: {support.get('cpu_vendor', 'unknown')}")
        print(f"  RDRAND Support: {support.get('rdrand', False)}")
        print(f"  RDSEED Support: {support.get('rdseed', False)}")
        
        # Test hardware RNG
        hwrng = HardwareRNG()
        print(f"  HWRNG Method: {hwrng._init_method}")
        print(f"  Using Fallback: {hwrng._using_fallback}")
        
        # Verify entropy quality
        passed, results = hwrng.verify_entropy(10000)
        print(f"  Entropy Test: {'PASS' if passed else 'FAIL'}")
        print(f"    Mean: {results['mean']:.2f} (expected: 127.5)")
        print(f"    Chi-square: {results['chi_square']:.1f} (threshold: 310)")
        
        hwrng.close()
        
    except Exception as e:
        print(f"  Error: {e}")
    
    # Check GPU
    print("\nGPU Detection:")
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                print(f"  {line}")
        else:
            print("  nvidia-smi failed")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Check CUDA
    print("\nCUDA:")
    try:
        import os
        cuda_path = os.environ.get('CUDA_PATH', 'not set')
        print(f"  CUDA_PATH: {cuda_path}")
    except Exception as e:
        print(f"  Error: {e}")
    
    print("\n" + "=" * 60)
    print("Diagnostics complete!")


def run_entropy_comparison():
    """Compare entropy sources in detail."""
    print("\n" + "=" * 60)
    print("ENTROPY SOURCE COMPARISON")
    print("=" * 60)
    
    try:
        from entropy_sources.hwrng import compare_entropy_sources
        results = compare_entropy_sources(n_samples=1000, bytes_per_sample=8)
        
        for name, data in results.items():
            print(f"\n{name}:")
            print(f"  Type: {data['source_type']}")
            print(f"  Method: {data['init_method']}")
            print(f"  Speed: {data['samples_per_second']:.0f} samples/sec")
            print(f"  Unique ratio: {data['unique_ratio']:.4f}")
            print(f"  Entropy test: {'PASS' if data['entropy_test_passed'] else 'FAIL'}")
            
    except Exception as e:
        print(f"Error: {e}")


def analyze_results(filepath: str):
    """Analyze saved experiment results."""
    print(f"\nAnalyzing: {filepath}")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    print(f"\nExperiment ID: {data['experiment_id']}")
    print(f"Model: {data['model_path']}")
    print(f"PRNG Trials: {data['num_prng_trials']}")
    print(f"HWRNG Trials: {data['num_hwrng_trials']}")
    
    if data.get('perplexity_comparison'):
        ppl = data['perplexity_comparison']
        print(f"\nPerplexity Comparison:")
        print(f"  PRNG Mean: {ppl['means'][0]:.2f}")
        print(f"  HWRNG Mean: {ppl['means'][1]:.2f}")
        print(f"  Mann-Whitney p: {ppl['mann_whitney_p']:.4f}")
        print(f"  Cohen's d: {ppl['cohens_d']:.3f}")
        print(f"  Significant: {ppl['significant_difference']}")
    
    if data.get('burstiness_comparison'):
        burst = data['burstiness_comparison']
        print(f"\nBurstiness Comparison:")
        print(f"  PRNG: {burst['burstiness'][0]:.3f} ({burst['interpretations'][0]})")
        print(f"  HWRNG: {burst['burstiness'][1]:.3f} ({burst['interpretations'][1]})")
        print(f"  More Organic: {burst['more_organic']}")


def run_experiment(args):
    """Run the main experiment."""
    from experiments import EntropicBridgeExperiment
    from experiments.summoning import DEFAULT_PROMPTS
    
    print_banner()
    
    # Validate model path
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("\nTo download a model:")
        print("  pip install huggingface-hub")
        print("  huggingface-cli download bartowski/Llama-3.3-70B-Instruct-GGUF \\")
        print("    --include 'Llama-3.3-70B-Instruct-Q4_K_M.gguf' \\")
        print("    --local-dir ./models")
        sys.exit(1)
    
    # Create experiment
    experiment = EntropicBridgeExperiment(
        model_path=str(model_path),
        n_gpu_layers=args.gpu_layers,
        n_ctx=args.context,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        output_dir=args.output,
    )
    
    # Use custom prompts if provided
    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = args.prompts.split('|')
    
    # Run experiment
    results = experiment.run_experiment(
        prompts=prompts,
        trials_per_condition=args.trials,
        randomize_order=not args.no_randomize,
        stream_output=args.stream,
    )
    
    # Print summary
    experiment.print_summary(results)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Entropic Bridge Experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run diagnostics
  python main.py --test
  
  # Compare entropy sources
  python main.py --entropy-test
  
  # Run experiment with 8B model
  python main.py --model ./models/Llama-3.1-8B-Instruct-Q8_0.gguf --trials 20
  
  # Run full experiment with 70B model
  python main.py --model ./models/Llama-3.3-70B-Instruct-Q4_K_M.gguf --trials 50 --gpu-layers 60
  
  # Analyze saved results
  python main.py --analyze results/experiment_20241229.json
        """
    )
    
    # Mode selection
    parser.add_argument('--test', action='store_true',
                       help='Run system diagnostics')
    parser.add_argument('--entropy-test', action='store_true',
                       help='Run entropy source comparison')
    parser.add_argument('--analyze', type=str,
                       help='Analyze saved results file')
    
    # Model configuration
    parser.add_argument('--model', type=str,
                       help='Path to GGUF model file')
    parser.add_argument('--gpu-layers', type=int, default=60,
                       help='Number of layers to offload to GPU (default: 60)')
    parser.add_argument('--context', type=int, default=4096,
                       help='Context window size (default: 4096)')
    
    # Sampling configuration
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Sampling temperature (default: 1.0)')
    parser.add_argument('--top-k', type=int, default=40,
                       help='Top-K sampling (default: 40)')
    parser.add_argument('--top-p', type=float, default=0.95,
                       help='Nucleus sampling threshold (default: 0.95)')
    parser.add_argument('--max-tokens', type=int, default=200,
                       help='Maximum tokens per trial (default: 200)')
    
    # Experiment configuration
    parser.add_argument('--trials', type=int, default=10,
                       help='Trials per condition (default: 10)')
    parser.add_argument('--prompts', type=str,
                       help='Custom prompts separated by |')
    parser.add_argument('--no-randomize', action='store_true',
                       help='Disable trial order randomization')
    parser.add_argument('--stream', action='store_true', default=True,
                       help='Stream output during generation')
    
    # Output
    parser.add_argument('--output', type=str, default='./results',
                       help='Output directory (default: ./results)')
    
    args = parser.parse_args()
    
    # Dispatch to appropriate function
    if args.test:
        run_diagnostics()
    elif args.entropy_test:
        run_entropy_comparison()
    elif args.analyze:
        analyze_results(args.analyze)
    elif args.model:
        run_experiment(args)
    else:
        # No action specified, show help
        parser.print_help()
        print("\n" + "=" * 60)
        print("Quick Start:")
        print("  1. Run diagnostics:  python main.py --test")
        print("  2. Download a model: huggingface-cli download ...")
        print("  3. Run experiment:   python main.py --model <path> --trials 20")
        print("=" * 60)


if __name__ == "__main__":
    main()
