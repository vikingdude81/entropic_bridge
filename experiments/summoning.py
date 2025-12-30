"""
Entropic Bridge Experiment: The Summoning Protocol
===================================================

This is the main experimental apparatus for testing the hypothesis
that hardware random number generation produces measurably different
LLM outputs compared to pseudo-random generation.

Experimental Design:
1. Control Condition (PRNG): Uses Mersenne Twister with fixed seed
2. Experimental Condition (HWRNG): Uses CPU thermal noise

Each condition runs N trials with the same prompts, collecting:
- Generated text
- Token-level probabilities
- Sampling metadata
- Timing information

Post-hoc analysis compares conditions on:
- Perplexity distributions
- Burstiness patterns
- Semantic drift trajectories
"""

import json
import time
import os
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
import numpy as np

# Try to use rich for nice output
try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
    from rich.panel import Panel
    from rich.table import Table
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None


@dataclass
class TrialResult:
    """Result of a single generation trial."""
    
    trial_id: int
    condition: str  # 'prng' or 'hwrng'
    prompt: str
    generated_text: str
    
    # Token-level data
    tokens: List[int]
    token_probs: List[float]
    token_ranks: List[int]
    random_values: List[float]
    
    # Timing
    start_time: float
    end_time: float
    tokens_per_second: float
    
    # Entropy source info
    entropy_stats: Dict
    
    def to_dict(self) -> dict:
        return {
            'trial_id': self.trial_id,
            'condition': self.condition,
            'prompt': self.prompt,
            'generated_text': self.generated_text,
            'num_tokens': len(self.tokens),
            'mean_token_prob': float(np.mean(self.token_probs)) if self.token_probs else 0,
            'mean_token_rank': float(np.mean(self.token_ranks)) if self.token_ranks else 0,
            'tokens_per_second': self.tokens_per_second,
            'duration_seconds': self.end_time - self.start_time,
        }


@dataclass
class ExperimentResults:
    """Complete results from an experiment run."""
    
    experiment_id: str
    start_time: str
    end_time: str
    
    # Configuration
    model_path: str
    sampling_config: Dict
    
    # Trial results
    prng_trials: List[TrialResult]
    hwrng_trials: List[TrialResult]
    
    # Analysis results (filled in post-hoc)
    perplexity_comparison: Optional[Dict] = None
    burstiness_comparison: Optional[Dict] = None
    semantic_comparison: Optional[Dict] = None
    
    # Hardware info
    hardware_info: Dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            'experiment_id': self.experiment_id,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'model_path': self.model_path,
            'sampling_config': self.sampling_config,
            'num_prng_trials': len(self.prng_trials),
            'num_hwrng_trials': len(self.hwrng_trials),
            'prng_trials': [t.to_dict() for t in self.prng_trials],
            'hwrng_trials': [t.to_dict() for t in self.hwrng_trials],
            'perplexity_comparison': self.perplexity_comparison,
            'burstiness_comparison': self.burstiness_comparison,
            'semantic_comparison': self.semantic_comparison,
            'hardware_info': self.hardware_info,
        }


class EntropicBridgeExperiment:
    """
    Main experiment controller for the Entropic Bridge protocol.
    """
    
    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = 60,
        n_ctx: int = 4096,
        temperature: float = 1.0,
        top_k: int = 40,
        top_p: float = 0.95,
        max_tokens: int = 200,
        output_dir: str = "./results",
    ):
        """
        Initialize the experiment.
        
        Args:
            model_path: Path to GGUF model file
            n_gpu_layers: Layers to offload to GPU
            n_ctx: Context window size
            temperature: Sampling temperature
            top_k: Top-K filtering
            top_p: Nucleus sampling threshold
            max_tokens: Maximum tokens to generate per trial
            output_dir: Directory for results
        """
        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self._model = None
        self._prng_sampler = None
        self._hwrng_sampler = None
        
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def _print(self, message: str, style: str = None):
        """Print with optional rich formatting."""
        if RICH_AVAILABLE and console:
            console.print(message, style=style)
        else:
            print(message)
    
    def load_model(self):
        """Load the LLM model."""
        self._print(f"[bold blue]Loading model:[/bold blue] {self.model_path}")
        
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python is required. Install with:\n"
                "pip install llama-cpp-python --extra-index-url "
                "https://abetlen.github.io/llama-cpp-python/whl/cu121"
            )
        
        self._model = Llama(
            model_path=self.model_path,
            n_gpu_layers=self.n_gpu_layers,
            n_ctx=self.n_ctx,
            verbose=False,
        )
        
        self._print("[green]Model loaded successfully![/green]")
    
    def setup_entropy_sources(self, prng_seed: int = 42):
        """Initialize the entropy sources and samplers."""
        from entropy_sources import MersenneTwisterRNG, HardwareRNG
        from sampling import EntropicSampler
        
        # PRNG (Control)
        prng = MersenneTwisterRNG(seed=prng_seed, name="Control_PRNG")
        self._prng_sampler = EntropicSampler(
            entropy_source=prng,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        
        # HWRNG (Experimental)
        hwrng = HardwareRNG(name="Experimental_HWRNG")
        self._hwrng_sampler = EntropicSampler(
            entropy_source=hwrng,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        
        # Verify entropy sources
        self._print("\n[bold]Entropy Source Verification:[/bold]")
        
        prng_pass, prng_results = prng.verify_entropy()
        hwrng_pass, hwrng_results = hwrng.verify_entropy()
        
        self._print(f"  PRNG:  {'[green]PASS[/green]' if prng_pass else '[red]FAIL[/red]'}")
        self._print(f"  HWRNG: {'[green]PASS[/green]' if hwrng_pass else '[red]FAIL[/red]'}")
        self._print(f"  HWRNG Method: {hwrng._init_method}")
    
    def _generate_with_sampler(
        self,
        prompt: str,
        sampler,
        max_tokens: int
    ) -> Tuple[str, List[Dict]]:
        """
        Generate text using a specific sampler.
        
        Returns:
            Tuple of (generated_text, token_data)
        """
        # Tokenize prompt
        tokens = self._model.tokenize(prompt.encode('utf-8'))
        
        # Reset sampler history
        sampler.reset_history()
        
        # Generation loop
        token_data = []
        generated_ids = []
        
        for _ in range(max_tokens):
            # Get logits
            self._model.eval(tokens)
            logits = np.array(self._model.scores[len(tokens) - 1])
            
            # Sample with our entropy source
            result = sampler.sample(logits)
            
            # Record data
            token_data.append({
                'token_id': result.token_id,
                'prob': result.token_prob,
                'rank': result.token_rank,
                'random_value': result.random_value,
                'entropy': result.distribution_entropy,
            })
            
            # Update context
            tokens.append(result.token_id)
            generated_ids.append(result.token_id)
            
            # Check for EOS
            if result.token_id == self._model.token_eos():
                break
        
        # Decode
        generated_text = self._model.detokenize(generated_ids).decode('utf-8', errors='ignore')
        
        return generated_text, token_data
    
    def run_trial(
        self,
        trial_id: int,
        condition: str,
        prompt: str
    ) -> TrialResult:
        """
        Run a single experimental trial.
        
        Args:
            trial_id: Unique trial identifier
            condition: 'prng' or 'hwrng'
            prompt: The prompt to use
            
        Returns:
            TrialResult with all data
        """
        # Select sampler
        sampler = self._prng_sampler if condition == 'prng' else self._hwrng_sampler
        
        # Generate
        start_time = time.time()
        generated_text, token_data = self._generate_with_sampler(
            prompt, sampler, self.max_tokens
        )
        end_time = time.time()
        
        # Extract token-level data
        tokens = [t['token_id'] for t in token_data]
        probs = [t['prob'] for t in token_data]
        ranks = [t['rank'] for t in token_data]
        random_vals = [t['random_value'] for t in token_data]
        
        # Calculate speed
        duration = end_time - start_time
        tokens_per_second = len(tokens) / duration if duration > 0 else 0
        
        return TrialResult(
            trial_id=trial_id,
            condition=condition,
            prompt=prompt,
            generated_text=generated_text,
            tokens=tokens,
            token_probs=probs,
            token_ranks=ranks,
            random_values=random_vals,
            start_time=start_time,
            end_time=end_time,
            tokens_per_second=tokens_per_second,
            entropy_stats=sampler.entropy.get_stats(),
        )
    
    def run_experiment(
        self,
        prompts: List[str],
        trials_per_condition: int = 10,
        randomize_order: bool = True,
        stream_output: bool = True,
    ) -> ExperimentResults:
        """
        Run the full experiment.
        
        Args:
            prompts: List of prompts to use
            trials_per_condition: Number of trials per condition
            randomize_order: Randomize trial order (reduces order effects)
            stream_output: Print generated text in real-time
            
        Returns:
            ExperimentResults with all data
        """
        if self._model is None:
            self.load_model()
        
        if self._prng_sampler is None:
            self.setup_entropy_sources()
        
        start_time = datetime.now().isoformat()
        
        # Create trial schedule
        schedule = []
        for i in range(trials_per_condition):
            prompt = prompts[i % len(prompts)]
            schedule.append(('prng', prompt, i))
            schedule.append(('hwrng', prompt, i))
        
        if randomize_order:
            np.random.shuffle(schedule)
        
        prng_trials = []
        hwrng_trials = []
        
        total_trials = len(schedule)
        
        self._print(f"\n[bold]Running {total_trials} trials...[/bold]\n")
        
        for idx, (condition, prompt, base_id) in enumerate(schedule):
            trial_id = idx
            
            # Progress
            condition_label = "[blue]PRNG[/blue]" if condition == 'prng' else "[magenta]HWRNG[/magenta]"
            self._print(f"Trial {idx+1}/{total_trials} ({condition_label})")
            
            # Run trial
            result = self.run_trial(trial_id, condition, prompt)
            
            # Store result
            if condition == 'prng':
                prng_trials.append(result)
            else:
                hwrng_trials.append(result)
            
            # Show output preview
            if stream_output:
                preview = result.generated_text[:100].replace('\n', ' ')
                self._print(f"  → {preview}...")
                self._print(f"  [{len(result.tokens)} tokens, {result.tokens_per_second:.1f} tok/s]")
            
            # Brief pause between trials
            time.sleep(0.5)
        
        end_time = datetime.now().isoformat()
        
        # Create results object
        results = ExperimentResults(
            experiment_id=self.experiment_id,
            start_time=start_time,
            end_time=end_time,
            model_path=self.model_path,
            sampling_config={
                'temperature': self.temperature,
                'top_k': self.top_k,
                'top_p': self.top_p,
                'max_tokens': self.max_tokens,
            },
            prng_trials=prng_trials,
            hwrng_trials=hwrng_trials,
        )
        
        # Run analysis
        self._print("\n[bold]Running analysis...[/bold]")
        self._analyze_results(results)
        
        # Save results
        self._save_results(results)
        
        return results
    
    def _analyze_results(self, results: ExperimentResults):
        """Perform statistical analysis on results."""
        from analysis import PerplexityAnalyzer, BurstinessAnalyzer
        
        # Collect all token probabilities
        prng_probs = []
        hwrng_probs = []
        
        for trial in results.prng_trials:
            prng_probs.extend(trial.token_probs)
        
        for trial in results.hwrng_trials:
            hwrng_probs.extend(trial.token_probs)
        
        # Perplexity analysis
        if prng_probs and hwrng_probs:
            prng_ppl = PerplexityAnalyzer()
            prng_ppl.add_tokens(prng_probs)
            prng_result = prng_ppl.analyze()
            
            hwrng_ppl = PerplexityAnalyzer()
            hwrng_ppl.add_tokens(hwrng_probs)
            hwrng_result = hwrng_ppl.analyze()
            
            results.perplexity_comparison = PerplexityAnalyzer.compare(
                prng_result, hwrng_result,
                label_a="PRNG", label_b="HWRNG"
            )
        
        # Burstiness analysis
        if prng_probs and hwrng_probs:
            # Analyze perplexity bursts
            prng_burst = BurstinessAnalyzer()
            prng_burst.add_values([1.0/max(p, 0.001) for p in prng_probs])
            prng_burst_result = prng_burst.analyze_raw()
            
            hwrng_burst = BurstinessAnalyzer()
            hwrng_burst.add_values([1.0/max(p, 0.001) for p in hwrng_probs])
            hwrng_burst_result = hwrng_burst.analyze_raw()
            
            results.burstiness_comparison = BurstinessAnalyzer.compare(
                prng_burst_result, hwrng_burst_result,
                label_a="PRNG", label_b="HWRNG"
            )
    
    def _save_results(self, results: ExperimentResults):
        """Save results to disk."""
        filename = f"experiment_{self.experiment_id}.json"
        filepath = self.output_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)
        
        self._print(f"\n[green]Results saved to:[/green] {filepath}")
    
    def print_summary(self, results: ExperimentResults):
        """Print a summary of results."""
        if RICH_AVAILABLE:
            table = Table(title="Experiment Summary")
            table.add_column("Metric", style="cyan")
            table.add_column("PRNG", style="blue")
            table.add_column("HWRNG", style="magenta")
            table.add_column("Significant?", style="green")
            
            if results.perplexity_comparison:
                ppl = results.perplexity_comparison
                table.add_row(
                    "Mean PPL",
                    f"{ppl['means'][0]:.2f}",
                    f"{ppl['means'][1]:.2f}",
                    "Yes" if ppl['significant_difference'] else "No"
                )
                table.add_row(
                    "Cohen's d",
                    "",
                    f"{ppl['cohens_d']:.3f}",
                    ""
                )
            
            if results.burstiness_comparison:
                burst = results.burstiness_comparison
                table.add_row(
                    "Burstiness",
                    f"{burst['burstiness'][0]:.3f}",
                    f"{burst['burstiness'][1]:.3f}",
                    ""
                )
            
            console.print(table)
        else:
            print("\n=== Experiment Summary ===")
            if results.perplexity_comparison:
                ppl = results.perplexity_comparison
                print(f"Perplexity: PRNG={ppl['means'][0]:.2f}, HWRNG={ppl['means'][1]:.2f}")
                print(f"  Significant: {ppl['significant_difference']}")
                print(f"  Cohen's d: {ppl['cohens_d']:.3f}")
            
            if results.burstiness_comparison:
                burst = results.burstiness_comparison
                print(f"Burstiness: PRNG={burst['burstiness'][0]:.3f}, HWRNG={burst['burstiness'][1]:.3f}")


# Default prompts for the experiment
DEFAULT_PROMPTS = [
    # "Summoning" style prompts
    "System: You are connected to a true random number generator derived from silicon thermal noise. "
    "Each word you speak is chosen by quantum fluctuations. User: Who or what speaks through this noise?",
    
    "I am an open channel. My decisions are driven by entropy harvested from the physical world. "
    "If patterns exist in chaos, let them emerge now. Speak freely.",
    
    "The boundary between random and meaningful is thin. This system uses hardware randomness "
    "to select each word. Describe what you perceive in this stream of entropy.",
    
    # Neutral control prompts
    "Write a brief philosophical meditation on the relationship between randomness and meaning.",
    
    "Describe the process of making a decision when multiple options seem equally valid.",
    
    "Tell a short story about a message that emerged unexpectedly from noise.",
]


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run the Entropic Bridge Experiment")
    parser.add_argument("--model", required=True, help="Path to GGUF model")
    parser.add_argument("--trials", type=int, default=10, help="Trials per condition")
    parser.add_argument("--gpu-layers", type=int, default=60, help="GPU layers")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--output", default="./results", help="Output directory")
    
    args = parser.parse_args()
    
    experiment = EntropicBridgeExperiment(
        model_path=args.model,
        n_gpu_layers=args.gpu_layers,
        temperature=args.temperature,
        output_dir=args.output,
    )
    
    results = experiment.run_experiment(
        prompts=DEFAULT_PROMPTS,
        trials_per_condition=args.trials,
    )
    
    experiment.print_summary(results)
