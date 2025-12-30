"""
Semantic Drift Analysis
=======================

Measures how the meaning of generated text evolves over time.

Using sentence embeddings, we track:
1. Distance from initial prompt
2. Rate of semantic change
3. Trajectory patterns (linear, circular, chaotic)

For the Entropic Bridge experiment, we hypothesize that HWRNG
may produce different semantic trajectories - potentially steering
the conversation in unexpected directions (if the "non-local
influence" hypothesis has any merit).
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class SemanticDriftResult:
    """Results from semantic drift analysis."""
    
    # Distance from prompt over time
    distances_from_prompt: List[float]
    
    # Step-by-step distances (semantic velocity)
    step_distances: List[float]
    
    # Summary statistics
    final_distance: float
    mean_distance: float
    max_distance: float
    
    # Drift rate (average semantic velocity)
    mean_drift_rate: float
    drift_rate_variance: float
    
    # Trajectory characteristics
    trajectory_linearity: float  # How straight is the path?
    trajectory_return: float  # Did it circle back?
    
    # Embeddings (for visualization)
    embeddings: Optional[np.ndarray] = None
    
    def to_dict(self) -> dict:
        return {
            'final_distance': self.final_distance,
            'mean_distance': self.mean_distance,
            'max_distance': self.max_distance,
            'mean_drift_rate': self.mean_drift_rate,
            'drift_rate_variance': self.drift_rate_variance,
            'trajectory_linearity': self.trajectory_linearity,
            'trajectory_return': self.trajectory_return,
            'num_segments': len(self.distances_from_prompt),
        }


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate cosine distance between two vectors.
    
    Distance = 1 - similarity
    
    Args:
        a: First vector
        b: Second vector
        
    Returns:
        Cosine distance (0 = identical, 2 = opposite)
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 1.0
    
    similarity = np.dot(a, b) / (norm_a * norm_b)
    return 1.0 - similarity


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    return 1.0 - cosine_distance(a, b)


class SemanticDriftAnalyzer:
    """
    Analyzes semantic trajectory of generated text.
    
    Uses sentence embeddings to track meaning over time.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize with an embedding model.
        
        Args:
            model_name: Sentence-transformers model name
        """
        self.model_name = model_name
        self._model = None  # Lazy loading
        
        self._prompt_embedding: Optional[np.ndarray] = None
        self._segment_embeddings: List[np.ndarray] = []
        self._segments: List[str] = []
    
    def _load_model(self):
        """Lazy load the embedding model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers required. "
                    "Install with: pip install sentence-transformers"
                )
    
    def _embed(self, text: str) -> np.ndarray:
        """Get embedding for a text segment."""
        self._load_model()
        return self._model.encode(text, convert_to_numpy=True)
    
    def set_prompt(self, prompt: str):
        """
        Set the initial prompt as the reference point.
        
        Args:
            prompt: The initial prompt/question
        """
        self._prompt_embedding = self._embed(prompt)
        self._segments = []
        self._segment_embeddings = []
    
    def add_segment(self, text: str):
        """
        Add a generated text segment (e.g., a sentence).
        
        Args:
            text: Generated text segment
        """
        if not text.strip():
            return
        
        embedding = self._embed(text)
        self._segments.append(text)
        self._segment_embeddings.append(embedding)
    
    def add_segments(self, texts: List[str]):
        """Add multiple segments at once."""
        for text in texts:
            self.add_segment(text)
    
    def segment_text(self, text: str, by: str = "sentence") -> List[str]:
        """
        Split text into segments for analysis.
        
        Args:
            text: Full generated text
            by: Segmentation method ('sentence', 'paragraph', 'fixed')
            
        Returns:
            List of text segments
        """
        if by == "sentence":
            # Simple sentence splitting
            import re
            sentences = re.split(r'(?<=[.!?])\s+', text)
            return [s.strip() for s in sentences if s.strip()]
        
        elif by == "paragraph":
            paragraphs = text.split('\n\n')
            return [p.strip() for p in paragraphs if p.strip()]
        
        elif by == "fixed":
            # Fixed-length chunks (by words)
            words = text.split()
            chunk_size = 20
            chunks = []
            for i in range(0, len(words), chunk_size):
                chunk = ' '.join(words[i:i+chunk_size])
                if chunk:
                    chunks.append(chunk)
            return chunks
        
        else:
            return [text]
    
    def analyze(self) -> SemanticDriftResult:
        """
        Perform comprehensive semantic drift analysis.
        
        Returns:
            SemanticDriftResult with all metrics
        """
        if self._prompt_embedding is None:
            raise ValueError("Prompt not set. Call set_prompt() first.")
        
        if len(self._segment_embeddings) < 1:
            raise ValueError("No segments to analyze. Call add_segment() first.")
        
        embeddings = np.array(self._segment_embeddings)
        
        # Distances from prompt
        distances_from_prompt = [
            cosine_distance(self._prompt_embedding, emb)
            for emb in embeddings
        ]
        
        # Step-by-step distances (semantic velocity)
        step_distances = []
        if len(embeddings) > 1:
            for i in range(1, len(embeddings)):
                dist = cosine_distance(embeddings[i-1], embeddings[i])
                step_distances.append(dist)
        
        # Summary statistics
        final_distance = distances_from_prompt[-1]
        mean_distance = np.mean(distances_from_prompt)
        max_distance = np.max(distances_from_prompt)
        
        # Drift rate
        mean_drift_rate = np.mean(step_distances) if step_distances else 0.0
        drift_rate_variance = np.var(step_distances) if step_distances else 0.0
        
        # Trajectory characteristics
        trajectory_linearity = self._calculate_linearity(embeddings)
        trajectory_return = self._calculate_return(embeddings)
        
        return SemanticDriftResult(
            distances_from_prompt=distances_from_prompt,
            step_distances=step_distances,
            final_distance=final_distance,
            mean_distance=mean_distance,
            max_distance=max_distance,
            mean_drift_rate=mean_drift_rate,
            drift_rate_variance=drift_rate_variance,
            trajectory_linearity=trajectory_linearity,
            trajectory_return=trajectory_return,
            embeddings=embeddings,
        )
    
    def _calculate_linearity(self, embeddings: np.ndarray) -> float:
        """
        Calculate how "straight" the semantic trajectory is.
        
        A perfectly linear trajectory goes from A to B without
        deviating. A chaotic trajectory wanders.
        
        Returns:
            Linearity score (0 = chaotic, 1 = perfectly linear)
        """
        if len(embeddings) < 3:
            return 1.0
        
        # Total path length (sum of all steps)
        total_path = sum(
            cosine_distance(embeddings[i], embeddings[i+1])
            for i in range(len(embeddings) - 1)
        )
        
        # Direct distance (start to end)
        direct_distance = cosine_distance(embeddings[0], embeddings[-1])
        
        if total_path == 0:
            return 1.0
        
        # Ratio of direct to total path length
        linearity = direct_distance / total_path
        
        return float(np.clip(linearity, 0, 1))
    
    def _calculate_return(self, embeddings: np.ndarray) -> float:
        """
        Calculate how much the trajectory returns toward the start.
        
        Returns:
            Return score (0 = no return, 1 = full circle)
        """
        if len(embeddings) < 3:
            return 0.0
        
        # Distance from start to end
        start_to_end = cosine_distance(embeddings[0], embeddings[-1])
        
        # Maximum distance reached
        max_distance = max(
            cosine_distance(embeddings[0], emb)
            for emb in embeddings
        )
        
        if max_distance == 0:
            return 0.0
        
        # How much of the max distance was "returned"
        returned = 1.0 - (start_to_end / max_distance)
        
        return float(np.clip(returned, 0, 1))
    
    def reset(self):
        """Clear all data."""
        self._prompt_embedding = None
        self._segment_embeddings = []
        self._segments = []
    
    @staticmethod
    def compare(
        result_a: SemanticDriftResult,
        result_b: SemanticDriftResult,
        label_a: str = "A",
        label_b: str = "B"
    ) -> Dict:
        """
        Compare two semantic drift results.
        
        Args:
            result_a: First result (e.g., PRNG)
            result_b: Second result (e.g., HWRNG)
            
        Returns:
            Comparison dictionary
        """
        from scipy import stats
        
        # Compare distance distributions
        if result_a.distances_from_prompt and result_b.distances_from_prompt:
            u_stat, u_pvalue = stats.mannwhitneyu(
                result_a.distances_from_prompt,
                result_b.distances_from_prompt,
                alternative='two-sided'
            )
        else:
            u_stat, u_pvalue = 0, 1.0
        
        # Compare drift rates
        if result_a.step_distances and result_b.step_distances:
            drift_u, drift_p = stats.mannwhitneyu(
                result_a.step_distances,
                result_b.step_distances,
                alternative='two-sided'
            )
        else:
            drift_u, drift_p = 0, 1.0
        
        return {
            'labels': (label_a, label_b),
            'final_distances': (result_a.final_distance, result_b.final_distance),
            'mean_distances': (result_a.mean_distance, result_b.mean_distance),
            'mean_drift_rates': (result_a.mean_drift_rate, result_b.mean_drift_rate),
            'trajectory_linearities': (result_a.trajectory_linearity, result_b.trajectory_linearity),
            'distance_mann_whitney_p': float(u_pvalue),
            'drift_rate_mann_whitney_p': float(drift_p),
            'more_exploratory': label_b if result_b.mean_distance > result_a.mean_distance else label_a,
        }
    
    def visualize_trajectory(
        self,
        result: SemanticDriftResult,
        method: str = "pca",
        save_path: Optional[str] = None
    ):
        """
        Visualize the semantic trajectory in 2D.
        
        Args:
            result: SemanticDriftResult with embeddings
            method: Dimensionality reduction method ('pca', 'tsne', 'umap')
            save_path: Optional path to save the plot
        """
        if result.embeddings is None:
            raise ValueError("No embeddings available for visualization")
        
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib required for visualization")
            return
        
        embeddings = result.embeddings
        
        # Include prompt embedding
        if self._prompt_embedding is not None:
            all_embeddings = np.vstack([
                self._prompt_embedding.reshape(1, -1),
                embeddings
            ])
        else:
            all_embeddings = embeddings
        
        # Reduce to 2D
        if method == "pca":
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2)
        elif method == "tsne":
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, random_state=42)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        coords = reducer.fit_transform(all_embeddings)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot trajectory
        ax.plot(coords[:, 0], coords[:, 1], 'b-', alpha=0.5, linewidth=1)
        
        # Plot points
        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=range(len(coords)),
            cmap='viridis',
            s=50,
            zorder=5
        )
        
        # Mark prompt
        ax.scatter(coords[0, 0], coords[0, 1], 
                  c='green', s=200, marker='*', 
                  label='Prompt', zorder=10)
        
        # Mark end
        ax.scatter(coords[-1, 0], coords[-1, 1],
                  c='red', s=150, marker='s',
                  label='Final', zorder=10)
        
        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        ax.set_title('Semantic Trajectory')
        ax.legend()
        
        plt.colorbar(scatter, label='Step Number')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


if __name__ == "__main__":
    print("Testing Semantic Drift Analyzer...")
    print("(Requires sentence-transformers to be installed)")
    
    try:
        analyzer = SemanticDriftAnalyzer()
        
        # Test prompt
        prompt = "What is the nature of consciousness?"
        analyzer.set_prompt(prompt)
        
        # Simulated responses (gradually drifting)
        responses = [
            "Consciousness is a fascinating philosophical problem.",
            "Many theories attempt to explain subjective experience.",
            "The brain processes information in complex ways.",
            "Neural networks can simulate some cognitive functions.",
            "Artificial intelligence raises questions about machine consciousness.",
            "Perhaps the weather will be nice tomorrow.",  # Drift!
            "I enjoy walking in the park on sunny days.",
        ]
        
        for resp in responses:
            analyzer.add_segment(resp)
        
        result = analyzer.analyze()
        
        print(f"\nPrompt: '{prompt}'")
        print(f"\nSemantic Drift Analysis:")
        print(f"  Final distance from prompt: {result.final_distance:.3f}")
        print(f"  Mean distance: {result.mean_distance:.3f}")
        print(f"  Max distance: {result.max_distance:.3f}")
        print(f"  Mean drift rate: {result.mean_drift_rate:.3f}")
        print(f"  Trajectory linearity: {result.trajectory_linearity:.3f}")
        print(f"  Trajectory return: {result.trajectory_return:.3f}")
        
        print(f"\nDistance from prompt over time:")
        for i, dist in enumerate(result.distances_from_prompt):
            print(f"  {i+1}: {dist:.3f} - '{responses[i][:40]}...'")
        
    except ImportError as e:
        print(f"Skipping test: {e}")
        print("Install sentence-transformers to enable semantic analysis")
