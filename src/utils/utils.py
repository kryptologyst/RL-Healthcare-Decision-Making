"""Utility functions for RL Healthcare project."""

import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import gymnasium as gym


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA -> MPS -> CPU).
    
    Returns:
        PyTorch device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def set_env_seed(env: gym.Env, seed: int) -> None:
    """Set seed for gymnasium environment.
    
    Args:
        env: Gymnasium environment.
        seed: Random seed value.
    """
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)


def compute_confidence_interval(
    data: np.ndarray, confidence: float = 0.95
) -> Tuple[float, float, float]:
    """Compute confidence interval for data.
    
    Args:
        data: Array of values.
        confidence: Confidence level (default: 0.95).
        
    Returns:
        Tuple of (mean, lower_bound, upper_bound).
    """
    mean = np.mean(data)
    std = np.std(data)
    n = len(data)
    
    # Use t-distribution for small samples
    if n < 30:
        try:
            from scipy import stats
            t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
            margin = t_val * std / np.sqrt(n)
        except ImportError:
            # Fallback to normal approximation
            z_val = 1.96 if confidence == 0.95 else 2.576  # 99% CI
            margin = z_val * std / np.sqrt(n)
    else:
        # Use normal distribution for large samples
        z_val = 1.96 if confidence == 0.95 else 2.576  # 99% CI
        margin = z_val * std / np.sqrt(n)
    
    return mean, mean - margin, mean + margin


def safe_normalize(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Safely normalize data to avoid division by zero.
    
    Args:
        data: Input data.
        eps: Small epsilon value.
        
    Returns:
        Normalized data.
    """
    data_mean = np.mean(data)
    data_std = np.std(data)
    
    if data_std < eps:
        return data - data_mean
    else:
        return (data - data_mean) / data_std


def format_time(seconds: float) -> str:
    """Format time in seconds to human readable format.
    
    Args:
        seconds: Time in seconds.
        
    Returns:
        Formatted time string.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


class EarlyStopping:
    """Early stopping utility for training."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping.
            min_delta: Minimum change to qualify as improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        
    def __call__(self, score: float) -> bool:
        """Check if training should stop.
        
        Args:
            score: Current validation score.
            
        Returns:
            True if training should stop.
        """
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        else:
            self.best_score = score
            self.counter = 0
            
        return False
