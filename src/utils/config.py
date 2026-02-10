"""Configuration management for RL Healthcare project."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml
from omegaconf import OmegaConf


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Basic training parameters
    total_timesteps: int = 100_000
    learning_rate: float = 3e-4
    batch_size: int = 64
    buffer_size: int = 1_000_000
    
    # Algorithm specific
    gamma: float = 0.99
    tau: float = 0.005
    target_update_interval: int = 1
    
    # Exploration
    exploration_fraction: float = 0.1
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.05
    
    # Evaluation
    eval_freq: int = 10_000
    n_eval_episodes: int = 10
    eval_deterministic: bool = True
    
    # Logging
    log_interval: int = 1_000
    save_freq: int = 50_000
    tensorboard_log: Optional[str] = None
    wandb_project: Optional[str] = None
    
    # Safety and constraints
    max_episode_steps: int = 1000
    cost_limit: float = 1.0
    safety_threshold: float = 0.1


@dataclass
class EnvironmentConfig:
    """Environment configuration."""
    
    # Environment parameters
    env_id: str = "HealthcareTreatment-v1"
    n_envs: int = 1
    max_episode_steps: int = 1000
    
    # State and action spaces
    state_dim: int = 11
    action_dim: int = 5
    
    # Healthcare specific
    patient_types: List[str] = field(default_factory=lambda: ["mild", "moderate", "severe"])
    treatment_options: List[str] = field(default_factory=lambda: ["medication", "therapy", "surgery", "monitoring", "discharge"])
    
    # Safety constraints
    max_cost_per_episode: float = 100.0
    min_success_rate: float = 0.8
    
    # Reward shaping
    reward_scale: float = 1.0
    cost_scale: float = 1.0


@dataclass
class ModelConfig:
    """Model configuration."""
    
    # Network architecture
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 256])
    activation: str = "relu"
    dropout_rate: float = 0.0
    
    # Device
    device: str = "auto"  # auto, cpu, cuda, mps
    
    # Initialization
    weight_init: str = "xavier_uniform"
    bias_init: str = "zeros"


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    
    # Experiment metadata
    name: str = "healthcare_rl_experiment"
    description: str = "RL for Healthcare Decision Making"
    tags: List[str] = field(default_factory=list)
    
    # Random seed
    seed: int = 42
    
    # Configurations
    training: TrainingConfig = field(default_factory=TrainingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    
    # Paths
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    data_dir: str = "./data"
    
    # Reproducibility
    deterministic: bool = True
    benchmark: bool = False


def load_config(config_path: str) -> ExperimentConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Experiment configuration.
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return OmegaConf.structured(ExperimentConfig(**config_dict))


def save_config(config: ExperimentConfig, config_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Experiment configuration.
        config_path: Path to save configuration.
    """
    config_dict = OmegaConf.to_yaml(config)
    with open(config_path, 'w') as f:
        f.write(config_dict)


def get_default_config() -> ExperimentConfig:
    """Get default configuration.
    
    Returns:
        Default experiment configuration.
    """
    return ExperimentConfig()
