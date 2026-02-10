"""Training script for RL Healthcare agents."""

import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import wandb
from tqdm import tqdm

from src.algorithms.dqn import HealthcareDQNAgent
from src.algorithms.ppo import HealthcarePPOAgent
from src.envs.healthcare_env import HealthcareTreatmentEnv
from src.utils.config import ExperimentConfig, load_config, save_config
from src.utils.utils import set_seed, set_env_seed, compute_confidence_interval, format_time


class HealthcareTrainer:
    """Trainer for healthcare RL agents."""
    
    def __init__(self, config: ExperimentConfig) -> None:
        """Initialize trainer.
        
        Args:
            config: Experiment configuration.
        """
        self.config = config
        
        # Set random seed
        set_seed(config.seed)
        
        # Create directories
        os.makedirs(config.log_dir, exist_ok=True)
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        
        # Initialize environment
        self.env = HealthcareTreatmentEnv(config.environment)
        set_env_seed(self.env, config.seed)
        
        # Initialize agent
        self.agent = self._create_agent()
        
        # Initialize logging
        self._setup_logging()
        
        # Training state
        self.episode_rewards = []
        self.episode_costs = []
        self.episode_lengths = []
        self.training_metrics = []
        
    def _create_agent(self):
        """Create RL agent based on configuration."""
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n
        
        if self.config.training.algorithm == "dqn":
            return HealthcareDQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                model_config=self.config.model,
                training_config=self.config.training,
            )
        elif self.config.training.algorithm == "ppo":
            return HealthcarePPOAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                model_config=self.config.model,
                training_config=self.config.training,
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.config.training.algorithm}")
    
    def _setup_logging(self) -> None:
        """Setup logging."""
        if self.config.training.wandb_project:
            wandb.init(
                project=self.config.training.wandb_project,
                name=self.config.name,
                config=self.config,
                tags=self.config.tags,
            )
    
    def train(self) -> Dict[str, List[float]]:
        """Train the agent.
        
        Returns:
            Dictionary of training metrics.
        """
        print(f"Starting training for {self.config.training.total_timesteps} timesteps...")
        print(f"Algorithm: {self.config.training.algorithm}")
        print(f"Environment: {self.config.environment.env_id}")
        print(f"Device: {self.agent.device}")
        print("-" * 50)
        
        start_time = time.time()
        timestep = 0
        episode = 0
        
        # Training loop
        with tqdm(total=self.config.training.total_timesteps) as pbar:
            while timestep < self.config.training.total_timesteps:
                episode += 1
                episode_reward = 0
                episode_cost = 0
                episode_length = 0
                
                # Reset environment
                state, _ = self.env.reset()
                done = False
                
                # Episode loop
                while not done and timestep < self.config.training.total_timesteps:
                    # Select action
                    if self.config.training.algorithm == "dqn":
                        action = self.agent.select_action(state)
                        
                        # Step environment
                        next_state, reward, terminated, truncated, info = self.env.step(action)
                        done = terminated or truncated
                        
                        # Store transition
                        self.agent.store_transition(state, action, reward, next_state, done)
                        
                        # Update agent
                        loss = self.agent.update()
                        
                        # Update metrics
                        episode_reward += reward
                        episode_cost += info.get("cost", 0)
                        episode_length += 1
                        timestep += 1
                        
                        # Update progress bar
                        pbar.update(1)
                        pbar.set_postfix({
                            "episode": episode,
                            "reward": f"{episode_reward:.1f}",
                            "cost": f"{episode_cost:.1f}",
                            "epsilon": f"{self.agent.epsilon:.3f}",
                        })
                        
                        state = next_state
                        
                    elif self.config.training.algorithm == "ppo":
                        # Select action
                        action, log_prob, value = self.agent.select_action(state)
                        
                        # Step environment
                        next_state, reward, terminated, truncated, info = self.env.step(action)
                        done = terminated or truncated
                        
                        # Store transition
                        self.agent.store_transition(state, action, reward, value, log_prob, done)
                        
                        # Update metrics
                        episode_reward += reward
                        episode_cost += info.get("cost", 0)
                        episode_length += 1
                        timestep += 1
                        
                        # Update progress bar
                        pbar.update(1)
                        pbar.set_postfix({
                            "episode": episode,
                            "reward": f"{episode_reward:.1f}",
                            "cost": f"{episode_cost:.1f}",
                        })
                        
                        state = next_state
                        
                        # Update agent when buffer is full or episode ends
                        if done or self.agent.buffer.size >= self.config.training.buffer_size:
                            next_value = 0.0 if done else self.agent.select_action(state)[2]
                            metrics = self.agent.update(next_value)
                            self.training_metrics.append(metrics)
                
                # Store episode metrics
                self.episode_rewards.append(episode_reward)
                self.episode_costs.append(episode_cost)
                self.episode_lengths.append(episode_length)
                
                # Logging
                if episode % 10 == 0:
                    self._log_episode_metrics(episode, timestep)
                
                # Evaluation
                if timestep % self.config.training.eval_freq == 0:
                    eval_metrics = self.evaluate()
                    self._log_eval_metrics(eval_metrics, timestep)
                
                # Save checkpoint
                if timestep % self.config.training.save_freq == 0:
                    self._save_checkpoint(timestep)
        
        # Final evaluation
        final_metrics = self.evaluate()
        self._log_eval_metrics(final_metrics, timestep, is_final=True)
        
        # Save final model
        self._save_checkpoint(timestep, is_final=True)
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {format_time(training_time)}")
        
        return {
            "episode_rewards": self.episode_rewards,
            "episode_costs": self.episode_costs,
            "episode_lengths": self.episode_lengths,
            "training_metrics": self.training_metrics,
            "final_eval_metrics": final_metrics,
        }
    
    def evaluate(self, n_episodes: Optional[int] = None) -> Dict[str, float]:
        """Evaluate the agent.
        
        Args:
            n_episodes: Number of episodes to evaluate.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        n_episodes = n_episodes or self.config.training.n_eval_episodes
        
        episode_rewards = []
        episode_costs = []
        episode_lengths = []
        success_rates = []
        constraint_violations = []
        
        for _ in range(n_episodes):
            state, _ = self.env.reset()
            done = False
            episode_reward = 0
            episode_cost = 0
            episode_length = 0
            
            while not done:
                if self.config.training.algorithm == "dqn":
                    action = self.agent.select_action(state, deterministic=True)
                elif self.config.training.algorithm == "ppo":
                    action, _, _ = self.agent.select_action(state, deterministic=True)
                
                state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_cost += info.get("cost", 0)
                episode_length += 1
            
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost)
            episode_lengths.append(episode_length)
            
            # Calculate success rate (patient recovered)
            success_rate = 1.0 if state[1] < 0.1 else 0.0  # Severity < 0.1
            success_rates.append(success_rate)
            
            # Calculate constraint violations
            constraint_violation = 1.0 if episode_cost > self.config.environment.max_cost_per_episode else 0.0
            constraint_violations.append(constraint_violation)
        
        # Compute statistics
        metrics = {
            "eval_mean_reward": np.mean(episode_rewards),
            "eval_std_reward": np.std(episode_rewards),
            "eval_mean_cost": np.mean(episode_costs),
            "eval_std_cost": np.std(episode_costs),
            "eval_mean_length": np.mean(episode_lengths),
            "eval_std_length": np.std(episode_lengths),
            "eval_success_rate": np.mean(success_rates),
            "eval_constraint_violation_rate": np.mean(constraint_violations),
        }
        
        # Add confidence intervals
        reward_mean, reward_low, reward_high = compute_confidence_interval(episode_rewards)
        metrics.update({
            "eval_reward_ci_low": reward_low,
            "eval_reward_ci_high": reward_high,
        })
        
        return metrics
    
    def _log_episode_metrics(self, episode: int, timestep: int) -> None:
        """Log episode metrics."""
        if len(self.episode_rewards) >= 10:
            recent_rewards = self.episode_rewards[-10:]
            recent_costs = self.episode_costs[-10:]
            
            metrics = {
                "episode": episode,
                "timestep": timestep,
                "mean_reward_10": np.mean(recent_rewards),
                "mean_cost_10": np.mean(recent_costs),
                "mean_length_10": np.mean(self.episode_lengths[-10:]),
            }
            
            if self.config.training.wandb_project:
                wandb.log(metrics)
            
            print(f"Episode {episode} | "
                  f"Reward: {metrics['mean_reward_10']:.1f} | "
                  f"Cost: {metrics['mean_cost_10']:.1f} | "
                  f"Length: {metrics['mean_length_10']:.1f}")
    
    def _log_eval_metrics(self, metrics: Dict[str, float], timestep: int, is_final: bool = False) -> None:
        """Log evaluation metrics."""
        prefix = "final_" if is_final else "eval_"
        
        log_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
        log_metrics["timestep"] = timestep
        
        if self.config.training.wandb_project:
            wandb.log(log_metrics)
        
        print(f"\n{'Final' if is_final else 'Evaluation'} Results:")
        print(f"  Mean Reward: {metrics['eval_mean_reward']:.2f} ± {metrics['eval_std_reward']:.2f}")
        print(f"  Mean Cost: {metrics['eval_mean_cost']:.2f} ± {metrics['eval_std_cost']:.2f}")
        print(f"  Success Rate: {metrics['eval_success_rate']:.2%}")
        print(f"  Constraint Violation Rate: {metrics['eval_constraint_violation_rate']:.2%}")
        print("-" * 50)
    
    def _save_checkpoint(self, timestep: int, is_final: bool = False) -> None:
        """Save model checkpoint."""
        suffix = "_final" if is_final else f"_step_{timestep}"
        checkpoint_path = os.path.join(
            self.config.checkpoint_dir,
            f"{self.config.name}{suffix}.pth"
        )
        
        self.agent.save(checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train RL Healthcare Agent")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--algorithm", type=str, choices=["dqn", "ppo"], default="dqn", help="RL algorithm")
    parser.add_argument("--timesteps", type=int, default=100000, help="Total training timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda, mps)")
    
    args = parser.parse_args()
    
    # Load or create config
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        config = ExperimentConfig()
    
    # Override config with command line arguments
    config.training.algorithm = args.algorithm
    config.training.total_timesteps = args.timesteps
    config.seed = args.seed
    config.model.device = args.device
    
    # Create trainer and train
    trainer = HealthcareTrainer(config)
    results = trainer.train()
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
