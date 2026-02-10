#!/usr/bin/env python3
"""Simple training script for RL Healthcare project."""

import argparse
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import torch
from tqdm import tqdm

from src.envs.healthcare_env import HealthcareTreatmentEnv
from src.algorithms.dqn import HealthcareDQNAgent
from src.algorithms.ppo import HealthcarePPOAgent
from src.utils.config import ExperimentConfig
from src.utils.utils import set_seed, get_device

def train_agent(algorithm="dqn", timesteps=10000, learning_rate=0.0003, seed=42):
    """Train RL agent for healthcare decision making.
    
    Args:
        algorithm: RL algorithm to use ("dqn" or "ppo")
        timesteps: Number of training timesteps
        learning_rate: Learning rate for training
        seed: Random seed for reproducibility
    """
    print(f"🏥 Training {algorithm.upper()} Agent for Healthcare Decision Making")
    print("=" * 60)
    
    # Set seed for reproducibility
    set_seed(seed)
    print(f"✓ Random seed set to {seed}")
    
    # Load configuration
    config = ExperimentConfig()
    config.training.algorithm = algorithm
    config.training.total_timesteps = timesteps
    config.training.learning_rate = learning_rate
    config.seed = seed
    
    print(f"✓ Configuration loaded")
    print(f"  - Algorithm: {algorithm.upper()}")
    print(f"  - Timesteps: {timesteps:,}")
    print(f"  - Learning rate: {learning_rate}")
    
    # Initialize environment
    env = HealthcareTreatmentEnv(config.environment)
    print(f"✓ Environment initialized: {config.environment.env_id}")
    print(f"  - State space: {env.observation_space.shape}")
    print(f"  - Action space: {env.action_space.n}")
    
    # Initialize agent
    if algorithm == "dqn":
        agent = HealthcareDQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            model_config=config.model,
            training_config=config.training,
        )
    elif algorithm == "ppo":
        agent = HealthcarePPOAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            model_config=config.model,
            training_config=config.training,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    print(f"✓ {algorithm.upper()} agent initialized")
    print(f"  - Device: {agent.device}")
    
    # Training loop
    print(f"\n🚀 Starting training...")
    episode_rewards = []
    episode_costs = []
    episode_lengths = []
    
    timestep = 0
    episode = 0
    
    with tqdm(total=timesteps, desc="Training") as pbar:
        while timestep < timesteps:
            episode += 1
            state, _ = env.reset()
            done = False
            episode_reward = 0
            episode_cost = 0
            episode_length = 0
            
            while not done and timestep < timesteps:
                if algorithm == "dqn":
                    action = agent.select_action(state)
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    
                    agent.store_transition(state, action, reward, next_state, done)
                    loss = agent.update()
                    
                    episode_reward += reward
                    episode_cost += info.get("cost", 0)
                    episode_length += 1
                    timestep += 1
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        "episode": episode,
                        "reward": f"{episode_reward:.1f}",
                        "cost": f"{episode_cost:.1f}",
                        "epsilon": f"{agent.epsilon:.3f}" if hasattr(agent, 'epsilon') else "N/A",
                    })
                    
                    state = next_state
                    
                elif algorithm == "ppo":
                    action, log_prob, value = agent.select_action(state)
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    
                    agent.store_transition(state, action, reward, value, log_prob, done)
                    
                    episode_reward += reward
                    episode_cost += info.get("cost", 0)
                    episode_length += 1
                    timestep += 1
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        "episode": episode,
                        "reward": f"{episode_reward:.1f}",
                        "cost": f"{episode_cost:.1f}",
                    })
                    
                    state = next_state
                    
                    # Update agent when episode ends
                    if done:
                        agent.update()
            
            # Store episode metrics
            episode_rewards.append(episode_reward)
            episode_costs.append(episode_cost)
            episode_lengths.append(episode_length)
            
            # Log progress every 10 episodes
            if episode % 10 == 0:
                recent_rewards = episode_rewards[-10:]
                recent_costs = episode_costs[-10:]
                print(f"\nEpisode {episode}:")
                print(f"  Mean Reward (last 10): {np.mean(recent_rewards):.2f}")
                print(f"  Mean Cost (last 10): ${np.mean(recent_costs):.1f}")
                print(f"  Mean Length (last 10): {np.mean(episode_lengths[-10:]):.1f}")
    
    # Final evaluation
    print(f"\n📊 Final Evaluation...")
    eval_rewards = []
    eval_costs = []
    success_rates = []
    
    for eval_episode in range(10):
        state, _ = env.reset()
        done = False
        eval_reward = 0
        eval_cost = 0
        
        while not done:
            if algorithm == "dqn":
                action = agent.select_action(state, deterministic=True)
            else:
                action, _, _ = agent.select_action(state, deterministic=True)
            
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            eval_reward += reward
            eval_cost += info.get("cost", 0)
        
        eval_rewards.append(eval_reward)
        eval_costs.append(eval_cost)
        
        # Calculate success rate (patient recovered)
        success_rate = 1.0 if state[1] < 0.1 else 0.0
        success_rates.append(success_rate)
    
    # Print final results
    print(f"\n🎉 Training Completed!")
    print(f"=" * 60)
    print(f"Final Results (10 evaluation episodes):")
    print(f"  Mean Reward: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"  Mean Cost: ${np.mean(eval_costs):.1f} ± ${np.std(eval_costs):.1f}")
    print(f"  Success Rate: {np.mean(success_rates):.1%}")
    print(f"  Constraint Violations: {np.mean([1.0 if c > 100 else 0.0 for c in eval_costs]):.1%}")
    
    # Save model
    os.makedirs("checkpoints", exist_ok=True)
    model_path = f"checkpoints/{algorithm}_trained_model.pth"
    agent.save(model_path)
    print(f"\n💾 Model saved to: {model_path}")
    
    return {
        "episode_rewards": episode_rewards,
        "episode_costs": episode_costs,
        "episode_lengths": episode_lengths,
        "eval_rewards": eval_rewards,
        "eval_costs": eval_costs,
        "success_rates": success_rates,
    }

def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train RL Healthcare Agent")
    parser.add_argument("--algorithm", type=str, choices=["dqn", "ppo"], default="dqn", 
                       help="RL algorithm to use")
    parser.add_argument("--timesteps", type=int, default=10000, 
                       help="Number of training timesteps")
    parser.add_argument("--learning-rate", type=float, default=0.0003, 
                       help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, 
                       help="Random seed")
    
    args = parser.parse_args()
    
    try:
        results = train_agent(
            algorithm=args.algorithm,
            timesteps=args.timesteps,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        print(f"\n✅ Training completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
