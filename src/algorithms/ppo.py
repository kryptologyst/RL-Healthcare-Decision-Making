"""Proximal Policy Optimization (PPO) for healthcare decision making."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Union

from ..utils.config import ModelConfig, TrainingConfig
from ..utils.utils import get_device


class HealthcareActorCritic(nn.Module):
    """Actor-Critic network for healthcare decision making.
    
    This network combines a policy (actor) and value function (critic)
    for PPO training. The actor outputs action probabilities while the
    critic estimates state values.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: ModelConfig,
    ) -> None:
        """Initialize Actor-Critic network.
        
        Args:
            state_dim: Dimension of state space.
            action_dim: Dimension of action space.
            config: Model configuration.
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        
        # Shared feature extractor
        self.feature_extractor = self._build_feature_extractor(state_dim)
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(config.hidden_sizes[-1], config.hidden_sizes[-1]),
            nn.ReLU(),
            nn.Linear(config.hidden_sizes[-1], action_dim),
        )
        
        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(config.hidden_sizes[-1], config.hidden_sizes[-1]),
            nn.ReLU(),
            nn.Linear(config.hidden_sizes[-1], 1),
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _build_feature_extractor(self, input_dim: int) -> nn.Module:
        """Build shared feature extractor.
        
        Args:
            input_dim: Input dimension.
            
        Returns:
            Feature extractor module.
        """
        layers = []
        current_dim = input_dim
        
        for hidden_dim in self.config.hidden_sizes:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if self.config.dropout_rate > 0:
                layers.append(nn.Dropout(self.config.dropout_rate))
            current_dim = hidden_dim
        
        return nn.Sequential(*layers)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the network.
        
        Args:
            state: Input state tensor.
            
        Returns:
            Tuple of (action_probs, state_value).
        """
        features = self.feature_extractor(state)
        action_logits = self.actor(features)
        # Add stability to softmax
        action_logits = torch.clamp(action_logits, min=-10, max=10)
        action_probs = torch.softmax(action_logits, dim=-1)
        state_value = self.critic(features)
        
        return action_probs, state_value
    
    def get_action(
        self, 
        state: torch.Tensor, 
        deterministic: bool = False
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """Get action from policy.
        
        Args:
            state: Input state tensor.
            deterministic: Whether to use deterministic policy.
            
        Returns:
            Tuple of (action, log_prob, state_value).
        """
        action_probs, state_value = self.forward(state)
        
        if deterministic:
            action = action_probs.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
        
        log_prob = torch.log(action_probs[0, action] + 1e-8)
        
        return action.item(), log_prob, state_value.squeeze()
    
    def evaluate_actions(
        self, 
        state: torch.Tensor, 
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate actions for PPO loss computation.
        
        Args:
            state: Input state tensor.
            action: Action tensor.
            
        Returns:
            Tuple of (log_prob, state_value, entropy).
        """
        action_probs, state_value = self.forward(state)
        
        dist = torch.distributions.Categorical(action_probs)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return log_prob, state_value.squeeze(), entropy
    
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Use smaller initialization to prevent NaN
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)


class PPOBuffer:
    """Buffer for storing PPO rollout data."""
    
    def __init__(
        self,
        buffer_size: int,
        state_dim: int,
        device: torch.device,
    ) -> None:
        """Initialize PPO buffer.
        
        Args:
            buffer_size: Buffer size.
            state_dim: State dimension.
            device: PyTorch device.
        """
        self.buffer_size = buffer_size
        self.device = device
        self.ptr = 0
        self.size = 0
        
        # Pre-allocate tensors
        self.states = torch.zeros((buffer_size, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((buffer_size,), dtype=torch.long, device=device)
        self.rewards = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.values = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.log_probs = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.advantages = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.returns = torch.zeros((buffer_size,), dtype=torch.float32, device=device)
        self.dones = torch.zeros((buffer_size,), dtype=torch.bool, device=device)
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        """Add experience to buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            value: State value.
            log_prob: Log probability of action.
            done: Whether episode is done.
        """
        self.states[self.ptr] = torch.from_numpy(state).to(self.device)
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.buffer_size
        self.size = min(self.size + 1, self.buffer_size)
    
    def compute_advantages_and_returns(
        self,
        gamma: float,
        lam: float,
        next_value: float,
    ) -> None:
        """Compute advantages and returns using GAE.
        
        Args:
            gamma: Discount factor.
            lam: GAE lambda parameter.
            next_value: Value of next state.
        """
        advantages = torch.zeros_like(self.rewards)
        last_advantage = 0
        
        # Compute advantages using GAE
        for t in reversed(range(self.size)):
            if t == self.size - 1:
                next_non_terminal = 1.0 - self.dones[t].float()
                next_value = next_value
            else:
                next_non_terminal = 1.0 - self.dones[t].float()
                next_value = self.values[t + 1]
            
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            advantages[t] = last_advantage = delta + gamma * lam * next_non_terminal * last_advantage
        
        self.advantages = advantages
        self.returns = advantages + self.values
    
    def get_batch(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Get batch of data.
        
        Args:
            batch_size: Batch size.
            
        Returns:
            Tuple of batched tensors.
        """
        indices = torch.randperm(self.size, device=self.device)[:batch_size]
        
        return (
            self.states[indices],
            self.actions[indices],
            self.log_probs[indices],
            self.advantages[indices],
            self.returns[indices],
        )
    
    def clear(self) -> None:
        """Clear buffer."""
        self.ptr = 0
        self.size = 0


class HealthcarePPOAgent:
    """PPO agent for healthcare decision making.
    
    This agent uses Proximal Policy Optimization to learn safe and effective
    treatment policies while maintaining constraint satisfaction.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        model_config: ModelConfig,
        training_config: TrainingConfig,
    ) -> None:
        """Initialize PPO agent.
        
        Args:
            state_dim: State space dimension.
            action_dim: Action space dimension.
            model_config: Model configuration.
            training_config: Training configuration.
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.training_config = training_config
        
        # Device setup
        self.device = get_device()
        if model_config.device != "auto":
            self.device = torch.device(model_config.device)
        
        # Network
        self.actor_critic = HealthcareActorCritic(state_dim, action_dim, model_config).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(),
            lr=training_config.learning_rate,
        )
        
        # Buffer
        self.buffer = PPOBuffer(
            buffer_size=training_config.buffer_size,
            state_dim=state_dim,
            device=self.device,
        )
        
        # PPO parameters
        self.gamma = training_config.gamma
        self.clip_ratio = 0.2
        self.value_loss_coef = 0.5
        self.entropy_coef = 0.01
        self.max_grad_norm = 0.5
        
        # Training state
        self.training_step = 0
        self.episode_rewards = []
        self.episode_costs = []
    
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, float, float]:
        """Select action using current policy.
        
        Args:
            state: Current state.
            deterministic: Whether to use deterministic policy.
            
        Returns:
            Tuple of (action, log_prob, value).
        """
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            action, log_prob, value = self.actor_critic.get_action(state_tensor, deterministic)
            
            return action, log_prob.item(), value.item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        """Store transition in buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            value: State value.
            log_prob: Log probability of action.
            done: Whether episode is done.
        """
        self.buffer.add(state, action, reward, value, log_prob, done)
    
    def update(self, next_value: float = 0.0) -> Dict[str, float]:
        """Update the policy using PPO.
        
        Args:
            next_value: Value of next state.
            
        Returns:
            Dictionary of training metrics.
        """
        if self.buffer.size == 0:
            return {}
        
        # Compute advantages and returns
        self.buffer.compute_advantages_and_returns(
            gamma=self.gamma,
            lam=0.95,  # GAE lambda
            next_value=next_value,
        )
        
        # Normalize advantages
        advantages = self.buffer.advantages[:self.buffer.size]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages[:self.buffer.size] = advantages
        
        # PPO update
        policy_losses = []
        value_losses = []
        entropy_losses = []
        
        for _ in range(4):  # PPO epochs
            batch_size = min(64, self.buffer.size)
            states, actions, old_log_probs, advantages, returns = self.buffer.get_batch(batch_size)
            
            # Forward pass
            log_probs, values, entropy = self.actor_critic.evaluate_actions(states, actions)
            
            # Compute policy loss
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Compute value loss
            value_loss = nn.MSELoss()(values, returns)
            
            # Compute entropy loss
            entropy_loss = -entropy.mean()
            
            # Total loss
            total_loss = (
                policy_loss + 
                self.value_loss_coef * value_loss + 
                self.entropy_coef * entropy_loss
            )
            
            # Optimize
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropy_losses.append(entropy_loss.item())
        
        # Clear buffer
        self.buffer.clear()
        
        self.training_step += 1
        
        return {
            "policy_loss": np.mean(policy_losses),
            "value_loss": np.mean(value_losses),
            "entropy_loss": np.mean(entropy_losses),
            "total_loss": np.mean(policy_losses) + self.value_loss_coef * np.mean(value_losses) + self.entropy_coef * np.mean(entropy_losses),
        }
    
    def save(self, filepath: str) -> None:
        """Save agent state.
        
        Args:
            filepath: Path to save file.
        """
        torch.save({
            "actor_critic_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "training_step": self.training_step,
        }, filepath)
    
    def load(self, filepath: str) -> None:
        """Load agent state.
        
        Args:
            filepath: Path to load file.
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint["actor_critic_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.training_step = checkpoint["training_step"]
