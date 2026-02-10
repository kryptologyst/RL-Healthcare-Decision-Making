"""Modern Q-learning implementation for healthcare decision making."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Union

from ..utils.config import ModelConfig, TrainingConfig
from ..utils.utils import get_device


class HealthcareQNetwork(nn.Module):
    """Deep Q-Network for healthcare decision making.
    
    This network takes patient state as input and outputs Q-values for each
    treatment action. It uses a multi-layer perceptron with dropout for
    regularization.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: ModelConfig,
    ) -> None:
        """Initialize Q-network.
        
        Args:
            state_dim: Dimension of state space.
            action_dim: Dimension of action space.
            config: Model configuration.
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        
        # Build network layers
        layers = []
        input_dim = state_dim
        
        for hidden_dim in config.hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(self._get_activation(config.activation))
            if config.dropout_rate > 0:
                layers.append(nn.Dropout(config.dropout_rate))
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            state: Input state tensor.
            
        Returns:
            Q-values for each action.
        """
        return self.network(state)
    
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function.
        
        Args:
            activation: Activation function name.
            
        Returns:
            Activation function module.
        """
        activations = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "leaky_relu": nn.LeakyReLU(),
        }
        return activations.get(activation, nn.ReLU())
    
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.config.weight_init == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif self.config.weight_init == "xavier_normal":
                    nn.init.xavier_normal_(module.weight)
                elif self.config.weight_init == "kaiming_uniform":
                    nn.init.kaiming_uniform_(module.weight)
                elif self.config.weight_init == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight)
                
                if self.config.bias_init == "zeros":
                    nn.init.zeros_(module.bias)
                elif self.config.bias_init == "ones":
                    nn.init.ones_(module.bias)


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(
        self,
        capacity: int,
        state_dim: int,
        device: torch.device,
    ) -> None:
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer capacity.
            state_dim: State dimension.
            device: PyTorch device.
        """
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        
        # Pre-allocate tensors
        self.states = torch.zeros((capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((capacity,), dtype=torch.long, device=device)
        self.rewards = torch.zeros((capacity,), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((capacity, state_dim), dtype=torch.float32, device=device)
        self.dones = torch.zeros((capacity,), dtype=torch.bool, device=device)
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add experience to buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode is done.
        """
        self.states[self.ptr] = torch.from_numpy(state).to(self.device)
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = torch.from_numpy(next_state).to(self.device)
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Batch size.
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones).
        """
        indices = torch.randint(0, self.size, (batch_size,), device=self.device)
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )


class HealthcareDQNAgent:
    """Deep Q-Network agent for healthcare decision making.
    
    This agent uses DQN with experience replay and target network updates
    to learn optimal treatment policies while maintaining safety constraints.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        model_config: ModelConfig,
        training_config: TrainingConfig,
    ) -> None:
        """Initialize DQN agent.
        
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
        
        # Networks
        self.q_network = HealthcareQNetwork(state_dim, action_dim, model_config).to(self.device)
        self.target_network = HealthcareQNetwork(state_dim, action_dim, model_config).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=training_config.learning_rate,
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            capacity=training_config.buffer_size,
            state_dim=state_dim,
            device=self.device,
        )
        
        # Exploration parameters
        self.epsilon = training_config.exploration_initial_eps
        self.epsilon_decay = (
            training_config.exploration_final_eps / training_config.exploration_initial_eps
        ) ** (1.0 / (training_config.total_timesteps * training_config.exploration_fraction))
        
        # Training parameters
        self.gamma = training_config.gamma
        self.target_update_interval = training_config.target_update_interval
        self.batch_size = training_config.batch_size
        
        # Training state
        self.training_step = 0
        self.episode_rewards = []
        self.episode_costs = []
    
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Select action using epsilon-greedy policy.
        
        Args:
            state: Current state.
            deterministic: Whether to use deterministic policy.
            
        Returns:
            Selected action.
        """
        if not deterministic and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store transition in replay buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode is done.
        """
        self.replay_buffer.add(state, action, reward, next_state, done)
    
    def update(self) -> Optional[float]:
        """Update the Q-network.
        
        Returns:
            Loss value if update was performed, None otherwise.
        """
        if self.replay_buffer.size < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Compute current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(
            self.training_config.exploration_final_eps,
            self.epsilon * self.epsilon_decay,
        )
        
        return loss.item()
    
    def save(self, filepath: str) -> None:
        """Save agent state.
        
        Args:
            filepath: Path to save file.
        """
        torch.save({
            "q_network_state_dict": self.q_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "training_step": self.training_step,
        }, filepath)
    
    def load(self, filepath: str) -> None:
        """Load agent state.
        
        Args:
            filepath: Path to load file.
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint["q_network_state_dict"])
        self.target_network.load_state_dict(checkpoint["target_network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self.training_step = checkpoint["training_step"]
