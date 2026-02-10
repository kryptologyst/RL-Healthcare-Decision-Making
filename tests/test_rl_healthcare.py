"""Tests for RL Healthcare project."""

import numpy as np
import pytest
import torch

from src.algorithms.dqn import HealthcareDQNAgent, HealthcareQNetwork, ReplayBuffer
from src.algorithms.ppo import HealthcarePPOAgent, HealthcareActorCritic, PPOBuffer
from src.envs.healthcare_env import HealthcareTreatmentEnv
from src.utils.config import ExperimentConfig, TrainingConfig, EnvironmentConfig, ModelConfig
from src.utils.utils import set_seed, get_device, compute_confidence_interval


class TestEnvironment:
    """Test healthcare environment."""
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        env = HealthcareTreatmentEnv()
        assert env.observation_space.shape == (11,)
        assert env.action_space.n == 5
        assert env.state is None
    
    def test_environment_reset(self):
        """Test environment reset."""
        env = HealthcareTreatmentEnv()
        state, info = env.reset()
        
        assert state.shape == (11,)
        assert isinstance(info, dict)
        assert "patient_id" in info
        assert "severity_level" in info
        assert env.state is not None
    
    def test_environment_step(self):
        """Test environment step."""
        env = HealthcareTreatmentEnv()
        state, _ = env.reset()
        
        action = 0  # Medication
        next_state, reward, terminated, truncated, info = env.step(action)
        
        assert next_state.shape == (11,)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        assert "action" in info
        assert "cost" in info
        assert "improvement" in info
    
    def test_environment_termination(self):
        """Test environment termination conditions."""
        env = HealthcareTreatmentEnv()
        state, _ = env.reset()
        
        # Test discharge action termination
        next_state, reward, terminated, truncated, info = env.step(4)  # Discharge
        assert terminated or truncated  # Should terminate
    
    def test_environment_render(self):
        """Test environment rendering."""
        env = HealthcareTreatmentEnv(render_mode="human")
        state, _ = env.reset()
        
        # Should not raise an error
        env.render()


class TestDQN:
    """Test DQN implementation."""
    
    def test_q_network_initialization(self):
        """Test Q-network initialization."""
        config = ModelConfig()
        network = HealthcareQNetwork(state_dim=11, action_dim=5, config=config)
        
        assert network.state_dim == 11
        assert network.action_dim == 5
        
        # Test forward pass
        state = torch.randn(1, 11)
        output = network(state)
        assert output.shape == (1, 5)
    
    def test_replay_buffer(self):
        """Test replay buffer."""
        device = torch.device("cpu")
        buffer = ReplayBuffer(capacity=1000, state_dim=11, device=device)
        
        # Test adding experiences
        state = np.random.randn(11)
        action = 0
        reward = 1.0
        next_state = np.random.randn(11)
        done = False
        
        buffer.add(state, action, reward, next_state, done)
        assert buffer.size == 1
        
        # Test sampling
        batch = buffer.sample(1)
        assert len(batch) == 5
        assert batch[0].shape == (1, 11)  # states
        assert batch[1].shape == (1,)      # actions
        assert batch[2].shape == (1,)      # rewards
        assert batch[3].shape == (1, 11)   # next_states
        assert batch[4].shape == (1,)      # dones
    
    def test_dqn_agent_initialization(self):
        """Test DQN agent initialization."""
        config = ExperimentConfig()
        agent = HealthcareDQNAgent(
            state_dim=11,
            action_dim=5,
            model_config=config.model,
            training_config=config.training,
        )
        
        assert agent.state_dim == 11
        assert agent.action_dim == 5
        assert agent.device is not None
    
    def test_dqn_action_selection(self):
        """Test DQN action selection."""
        config = ExperimentConfig()
        agent = HealthcareDQNAgent(
            state_dim=11,
            action_dim=5,
            model_config=config.model,
            training_config=config.training,
        )
        
        state = np.random.randn(11)
        action = agent.select_action(state)
        
        assert isinstance(action, int)
        assert 0 <= action < 5
    
    def test_dqn_training_step(self):
        """Test DQN training step."""
        config = ExperimentConfig()
        agent = HealthcareDQNAgent(
            state_dim=11,
            action_dim=5,
            model_config=config.model,
            training_config=config.training,
        )
        
        # Add some experiences
        for _ in range(100):
            state = np.random.randn(11)
            action = np.random.randint(5)
            reward = np.random.randn()
            next_state = np.random.randn(11)
            done = np.random.choice([True, False])
            
            agent.store_transition(state, action, reward, next_state, done)
        
        # Test update
        loss = agent.update()
        assert loss is not None
        assert isinstance(loss, float)


class TestPPO:
    """Test PPO implementation."""
    
    def test_actor_critic_initialization(self):
        """Test Actor-Critic initialization."""
        config = ModelConfig()
        network = HealthcareActorCritic(state_dim=11, action_dim=5, config=config)
        
        assert network.state_dim == 11
        assert network.action_dim == 5
        
        # Test forward pass
        state = torch.randn(1, 11)
        action_probs, value = network(state)
        assert action_probs.shape == (1, 5)
        assert value.shape == (1,)
        assert torch.allclose(action_probs.sum(dim=-1), torch.ones(1))  # Probabilities sum to 1
    
    def test_ppo_buffer(self):
        """Test PPO buffer."""
        device = torch.device("cpu")
        buffer = PPOBuffer(buffer_size=1000, state_dim=11, device=device)
        
        # Test adding experiences
        state = np.random.randn(11)
        action = 0
        reward = 1.0
        value = 0.5
        log_prob = -0.5
        done = False
        
        buffer.add(state, action, reward, value, log_prob, done)
        assert buffer.size == 1
        
        # Test computing advantages
        buffer.compute_advantages_and_returns(gamma=0.99, lam=0.95, next_value=0.0)
        assert buffer.advantages.shape == (1000,)
        assert buffer.returns.shape == (1000,)
    
    def test_ppo_agent_initialization(self):
        """Test PPO agent initialization."""
        config = ExperimentConfig()
        agent = HealthcarePPOAgent(
            state_dim=11,
            action_dim=5,
            model_config=config.model,
            training_config=config.training,
        )
        
        assert agent.state_dim == 11
        assert agent.action_dim == 5
        assert agent.device is not None
    
    def test_ppo_action_selection(self):
        """Test PPO action selection."""
        config = ExperimentConfig()
        agent = HealthcarePPOAgent(
            state_dim=11,
            action_dim=5,
            model_config=config.model,
            training_config=config.training,
        )
        
        state = np.random.randn(11)
        action, log_prob, value = agent.select_action(state)
        
        assert isinstance(action, int)
        assert 0 <= action < 5
        assert isinstance(log_prob, float)
        assert isinstance(value, float)


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Test numpy
        np.random.seed(42)
        val1 = np.random.randn()
        
        set_seed(42)
        val2 = np.random.randn()
        
        assert val1 == val2
    
    def test_get_device(self):
        """Test device detection."""
        device = get_device()
        assert isinstance(device, torch.device)
        assert device.type in ["cpu", "cuda", "mps"]
    
    def test_compute_confidence_interval(self):
        """Test confidence interval computation."""
        data = np.random.randn(100)
        mean, low, high = compute_confidence_interval(data)
        
        assert isinstance(mean, float)
        assert isinstance(low, float)
        assert isinstance(high, float)
        assert low <= mean <= high


class TestConfig:
    """Test configuration management."""
    
    def test_experiment_config(self):
        """Test experiment configuration."""
        config = ExperimentConfig()
        
        assert config.name == "healthcare_rl_experiment"
        assert config.seed == 42
        assert isinstance(config.training, TrainingConfig)
        assert isinstance(config.environment, EnvironmentConfig)
        assert isinstance(config.model, ModelConfig)
    
    def test_training_config(self):
        """Test training configuration."""
        config = TrainingConfig()
        
        assert config.total_timesteps == 100_000
        assert config.learning_rate == 3e-4
        assert config.batch_size == 64
        assert config.gamma == 0.99
    
    def test_environment_config(self):
        """Test environment configuration."""
        config = EnvironmentConfig()
        
        assert config.env_id == "HealthcareTreatment-v1"
        assert config.state_dim == 10
        assert config.action_dim == 5
        assert config.max_cost_per_episode == 100.0
    
    def test_model_config(self):
        """Test model configuration."""
        config = ModelConfig()
        
        assert config.hidden_sizes == [256, 256]
        assert config.activation == "relu"
        assert config.device == "auto"


class TestIntegration:
    """Integration tests."""
    
    def test_training_loop_dqn(self):
        """Test DQN training loop."""
        config = ExperimentConfig()
        config.training.total_timesteps = 1000
        
        env = HealthcareTreatmentEnv(config.environment)
        agent = HealthcareDQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            model_config=config.model,
            training_config=config.training,
        )
        
        # Short training loop
        for episode in range(10):
            state, _ = env.reset()
            done = False
            
            while not done:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                agent.store_transition(state, action, reward, next_state, done)
                agent.update()
                
                state = next_state
        
        # Agent should have learned something
        assert agent.training_step > 0
    
    def test_training_loop_ppo(self):
        """Test PPO training loop."""
        config = ExperimentConfig()
        config.training.algorithm = "ppo"
        config.training.total_timesteps = 1000
        
        env = HealthcareTreatmentEnv(config.environment)
        agent = HealthcarePPOAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            model_config=config.model,
            training_config=config.training,
        )
        
        # Short training loop
        for episode in range(5):
            state, _ = env.reset()
            done = False
            
            while not done:
                action, log_prob, value = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                agent.store_transition(state, action, reward, value, log_prob, done)
                
                if done:
                    agent.update()
                
                state = next_state
        
        # Agent should have learned something
        assert agent.training_step > 0


if __name__ == "__main__":
    pytest.main([__file__])
