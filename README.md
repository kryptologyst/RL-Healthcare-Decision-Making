# RL Healthcare Decision Making

Research-ready Reinforcement Learning project for healthcare treatment decision making. This project demonstrates how RL agents can learn optimal treatment policies while maintaining safety constraints and cost considerations.

## ⚠️ IMPORTANT DISCLAIMER

**This is a research and educational demonstration. This system is NOT intended for production use in real healthcare settings. All medical decisions should be made by qualified healthcare professionals.**

## Project Overview

This project implements advanced RL algorithms (DQN, PPO) to solve healthcare treatment decision making problems. The agent learns to select optimal treatments for patients with different conditions and severity levels while balancing:

- **Treatment Effectiveness**: Maximizing patient recovery
- **Cost Constraints**: Staying within budget limits
- **Safety Requirements**: Avoiding harmful treatments
- **Resource Utilization**: Efficient use of healthcare resources

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/RL-Healthcare-Decision-Making.git
cd RL-Healthcare-Decision-Making

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Basic Usage

```bash
# Train a DQN agent
python -m src.train.train --algorithm dqn --timesteps 100000

# Train a PPO agent
python -m src.train.train --algorithm ppo --timesteps 200000

# Run with custom config
python -m src.train.train --config configs/ppo.yaml
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py
```

## 📁 Project Structure

```
rl-healthcare/
├── src/                    # Source code
│   ├── algorithms/         # RL algorithms (DQN, PPO)
│   ├── envs/              # Healthcare environment
│   ├── train/             # Training scripts
│   ├── eval/              # Evaluation scripts
│   └── utils/             # Utilities and configs
├── configs/               # Configuration files
├── demo/                  # Streamlit demo
├── tests/                 # Unit tests
├── assets/               # Generated plots and videos
├── checkpoints/          # Saved models
├── logs/                 # Training logs
└── data/                 # Datasets
```

## Algorithms Implemented

### Deep Q-Network (DQN)
- **Type**: Value-based method
- **Use Case**: Discrete action spaces
- **Features**: Experience replay, target network, epsilon-greedy exploration
- **Best For**: Stable learning with discrete treatment options

### Proximal Policy Optimization (PPO)
- **Type**: Policy-gradient method
- **Use Case**: Both discrete and continuous actions
- **Features**: Clipped objective, advantage estimation, entropy regularization
- **Best For**: Sample-efficient learning with stable updates

## Healthcare Environment

The `HealthcareTreatmentEnv` simulates realistic healthcare scenarios:

### State Space (11 dimensions)
- Patient demographics (age, condition severity)
- Vital signs (blood pressure, heart rate, temperature)
- Lab results (blood sugar, cholesterol, white blood cells)
- Treatment history and accumulated costs
- Time since admission

### Action Space (5 treatments)
- **Medication**: Low cost, moderate effectiveness
- **Physical Therapy**: Medium cost, good for recovery
- **Surgery**: High cost, high effectiveness for severe cases
- **Monitoring**: Low cost, no immediate effect
- **Discharge**: End treatment when appropriate

### Reward Function
- Positive reward for patient improvement
- Cost penalties for expensive treatments
- Large bonuses for successful recovery
- Penalties for constraint violations

## Evaluation Metrics

### Learning Metrics
- **Episode Reward**: Total reward per episode
- **Episode Cost**: Total cost per episode
- **Success Rate**: Percentage of episodes with patient recovery
- **Sample Efficiency**: Steps to reach performance threshold

### Safety Metrics
- **Constraint Violation Rate**: Episodes exceeding cost limits
- **Treatment Appropriateness**: Correct treatment selection
- **Patient Safety**: No harmful treatment combinations

### Statistical Analysis
- **Confidence Intervals**: 95% CI for all metrics
- **Significance Testing**: Statistical validation of improvements
- **Robustness Analysis**: Performance across different seeds

## Usage Examples

### Training a DQN Agent

```python
from src.algorithms.dqn import HealthcareDQNAgent
from src.envs.healthcare_env import HealthcareTreatmentEnv
from src.utils.config import ExperimentConfig

# Load configuration
config = ExperimentConfig()
config.training.algorithm = "dqn"
config.training.total_timesteps = 100000

# Initialize environment and agent
env = HealthcareTreatmentEnv(config.environment)
agent = HealthcareDQNAgent(
    state_dim=env.observation_space.shape[0],
    action_dim=env.action_space.n,
    model_config=config.model,
    training_config=config.training,
)

# Training loop
for episode in range(1000):
    state, _ = env.reset()
    done = False
    
    while not done:
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        agent.store_transition(state, action, reward, next_state, done)
        agent.update()
        
        state = next_state
```

### Evaluating Performance

```python
# Evaluate trained agent
eval_metrics = agent.evaluate(n_episodes=100)

print(f"Mean Reward: {eval_metrics['eval_mean_reward']:.2f}")
print(f"Success Rate: {eval_metrics['eval_success_rate']:.2%}")
print(f"Constraint Violations: {eval_metrics['eval_constraint_violation_rate']:.2%}")
```

## Configuration

### Training Configuration

```yaml
training:
  algorithm: "dqn"  # or "ppo"
  total_timesteps: 100000
  learning_rate: 0.0003
  batch_size: 64
  buffer_size: 1000000
  gamma: 0.99
  exploration_fraction: 0.1
  exploration_initial_eps: 1.0
  exploration_final_eps: 0.05
```

### Environment Configuration

```yaml
environment:
  env_id: "HealthcareTreatment-v1"
  state_dim: 11
  action_dim: 5
  max_episode_steps: 1000
  max_cost_per_episode: 100.0
  min_success_rate: 0.8
```

### Model Configuration

```yaml
model:
  hidden_sizes: [256, 256]
  activation: "relu"
  dropout_rate: 0.0
  device: "auto"  # auto, cpu, cuda, mps
  weight_init: "xavier_uniform"
```

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/test_algorithms.py
pytest tests/test_environment.py
pytest tests/test_training.py

# Run with coverage
pytest --cov=src tests/
```

## Results and Benchmarks

### Expected Performance (DQN)
- **Mean Reward**: 50-80 (higher is better)
- **Success Rate**: 80-95% (patient recovery)
- **Mean Cost**: $60-90 per episode
- **Constraint Violations**: <10%

### Expected Performance (PPO)
- **Mean Reward**: 60-90 (higher is better)
- **Success Rate**: 85-98% (patient recovery)
- **Mean Cost**: $50-80 per episode
- **Constraint Violations**: <5%

## Advanced Features

### Safety Constraints
- Cost limits per episode
- Treatment appropriateness checks
- Patient safety monitoring
- Constraint violation penalties

### Reproducibility
- Deterministic seeding for all random processes
- Fixed evaluation environments
- Comprehensive logging and checkpointing
- Version control for experiments

### Device Support
- Automatic device detection (CUDA → MPS → CPU)
- Cross-platform compatibility
- Memory-efficient implementations

## Deployment

### Model Serving (Optional)

```python
from fastapi import FastAPI
from src.algorithms.dqn import HealthcareDQNAgent

app = FastAPI()

# Load trained model
agent = HealthcareDQNAgent(...)
agent.load("checkpoints/best_model.pth")

@app.post("/predict")
async def predict_treatment(patient_state: dict):
    action = agent.select_action(patient_state["state"], deterministic=True)
    return {"treatment": action, "confidence": 0.95}
```

## Research Applications

This project can be extended for:

- **Clinical Decision Support**: Treatment recommendation systems
- **Resource Allocation**: Hospital bed and staff optimization
- **Drug Discovery**: Personalized treatment protocols
- **Epidemiology**: Disease spread modeling and intervention
- **Medical Imaging**: Automated diagnosis and treatment planning

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Setup pre-commit hooks
pre-commit install

# Run linting
black src/ tests/
ruff src/ tests/
mypy src/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- OpenAI Gymnasium for the RL environment framework
- PyTorch for deep learning capabilities
- Stable Baselines3 for algorithm implementations
- Streamlit for the interactive demo interface

**Remember**: This is a research and educational tool. Always consult qualified healthcare professionals for real medical decisions.
# RL-Healthcare-Decision-Making
