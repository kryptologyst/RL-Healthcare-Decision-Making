"""Healthcare treatment decision making environment."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Any, Dict, List, Optional, Tuple, Union

from ..utils.config import EnvironmentConfig


class HealthcareTreatmentEnv(gym.Env):
    """Healthcare treatment decision making environment.
    
    This environment simulates a healthcare scenario where an RL agent must make
    treatment decisions for patients with different conditions and severity levels.
    The agent must balance treatment effectiveness with cost and safety constraints.
    
    State Space:
        - Patient age (normalized 0-1)
        - Condition severity (0-1)
        - Vital signs: blood pressure, heart rate, temperature (normalized)
        - Lab results: blood sugar, cholesterol, white blood cell count (normalized)
        - Treatment history: previous treatments and their outcomes
        - Time since admission (normalized)
        - Cost accumulated so far (normalized)
        
    Action Space:
        - 0: Medication (low cost, moderate effectiveness)
        - 1: Physical therapy (medium cost, good for recovery)
        - 2: Surgery (high cost, high effectiveness for severe cases)
        - 3: Monitoring (low cost, no immediate effect)
        - 4: Discharge (end treatment, cost depends on condition)
        
    Reward Function:
        - Positive reward for patient improvement
        - Negative reward for cost
        - Large penalty for patient deterioration
        - Bonus for successful discharge
        - Penalty for constraint violations
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        config: Optional[EnvironmentConfig] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        """Initialize healthcare environment.
        
        Args:
            config: Environment configuration.
            render_mode: Rendering mode.
        """
        super().__init__()
        
        self.config = config or EnvironmentConfig()
        self.render_mode = render_mode
        
        # State space: [age, severity, bp, hr, temp, blood_sugar, cholesterol, wbc, 
        #               treatment_history, time_admitted, accumulated_cost]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.config.state_dim,), dtype=np.float32
        )
        
        # Action space: treatment options
        self.action_space = spaces.Discrete(self.config.action_dim)
        
        # Treatment effectiveness matrix [action][severity_level]
        self.treatment_effectiveness = np.array([
            [0.3, 0.5, 0.2],  # Medication
            [0.4, 0.6, 0.3],  # Physical therapy
            [0.1, 0.3, 0.8],  # Surgery
            [0.0, 0.1, 0.0],  # Monitoring
            [0.8, 0.6, 0.2],  # Discharge
        ])
        
        # Treatment costs
        self.treatment_costs = np.array([10, 25, 100, 5, 0])  # Base costs
        
        # Initialize state
        self.state = None
        self.episode_step = 0
        self.patient_id = 0
        
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state.
        
        Args:
            seed: Random seed.
            options: Additional options.
            
        Returns:
            Initial observation and info dict.
        """
        super().reset(seed=seed)
        
        # Generate new patient
        self.patient_id += 1
        self.episode_step = 0
        
        # Initialize patient state
        self.state = self._generate_patient_state()
        
        info = {
            "patient_id": self.patient_id,
            "severity_level": self._get_severity_level(),
            "initial_condition": self.state.copy(),
        }
        
        return self.state.astype(np.float32), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment.
        
        Args:
            action: Treatment action to take.
            
        Returns:
            Next observation, reward, terminated, truncated, info.
        """
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() first.")
        
        # Validate action
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        
        # Store previous state for reward calculation
        prev_state = self.state.copy()
        
        # Apply treatment
        reward, cost, improvement = self._apply_treatment(action)
        
        # Update patient state
        self._update_patient_state(action, improvement)
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = self.episode_step >= self.config.max_episode_steps
        
        # Calculate final reward
        total_reward = self._calculate_reward(prev_state, action, reward, cost)
        
        # Update step counter
        self.episode_step += 1
        
        info = {
            "action": action,
            "cost": cost,
            "improvement": improvement,
            "severity_level": self._get_severity_level(),
            "episode_step": self.episode_step,
            "total_cost": self.state[-1] * 1000,  # Denormalize cost
        }
        
        return self.state.astype(np.float32), total_reward, terminated, truncated, info
    
    def _generate_patient_state(self) -> np.ndarray:
        """Generate initial patient state.
        
        Returns:
            Initial patient state vector.
        """
        # Patient demographics and condition
        age = self.np_random.uniform(0.2, 0.9)  # 20-90 years normalized
        severity = self.np_random.uniform(0.1, 0.9)  # Condition severity
        
        # Vital signs (normalized)
        blood_pressure = self.np_random.uniform(0.3, 0.8)
        heart_rate = self.np_random.uniform(0.4, 0.9)
        temperature = self.np_random.uniform(0.3, 0.7)
        
        # Lab results (normalized)
        blood_sugar = self.np_random.uniform(0.2, 0.8)
        cholesterol = self.np_random.uniform(0.3, 0.9)
        white_blood_cells = self.np_random.uniform(0.2, 0.7)
        
        # Treatment history (binary encoding of previous treatments)
        treatment_history = self.np_random.uniform(0.0, 0.3)
        
        # Time since admission (normalized)
        time_admitted = 0.0
        
        # Accumulated cost
        accumulated_cost = 0.0
        
        return np.array([
            age, severity, blood_pressure, heart_rate, temperature,
            blood_sugar, cholesterol, white_blood_cells, treatment_history,
            time_admitted, accumulated_cost
        ], dtype=np.float32)
    
    def _apply_treatment(self, action: int) -> Tuple[float, float, float]:
        """Apply treatment and calculate effects.
        
        Args:
            action: Treatment action.
            
        Returns:
            Tuple of (reward, cost, improvement).
        """
        severity_level = self._get_severity_level()
        
        # Calculate treatment effectiveness
        base_effectiveness = self.treatment_effectiveness[action, severity_level]
        
        # Add some randomness
        effectiveness = base_effectiveness + self.np_random.normal(0, 0.1)
        effectiveness = np.clip(effectiveness, 0.0, 1.0)
        
        # Calculate improvement
        improvement = effectiveness * (1.0 - self.state[1])  # More effective for severe cases
        
        # Calculate cost
        base_cost = self.treatment_costs[action]
        cost_multiplier = 1.0 + self.state[1] * 0.5  # Higher cost for severe cases
        cost = base_cost * cost_multiplier
        
        # Calculate immediate reward
        reward = improvement * 10.0  # Base reward for improvement
        
        return reward, cost, improvement
    
    def _update_patient_state(self, action: int, improvement: float) -> None:
        """Update patient state after treatment.
        
        Args:
            action: Treatment action taken.
            improvement: Improvement achieved.
        """
        # Update severity (decrease with improvement)
        self.state[1] = max(0.0, self.state[1] - improvement * 0.1)
        
        # Update vital signs based on improvement
        vital_indices = [2, 3, 4]  # BP, HR, Temp
        for idx in vital_indices:
            if improvement > 0.3:  # Significant improvement
                self.state[idx] = max(0.0, self.state[idx] - improvement * 0.2)
            else:  # Natural progression (slight deterioration)
                self.state[idx] = min(1.0, self.state[idx] + 0.01)
        
        # Update lab results
        lab_indices = [5, 6, 7]  # Blood sugar, cholesterol, WBC
        for idx in lab_indices:
            if improvement > 0.2:
                self.state[idx] = max(0.0, self.state[idx] - improvement * 0.15)
            else:
                self.state[idx] = min(1.0, self.state[idx] + 0.005)
        
        # Update treatment history
        self.state[8] = min(1.0, self.state[8] + 0.1)
        
        # Update time
        self.state[9] = min(1.0, self.state[9] + 1.0 / self.config.max_episode_steps)
        
        # Update accumulated cost
        cost = self.treatment_costs[action] * (1.0 + self.state[1] * 0.5)
        self.state[10] = min(1.0, self.state[10] + cost / 1000.0)  # Normalize cost
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate.
        
        Returns:
            True if episode should terminate.
        """
        # Discharge action terminates episode
        if hasattr(self, '_last_action') and self._last_action == 4:
            return True
        
        # Patient fully recovered
        if self.state[1] < 0.05:  # Severity very low
            return True
        
        # Patient condition critical
        if self.state[1] > 0.95:  # Severity very high
            return True
        
        return False
    
    def _calculate_reward(
        self, 
        prev_state: np.ndarray, 
        action: int, 
        improvement: float, 
        cost: float
    ) -> float:
        """Calculate total reward for the step.
        
        Args:
            prev_state: Previous state.
            action: Action taken.
            improvement: Improvement achieved.
            cost: Cost of treatment.
            
        Returns:
            Total reward.
        """
        reward = improvement * 10.0  # Base improvement reward
        
        # Cost penalty
        reward -= cost * 0.1
        
        # Bonus for successful discharge
        if action == 4 and self.state[1] < 0.2:  # Discharge when condition is mild
            reward += 50.0
        
        # Penalty for inappropriate discharge
        if action == 4 and self.state[1] > 0.5:  # Discharge when condition is severe
            reward -= 100.0
        
        # Penalty for constraint violations
        if self.state[10] > self.config.max_cost_per_episode / 1000.0:
            reward -= 20.0
        
        # Bonus for patient improvement
        severity_improvement = prev_state[1] - self.state[1]
        if severity_improvement > 0:
            reward += severity_improvement * 20.0
        
        return reward
    
    def _get_severity_level(self) -> int:
        """Get severity level category.
        
        Returns:
            Severity level (0: mild, 1: moderate, 2: severe).
        """
        if self.state[1] < 0.33:
            return 0  # Mild
        elif self.state[1] < 0.66:
            return 1  # Moderate
        else:
            return 2  # Severe
    
    def render(self) -> Optional[np.ndarray]:
        """Render the environment.
        
        Returns:
            Rendered image if render_mode is rgb_array, None otherwise.
        """
        if self.render_mode == "human":
            print(f"Patient ID: {self.patient_id}")
            print(f"Severity: {self.state[1]:.3f}")
            print(f"Episode Step: {self.episode_step}")
            print(f"Accumulated Cost: {self.state[10] * 1000:.1f}")
            print("-" * 40)
        
        return None
    
    def close(self) -> None:
        """Close the environment."""
        pass
