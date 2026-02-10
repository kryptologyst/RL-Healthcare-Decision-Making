"""Streamlit demo for RL Healthcare project."""

import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from src.algorithms.dqn import HealthcareDQNAgent
from src.algorithms.ppo import HealthcarePPOAgent
from src.envs.healthcare_env import HealthcareTreatmentEnv
from src.utils.config import ExperimentConfig, load_config
from src.utils.utils import set_seed


# Page configuration
st.set_page_config(
    page_title="RL Healthcare Decision Making",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🏥 RL Healthcare Decision Making</h1>', unsafe_allow_html=True)

# Safety disclaimer
st.markdown("""
<div class="warning-box">
    <strong>⚠️ IMPORTANT DISCLAIMER:</strong> This is a research and educational demonstration. 
    This system is NOT intended for production use in real healthcare settings. 
    All decisions should be made by qualified healthcare professionals.
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Configuration")

# Algorithm selection
algorithm = st.sidebar.selectbox(
    "RL Algorithm",
    ["DQN", "PPO"],
    help="Select the reinforcement learning algorithm"
)

# Load configuration
config_path = f"configs/{algorithm.lower()}.yaml" if algorithm == "PPO" else "configs/default.yaml"
if os.path.exists(config_path):
    config = load_config(config_path)
else:
    config = ExperimentConfig()
    config.training.algorithm = algorithm.lower()

# Model selection
model_dir = "checkpoints"
available_models = []
if os.path.exists(model_dir):
    available_models = [f for f in os.listdir(model_dir) if f.endswith('.pth')]

if available_models:
    selected_model = st.sidebar.selectbox(
        "Pre-trained Model",
        ["None"] + available_models,
        help="Select a pre-trained model to load"
    )
else:
    selected_model = "None"
    st.sidebar.info("No pre-trained models found. Training will start from scratch.")

# Training parameters
st.sidebar.subheader("Training Parameters")
timesteps = st.sidebar.slider(
    "Training Timesteps",
    min_value=1000,
    max_value=500000,
    value=50000,
    step=1000,
    help="Number of timesteps to train the agent"
)

learning_rate = st.sidebar.slider(
    "Learning Rate",
    min_value=0.0001,
    max_value=0.01,
    value=0.0003,
    step=0.0001,
    format="%.4f",
    help="Learning rate for the optimizer"
)

# Evaluation parameters
st.sidebar.subheader("Evaluation Parameters")
n_eval_episodes = st.sidebar.slider(
    "Evaluation Episodes",
    min_value=1,
    max_value=50,
    value=10,
    help="Number of episodes for evaluation"
)

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Interactive Demo", "📊 Training", "📈 Evaluation", "🔍 Analysis"])

with tab1:
    st.header("Interactive Healthcare Decision Making")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Patient Information")
        
        # Patient state visualization
        if 'patient_state' not in st.session_state:
            st.session_state.patient_state = None
            st.session_state.episode_step = 0
            st.session_state.episode_reward = 0
            st.session_state.episode_cost = 0
            st.session_state.action_history = []
        
        if st.button("Generate New Patient", key="new_patient"):
            # Initialize environment
            env = HealthcareTreatmentEnv(config.environment)
            set_seed(random.randint(0, 10000))
            
            state, info = env.reset()
            st.session_state.patient_state = state
            st.session_state.episode_step = 0
            st.session_state.episode_reward = 0
            st.session_state.episode_cost = 0
            st.session_state.action_history = []
            st.session_state.env = env
            
            st.success("New patient generated!")
        
        if st.session_state.patient_state is not None:
            # Display patient state
            state = st.session_state.patient_state
            
            # Patient demographics
            st.metric("Patient Age", f"{int(state[0] * 70 + 20)} years")
            st.metric("Condition Severity", f"{state[1]:.2f}")
            
            # Vital signs
            st.subheader("Vital Signs")
            col_v1, col_v2, col_v3 = st.columns(3)
            with col_v1:
                st.metric("Blood Pressure", f"{state[2]:.2f}")
            with col_v2:
                st.metric("Heart Rate", f"{state[3]:.2f}")
            with col_v3:
                st.metric("Temperature", f"{state[4]:.2f}")
            
            # Lab results
            st.subheader("Lab Results")
            col_l1, col_l2, col_l3 = st.columns(3)
            with col_l1:
                st.metric("Blood Sugar", f"{state[5]:.2f}")
            with col_l2:
                st.metric("Cholesterol", f"{state[6]:.2f}")
            with col_l3:
                st.metric("White Blood Cells", f"{state[7]:.2f}")
            
            # Treatment history and costs
            st.metric("Treatment History", f"{state[8]:.2f}")
            st.metric("Time in Care", f"{state[9]:.2f}")
            st.metric("Accumulated Cost", f"${state[10] * 1000:.1f}")
    
    with col2:
        st.subheader("Treatment Decision")
        
        if st.session_state.patient_state is not None:
            # Treatment options
            treatment_options = [
                "Medication (Low cost, moderate effectiveness)",
                "Physical Therapy (Medium cost, good for recovery)",
                "Surgery (High cost, high effectiveness for severe cases)",
                "Monitoring (Low cost, no immediate effect)",
                "Discharge (End treatment)"
            ]
            
            selected_action = st.selectbox(
                "Select Treatment",
                range(len(treatment_options)),
                format_func=lambda x: treatment_options[x],
                help="Choose the appropriate treatment for this patient"
            )
            
            if st.button("Apply Treatment", key="apply_treatment"):
                # Apply treatment
                env = st.session_state.env
                state = st.session_state.patient_state
                
                next_state, reward, terminated, truncated, info = env.step(selected_action)
                done = terminated or truncated
                
                # Update session state
                st.session_state.patient_state = next_state
                st.session_state.episode_step += 1
                st.session_state.episode_reward += reward
                st.session_state.episode_cost += info.get("cost", 0)
                st.session_state.action_history.append(selected_action)
                
                # Display results
                st.success(f"Treatment applied! Reward: {reward:.2f}, Cost: ${info.get('cost', 0):.1f}")
                
                if done:
                    st.balloons()
                    st.success("Episode completed!")
                    
                    # Display final results
                    st.subheader("Episode Summary")
                    st.metric("Total Reward", f"{st.session_state.episode_reward:.2f}")
                    st.metric("Total Cost", f"${st.session_state.episode_cost:.1f}")
                    st.metric("Episode Length", st.session_state.episode_step)
                    
                    # Success rate
                    success = "Yes" if next_state[1] < 0.1 else "No"
                    st.metric("Patient Recovered", success)
            
            # Action history
            if st.session_state.action_history:
                st.subheader("Treatment History")
                history_df = pd.DataFrame({
                    "Step": range(1, len(st.session_state.action_history) + 1),
                    "Treatment": [treatment_options[i] for i in st.session_state.action_history]
                })
                st.dataframe(history_df, use_container_width=True)

with tab2:
    st.header("Training Interface")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Training Configuration")
        
        # Display current configuration
        config_df = pd.DataFrame({
            "Parameter": ["Algorithm", "Timesteps", "Learning Rate", "Batch Size", "Buffer Size"],
            "Value": [algorithm, timesteps, learning_rate, config.training.batch_size, config.training.buffer_size]
        })
        st.dataframe(config_df, use_container_width=True)
        
        # Training button
        if st.button("Start Training", key="start_training"):
            with st.spinner("Training in progress..."):
                # Update config
                config.training.total_timesteps = timesteps
                config.training.learning_rate = learning_rate
                
                # Initialize environment and agent
                env = HealthcareTreatmentEnv(config.environment)
                set_seed(config.seed)
                
                state_dim = env.observation_space.shape[0]
                action_dim = env.action_space.n
                
                if algorithm == "DQN":
                    agent = HealthcareDQNAgent(
                        state_dim=state_dim,
                        action_dim=action_dim,
                        model_config=config.model,
                        training_config=config.training,
                    )
                else:  # PPO
                    agent = HealthcarePPOAgent(
                        state_dim=state_dim,
                        action_dim=action_dim,
                        model_config=config.model,
                        training_config=config.training,
                    )
                
                # Load pre-trained model if selected
                if selected_model != "None":
                    model_path = os.path.join(model_dir, selected_model)
                    agent.load(model_path)
                    st.success(f"Loaded model: {selected_model}")
                
                # Training loop (simplified for demo)
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                episode_rewards = []
                episode_costs = []
                
                for episode in range(min(100, timesteps // 1000)):  # Limit episodes for demo
                    state, _ = env.reset()
                    done = False
                    episode_reward = 0
                    episode_cost = 0
                    
                    while not done:
                        if algorithm == "DQN":
                            action = agent.select_action(state)
                            next_state, reward, terminated, truncated, info = env.step(action)
                            done = terminated or truncated
                            agent.store_transition(state, action, reward, next_state, done)
                            agent.update()
                        else:  # PPO
                            action, log_prob, value = agent.select_action(state)
                            next_state, reward, terminated, truncated, info = env.step(action)
                            done = terminated or truncated
                            agent.store_transition(state, action, reward, value, log_prob, done)
                            if done:
                                agent.update()
                        
                        episode_reward += reward
                        episode_cost += info.get("cost", 0)
                        state = next_state
                    
                    episode_rewards.append(episode_reward)
                    episode_costs.append(episode_cost)
                    
                    # Update progress
                    progress = (episode + 1) / min(100, timesteps // 1000)
                    progress_bar.progress(progress)
                    status_text.text(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Cost = ${episode_cost:.1f}")
                
                st.success("Training completed!")
                
                # Save model
                model_path = f"checkpoints/{algorithm.lower()}_demo_model.pth"
                os.makedirs("checkpoints", exist_ok=True)
                agent.save(model_path)
                st.success(f"Model saved to {model_path}")
    
    with col2:
        st.subheader("Training Metrics")
        
        if 'episode_rewards' in locals():
            # Plot training progress
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=episode_rewards,
                mode='lines',
                name='Episode Reward',
                line=dict(color='blue')
            ))
            fig.update_layout(
                title="Training Progress",
                xaxis_title="Episode",
                yaxis_title="Reward",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Plot costs
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                y=episode_costs,
                mode='lines',
                name='Episode Cost',
                line=dict(color='red')
            ))
            fig2.update_layout(
                title="Cost Progress",
                xaxis_title="Episode",
                yaxis_title="Cost ($)",
                height=300
            )
            st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.header("Evaluation Results")
    
    if st.button("Run Evaluation", key="run_evaluation"):
        with st.spinner("Evaluating agent..."):
            # Initialize environment
            env = HealthcareTreatmentEnv(config.environment)
            set_seed(config.seed)
            
            # Initialize agent
            state_dim = env.observation_space.shape[0]
            action_dim = env.action_space.n
            
            if algorithm == "DQN":
                agent = HealthcareDQNAgent(
                    state_dim=state_dim,
                    action_dim=action_dim,
                    model_config=config.model,
                    training_config=config.training,
                )
            else:  # PPO
                agent = HealthcarePPOAgent(
                    state_dim=state_dim,
                    action_dim=action_dim,
                    model_config=config.model,
                    training_config=config.training,
                )
            
            # Load model if available
            if selected_model != "None":
                model_path = os.path.join(model_dir, selected_model)
                agent.load(model_path)
            
            # Run evaluation
            episode_rewards = []
            episode_costs = []
            episode_lengths = []
            success_rates = []
            
            for episode in range(n_eval_episodes):
                state, _ = env.reset()
                done = False
                episode_reward = 0
                episode_cost = 0
                episode_length = 0
                
                while not done:
                    if algorithm == "DQN":
                        action = agent.select_action(state, deterministic=True)
                    else:  # PPO
                        action, _, _ = agent.select_action(state, deterministic=True)
                    
                    state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    
                    episode_reward += reward
                    episode_cost += info.get("cost", 0)
                    episode_length += 1
                
                episode_rewards.append(episode_reward)
                episode_costs.append(episode_cost)
                episode_lengths.append(episode_length)
                
                # Calculate success rate
                success_rate = 1.0 if state[1] < 0.1 else 0.0
                success_rates.append(success_rate)
            
            # Display results
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Mean Reward",
                    f"{np.mean(episode_rewards):.2f}",
                    f"±{np.std(episode_rewards):.2f}"
                )
            
            with col2:
                st.metric(
                    "Mean Cost",
                    f"${np.mean(episode_costs):.1f}",
                    f"±${np.std(episode_costs):.1f}"
                )
            
            with col3:
                st.metric(
                    "Success Rate",
                    f"{np.mean(success_rates):.1%}",
                    f"±{np.std(success_rates):.1%}"
                )
            
            with col4:
                st.metric(
                    "Mean Length",
                    f"{np.mean(episode_lengths):.1f}",
                    f"±{np.std(episode_lengths):.1f}"
                )
            
            # Detailed results table
            results_df = pd.DataFrame({
                "Episode": range(1, n_eval_episodes + 1),
                "Reward": episode_rewards,
                "Cost": episode_costs,
                "Length": episode_lengths,
                "Success": ["Yes" if s else "No" for s in success_rates]
            })
            
            st.subheader("Detailed Results")
            st.dataframe(results_df, use_container_width=True)
            
            # Distribution plots
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(
                    results_df,
                    x="Reward",
                    title="Reward Distribution",
                    nbins=20
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.histogram(
                    results_df,
                    x="Cost",
                    title="Cost Distribution",
                    nbins=20
                )
                st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Analysis & Insights")
    
    st.subheader("Algorithm Comparison")
    
    # Algorithm comparison table
    comparison_df = pd.DataFrame({
        "Algorithm": ["DQN", "PPO"],
        "Type": ["Value-based", "Policy-based"],
        "Sample Efficiency": ["Medium", "High"],
        "Stability": ["Medium", "High"],
        "Exploration": ["Epsilon-greedy", "Stochastic policy"],
        "Use Case": ["Discrete actions", "Continuous/Discrete actions"]
    })
    
    st.dataframe(comparison_df, use_container_width=True)
    
    st.subheader("Healthcare Considerations")
    
    st.markdown("""
    ### Key Considerations for RL in Healthcare:
    
    1. **Safety First**: All RL agents must prioritize patient safety over optimization
    2. **Constraint Satisfaction**: Cost and resource constraints must be respected
    3. **Interpretability**: Treatment decisions should be explainable
    4. **Robustness**: Agents must handle uncertainty and edge cases
    5. **Ethical Considerations**: Fair treatment across different patient populations
    
    ### Treatment Options:
    - **Medication**: Low cost, moderate effectiveness, suitable for mild cases
    - **Physical Therapy**: Medium cost, good for recovery, requires time
    - **Surgery**: High cost, high effectiveness for severe cases, higher risk
    - **Monitoring**: Low cost, no immediate effect, for observation
    - **Discharge**: End treatment, appropriate when patient is stable
    """)
    
    st.subheader("Performance Metrics")
    
    metrics_df = pd.DataFrame({
        "Metric": ["Episode Reward", "Episode Cost", "Success Rate", "Constraint Violations"],
        "Description": [
            "Total reward accumulated per episode",
            "Total cost of treatments per episode",
            "Percentage of episodes where patient recovers",
            "Percentage of episodes violating cost constraints"
        ],
        "Target": ["> 50", "< 100", "> 80%", "< 10%"]
    })
    
    st.dataframe(metrics_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>RL Healthcare Decision Making Demo | Research & Educational Use Only</p>
    <p>⚠️ Not for production use in real healthcare settings</p>
</div>
""", unsafe_allow_html=True)
