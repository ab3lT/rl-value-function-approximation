#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from collections import deque
import random
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Set seeds for reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Results directory
RESULTS_DIR = "results/"

# =============================================================================
# SECTION 1: FEATURE TRANSFORMATIONS
# =============================================================================

class FeatureTransformer:
    """
    Feature transformer for linear function approximation.
    
    Implements several feature representations:
    1. Normalized features
    2. Polynomial features
    3. Radial Basis Functions (RBF)
    """
    
    def __init__(self, env: gym.Env, feature_type: str = "polynomial", degree: int = 2):
        """
        Initialize the feature transformer.
        
        Args:
            env: Gymnasium environment
            feature_type: Type of features ('normalized', 'polynomial', 'rbf')
            degree: Polynomial degree (for polynomial features)
        """
        self.env = env
        self.feature_type = feature_type
        self.degree = degree
        
        # Get observation space bounds
        self.obs_low = env.observation_space.low
        self.obs_high = env.observation_space.high
        
        # Handle infinite bounds (common in CartPole)
        self.obs_low = np.where(np.isinf(self.obs_low), -10.0, self.obs_low)
        self.obs_high = np.where(np.isinf(self.obs_high), 10.0, self.obs_high)
        
        self.n_actions = env.action_space.n
        self.state_dim = env.observation_space.shape[0]
        
        # Calculate feature dimension
        if feature_type == "normalized":
            self.feature_dim = self.state_dim
        elif feature_type == "polynomial":
            self.feature_dim = self._calc_poly_dim()
        elif feature_type == "rbf":
            self.n_rbf_per_dim = 5
            self.feature_dim = self.n_rbf_per_dim ** self.state_dim
            self._init_rbf_centers()
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
    
    def _calc_poly_dim(self) -> int:
        """Calculate polynomial feature dimension."""
        # For degree 2: 1 + n + n*(n+1)/2 features
        n = self.state_dim
        if self.degree == 1:
            return n + 1  # linear + bias
        elif self.degree == 2:
            return 1 + n + n * (n + 1) // 2  # bias + linear + quadratic
        else:
            # General formula for higher degrees
            from math import comb
            total = sum(comb(n + d - 1, d) for d in range(self.degree + 1))
            return total
    
    def _init_rbf_centers(self):
        """Initialize RBF centers."""
        # Create grid of centers
        centers_per_dim = []
        for i in range(self.state_dim):
            centers_per_dim.append(
                np.linspace(self.obs_low[i], self.obs_high[i], self.n_rbf_per_dim)
            )
        
        # Create meshgrid of all centers
        grids = np.meshgrid(*centers_per_dim, indexing='ij')
        self.rbf_centers = np.stack([g.flatten() for g in grids], axis=1)
        self.rbf_sigma = 1.0  # RBF width
    
    def normalize(self, state: np.ndarray) -> np.ndarray:
        """Normalize state to [0, 1] range."""
        return (state - self.obs_low) / (self.obs_high - self.obs_low + 1e-8)
    
    def transform(self, state: np.ndarray) -> np.ndarray:
        """
        Transform state into feature vector.
        
        Args:
            state: Raw state from environment
            
        Returns:
            Feature vector
        """
        # Normalize first
        s = self.normalize(state)
        
        if self.feature_type == "normalized":
            return s
        
        elif self.feature_type == "polynomial":
            # Build polynomial features
            features = [1.0]  # bias term
            
            # Linear terms
            for i in range(self.state_dim):
                features.append(s[i])
            
            # Quadratic terms (if degree >= 2)
            if self.degree >= 2:
                for i in range(self.state_dim):
                    for j in range(i, self.state_dim):
                        features.append(s[i] * s[j])
            
            return np.array(features)
        
        elif self.feature_type == "rbf":
            # RBF features
            diff = state - self.rbf_centers
            distances = np.sum(diff ** 2, axis=1)
            return np.exp(-distances / (2 * self.rbf_sigma ** 2))
        
        else:
            raise ValueError(f"Unknown feature type: {self.feature_type}")
    
    def get_feature_dim(self) -> int:
        """Return feature dimension."""
        return self.feature_dim


# =============================================================================
# SECTION 2: LINEAR VALUE FUNCTION APPROXIMATION
# =============================================================================

class LinearAgent:
    """
    Linear Function Approximation Agent using Semi-gradient SARSA.
    
    The action-value function is approximated as:
        Q(s, a) = w_a^T * φ(s)
    
    where φ(s) is the feature vector for state s.
    """
    
    def __init__(
        self,
        env: gym.Env,
        feature_transformer: FeatureTransformer,
        learning_rate: float = 0.01,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995
    ):
        """
        Initialize the Linear Agent.
        
        Args:
            env: Gymnasium environment
            feature_transformer: Feature transformer object
            learning_rate: Learning rate (alpha)
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Exploration decay rate
        """
        self.env = env
        self.transformer = feature_transformer
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        self.n_actions = env.action_space.n
        self.feature_dim = feature_transformer.get_feature_dim()
        
        # Initialize weights for each action
        # Shape: (n_actions, feature_dim)
        self.weights = np.zeros((self.n_actions, self.feature_dim))
        
        # Track TD errors
        self.td_errors = []
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Compute Q-values for all actions.
        
        Args:
            state: Current state
            
        Returns:
            Q-values for each action
        """
        features = self.transformer.transform(state)
        return np.dot(self.weights, features)
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            q_values = self.get_q_values(state)
            return np.argmax(q_values)
    
    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        next_action: int,
        done: bool
    ) -> float:
        """
        Update weights using Semi-gradient SARSA.
        
        TD Target: R + γ * Q(S', A')
        TD Error: δ = Target - Q(S, A)
        Update: w_a = w_a + α * δ * φ(s)
        
        Args:
            state: Current state
            action: Current action
            reward: Received reward
            next_state: Next state
            next_action: Next action (SARSA)
            done: Episode done flag
            
        Returns:
            TD error
        """
        features = self.transformer.transform(state)
        current_q = np.dot(self.weights[action], features)
        
        if done:
            target = reward
        else:
            next_features = self.transformer.transform(next_state)
            next_q = np.dot(self.weights[next_action], next_features)
            target = reward + self.gamma * next_q
        
        td_error = target - current_q
        
        # Update weights
        self.weights[action] += self.lr * td_error * features
        
        return td_error
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def train_episode(self) -> Tuple[float, List[float]]:
        """
        Train for one episode using SARSA.
        
        Returns:
            Total episode return, list of TD errors
        """
        state, _ = self.env.reset()
        action = self.select_action(state)
        
        total_reward = 0.0
        episode_td_errors = []
        
        done = False
        truncated = False
        
        while not (done or truncated):
            next_state, reward, done, truncated, _ = self.env.step(action)
            next_action = self.select_action(next_state)
            
            td_error = self.update(state, action, reward, next_state, next_action, done or truncated)
            episode_td_errors.append(abs(td_error))
            
            state = next_state
            action = next_action
            total_reward += reward
        
        self.decay_epsilon()
        return total_reward, episode_td_errors


# =============================================================================
# SECTION 3: NEURAL NETWORK APPROXIMATION (DQN)
# =============================================================================

class ReplayBuffer:
    """
    Experience Replay Buffer for DQN.
    
    Stores transitions (s, a, r, s', done) and provides
    random sampling for training.
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Add transition to buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample random batch from buffer.
        
        Args:
            batch_size: Number of samples
            
        Returns:
            Batch of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )
    
    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    """
    Neural Network for Q-value approximation.
    
    Architecture: State -> FC -> ReLU -> FC -> ReLU -> FC -> Q-values
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [128, 128]):
        """
        Initialize Q-Network.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            hidden_dims: List of hidden layer dimensions
        """
        super(QNetwork, self).__init__()
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)


class DQNAgent:
    """
    Deep Q-Network (DQN) Agent.
    
    Key components:
    1. Neural network function approximation
    2. Experience replay buffer
    3. Target network (for stability)
    4. Epsilon-greedy exploration
    """
    
    def __init__(
        self,
        env: gym.Env,
        hidden_dims: List[int] = [128, 128],
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10
    ):
        """
        Initialize DQN Agent.
        
        Args:
            env: Gymnasium environment
            hidden_dims: Hidden layer dimensions
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Exploration decay rate
            buffer_size: Replay buffer capacity
            batch_size: Training batch size
            target_update_freq: Target network update frequency (episodes)
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        self.state_dim = env.observation_space.shape[0]
        self.n_actions = env.action_space.n
        
        # Q-Network and Target Network
        self.q_network = QNetwork(self.state_dim, self.n_actions, hidden_dims).to(device)
        self.target_network = QNetwork(self.state_dim, self.n_actions, hidden_dims).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Track losses
        self.losses = []
        self.episode_count = 0
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode
            
        Returns:
            Selected action
        """
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
            return q_values.argmax(dim=1).item()
    
    def update(self) -> Optional[float]:
        """
        Update Q-network using experience replay.
        
        Returns:
            Loss value (or None if buffer too small)
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(device)
        actions = torch.LongTensor(actions).to(device)
        rewards = torch.FloatTensor(rewards).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.FloatTensor(dones).to(device)
        
        # Current Q values
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q values (using target network)
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss (MSE)
        loss = F.mse_loss(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Copy weights from Q-network to target network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def train_episode(self) -> Tuple[float, List[float]]:
        """
        Train for one episode.
        
        Returns:
            Total episode return, list of losses
        """
        state, _ = self.env.reset()
        total_reward = 0.0
        episode_losses = []
        
        done = False
        truncated = False
        
        while not (done or truncated):
            action = self.select_action(state)
            next_state, reward, done, truncated, _ = self.env.step(action)
            
            # Store transition
            self.replay_buffer.push(state, action, reward, next_state, done or truncated)
            
            # Update network
            loss = self.update()
            if loss is not None:
                episode_losses.append(loss)
            
            state = next_state
            total_reward += reward
        
        # Update target network periodically
        self.episode_count += 1
        if self.episode_count % self.target_update_freq == 0:
            self.update_target_network()
        
        self.decay_epsilon()
        return total_reward, episode_losses


# =============================================================================
# SECTION 4: TRAINING FUNCTIONS
# =============================================================================

def train_linear_agent(
    env: gym.Env,
    n_episodes: int = 500,
    print_every: int = 50
) -> Tuple[LinearAgent, List[float], List[float]]:
    """
    Train Linear Function Approximation Agent.
    
    Args:
        env: Gymnasium environment
        n_episodes: Number of training episodes
        print_every: Print progress every N episodes
        
    Returns:
        Trained agent, episode returns, TD errors
    """
    print("\n" + "="*60)
    print("TRAINING LINEAR AGENT (Semi-gradient SARSA)")
    print("="*60)
    
    # Create feature transformer with polynomial features
    transformer = FeatureTransformer(env, feature_type="polynomial", degree=2)
    print(f"Feature dimension: {transformer.get_feature_dim()}")
    
    # Create agent
    agent = LinearAgent(
        env=env,
        feature_transformer=transformer,
        learning_rate=0.01,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995
    )
    
    # Training tracking
    episode_returns = []
    all_td_errors = []
    
    for episode in range(n_episodes):
        episode_return, td_errors = agent.train_episode()
        episode_returns.append(episode_return)
        all_td_errors.extend(td_errors)
        
        if (episode + 1) % print_every == 0:
            avg_return = np.mean(episode_returns[-print_every:])
            avg_td_error = np.mean(td_errors) if td_errors else 0
            print(f"Episode {episode + 1:4d} | "
                  f"Return: {episode_return:7.1f} | "
                  f"Avg Return (last {print_every}): {avg_return:7.2f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Avg TD Error: {avg_td_error:.4f}")
    
    print(f"\nTraining complete! Final avg return: {np.mean(episode_returns[-50:]):.2f}")
    return agent, episode_returns, all_td_errors


def train_dqn_agent(
    env: gym.Env,
    n_episodes: int = 500,
    print_every: int = 50
) -> Tuple[DQNAgent, List[float], List[float]]:
    """
    Train DQN Agent.
    
    Args:
        env: Gymnasium environment
        n_episodes: Number of training episodes
        print_every: Print progress every N episodes
        
    Returns:
        Trained agent, episode returns, losses
    """
    print("\n" + "="*60)
    print("TRAINING DQN AGENT")
    print("="*60)
    
    # Create agent
    agent = DQNAgent(
        env=env,
        hidden_dims=[128, 128],
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=10000,
        batch_size=64,
        target_update_freq=10
    )
    
    print(f"Network architecture: {agent.state_dim} -> 128 -> 128 -> {agent.n_actions}")
    
    # Training tracking
    episode_returns = []
    all_losses = []
    
    for episode in range(n_episodes):
        episode_return, losses = agent.train_episode()
        episode_returns.append(episode_return)
        all_losses.extend(losses)
        
        if (episode + 1) % print_every == 0:
            avg_return = np.mean(episode_returns[-print_every:])
            avg_loss = np.mean(losses) if losses else 0
            print(f"Episode {episode + 1:4d} | "
                  f"Return: {episode_return:7.1f} | "
                  f"Avg Return (last {print_every}): {avg_return:7.2f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Avg Loss: {avg_loss:.4f}")
    
    print(f"\nTraining complete! Final avg return: {np.mean(episode_returns[-50:]):.2f}")
    return agent, episode_returns, all_losses


# =============================================================================
# SECTION 5: EVALUATION FUNCTIONS
# =============================================================================

def evaluate_agent(agent, env: gym.Env, n_episodes: int = 100) -> List[float]:
    """
    Evaluate trained agent.
    
    Args:
        agent: Trained agent (Linear or DQN)
        env: Gymnasium environment
        n_episodes: Number of evaluation episodes
        
    Returns:
        List of episode returns
    """
    returns = []
    
    for _ in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0.0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.select_action(state, training=False)
            state, reward, done, truncated, _ = env.step(action)
            total_reward += reward
        
        returns.append(total_reward)
    
    return returns


def moving_average(data: List[float], window: int = 20) -> np.ndarray:
    """Calculate moving average."""
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')


# =============================================================================
# SECTION 6: VISUALIZATION FUNCTIONS
# =============================================================================

def plot_learning_curves(
    linear_returns: List[float],
    dqn_returns: List[float],
    save_path: str = None
):
    """
    Plot learning curves for both methods.
    
    Args:
        linear_returns: Episode returns for linear agent
        dqn_returns: Episode returns for DQN agent
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    episodes = range(1, len(linear_returns) + 1)
    
    ax.plot(episodes, linear_returns, alpha=0.3, color='blue', label='Linear (raw)')
    ax.plot(episodes, dqn_returns, alpha=0.3, color='red', label='DQN (raw)')
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Episode Return', fontsize=12)
    ax.set_title('Learning Curves: Linear vs DQN', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_smoothed_learning_curves(
    linear_returns: List[float],
    dqn_returns: List[float],
    window: int = 20,
    save_path: str = None
):
    """
    Plot smoothed learning curves.
    
    Args:
        linear_returns: Episode returns for linear agent
        dqn_returns: Episode returns for DQN agent
        window: Moving average window size
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Calculate moving averages
    linear_smooth = moving_average(linear_returns, window)
    dqn_smooth = moving_average(dqn_returns, window)
    
    # Plot raw data with low alpha
    ax.plot(range(1, len(linear_returns) + 1), linear_returns, 
            alpha=0.15, color='blue')
    ax.plot(range(1, len(dqn_returns) + 1), dqn_returns, 
            alpha=0.15, color='red')
    
    # Plot smoothed curves
    ax.plot(range(window, len(linear_returns) + 1), linear_smooth, 
            color='blue', linewidth=2, label=f'Linear (MA-{window})')
    ax.plot(range(window, len(dqn_returns) + 1), dqn_smooth, 
            color='red', linewidth=2, label=f'DQN (MA-{window})')
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Episode Return', fontsize=12)
    ax.set_title(f'Smoothed Learning Curves (Moving Average, window={window})', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_convergence(
    linear_returns: List[float],
    dqn_returns: List[float],
    convergence_threshold: float = 475.0,
    window: int = 50,
    save_path: str = None
):
    """
    Plot convergence with threshold line.
    
    Args:
        linear_returns: Episode returns for linear agent
        dqn_returns: Episode returns for DQN agent
        convergence_threshold: Success threshold
        window: Moving average window
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Calculate moving averages
    linear_smooth = moving_average(linear_returns, window)
    dqn_smooth = moving_average(dqn_returns, window)
    
    # Plot smoothed curves
    ax.plot(range(window, len(linear_returns) + 1), linear_smooth, 
            color='blue', linewidth=2, label=f'Linear (MA-{window})')
    ax.plot(range(window, len(dqn_returns) + 1), dqn_smooth, 
            color='red', linewidth=2, label=f'DQN (MA-{window})')
    
    # Convergence threshold line
    ax.axhline(y=convergence_threshold, color='green', linestyle='--', 
               linewidth=2, label=f'Convergence Threshold ({convergence_threshold})')
    
    # Find convergence points
    linear_converged = None
    dqn_converged = None
    
    for i, val in enumerate(linear_smooth):
        if val >= convergence_threshold:
            linear_converged = i + window
            break
    
    for i, val in enumerate(dqn_smooth):
        if val >= convergence_threshold:
            dqn_converged = i + window
            break
    
    # Mark convergence points
    if linear_converged:
        ax.axvline(x=linear_converged, color='blue', linestyle=':', alpha=0.7)
        ax.annotate(f'Linear converged\n@ ep {linear_converged}', 
                    xy=(linear_converged, convergence_threshold),
                    xytext=(linear_converged + 30, convergence_threshold - 50),
                    fontsize=9, color='blue',
                    arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7))
    
    if dqn_converged:
        ax.axvline(x=dqn_converged, color='red', linestyle=':', alpha=0.7)
        ax.annotate(f'DQN converged\n@ ep {dqn_converged}', 
                    xy=(dqn_converged, convergence_threshold),
                    xytext=(dqn_converged + 30, convergence_threshold + 20),
                    fontsize=9, color='red',
                    arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Episode Return', fontsize=12)
    ax.set_title('Convergence Analysis: Linear vs DQN', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 550])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_dqn_loss(losses: List[float], save_path: str = None):
    """
    Plot DQN training loss.
    
    Args:
        losses: List of loss values
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Subsample for readability
    step = max(1, len(losses) // 1000)
    subsampled = losses[::step]
    steps = range(0, len(losses), step)
    
    ax.plot(steps, subsampled, alpha=0.3, color='purple', label='Loss')
    
    # Smoothed loss
    window = min(100, len(subsampled) // 5)
    if window > 1:
        smooth_loss = moving_average(subsampled, window)
        ax.plot(range(window * step, len(losses), step)[:len(smooth_loss)], 
                smooth_loss, color='purple', linewidth=2, label=f'Smoothed (window={window})')
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title('DQN Training Loss', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_td_errors(td_errors: List[float], save_path: str = None):
    """
    Plot TD errors for linear agent.
    
    Args:
        td_errors: List of TD error values
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Subsample for readability
    step = max(1, len(td_errors) // 1000)
    subsampled = td_errors[::step]
    steps = range(0, len(td_errors), step)
    
    ax.plot(steps, subsampled, alpha=0.3, color='orange', label='|TD Error|')
    
    # Smoothed TD error
    window = min(100, len(subsampled) // 5)
    if window > 1:
        smooth_td = moving_average(subsampled, window)
        ax.plot(range(window * step, len(td_errors), step)[:len(smooth_td)], 
                smooth_td, color='orange', linewidth=2, label=f'Smoothed (window={window})')
    
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('|TD Error|', fontsize=12)
    ax.set_title('Linear Agent TD Error', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_comparison_summary(
    linear_returns: List[float],
    dqn_returns: List[float],
    linear_eval: List[float],
    dqn_eval: List[float],
    save_path: str = None
):
    """
    Create summary comparison plot.
    
    Args:
        linear_returns: Training returns for linear agent
        dqn_returns: Training returns for DQN agent
        linear_eval: Evaluation returns for linear agent
        dqn_eval: Evaluation returns for DQN agent
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Final performance distribution
    ax1 = axes[0, 0]
    ax1.boxplot([linear_eval, dqn_eval], labels=['Linear', 'DQN'])
    ax1.set_ylabel('Episode Return', fontsize=11)
    ax1.set_title('Final Performance Distribution (100 eval episodes)', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Learning speed comparison
    ax2 = axes[0, 1]
    window = 20
    linear_smooth = moving_average(linear_returns, window)
    dqn_smooth = moving_average(dqn_returns, window)
    ax2.plot(range(window, len(linear_returns) + 1), linear_smooth, 
             label='Linear', color='blue', linewidth=2)
    ax2.plot(range(window, len(dqn_returns) + 1), dqn_smooth, 
             label='DQN', color='red', linewidth=2)
    ax2.set_xlabel('Episode', fontsize=11)
    ax2.set_ylabel('Moving Average Return', fontsize=11)
    ax2.set_title('Learning Speed Comparison', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Variance analysis
    ax3 = axes[1, 0]
    linear_var = []
    dqn_var = []
    var_window = 50
    for i in range(var_window, len(linear_returns)):
        linear_var.append(np.std(linear_returns[i-var_window:i]))
        dqn_var.append(np.std(dqn_returns[i-var_window:i]))
    ax3.plot(range(var_window, len(linear_returns)), linear_var, 
             label='Linear', color='blue', linewidth=2)
    ax3.plot(range(var_window, len(dqn_returns)), dqn_var, 
             label='DQN', color='red', linewidth=2)
    ax3.set_xlabel('Episode', fontsize=11)
    ax3.set_ylabel('Std Dev (window=50)', fontsize=11)
    ax3.set_title('Learning Stability (Variance)', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Performance statistics table
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Calculate statistics
    stats_data = [
        ['Metric', 'Linear', 'DQN'],
        ['Mean Eval Return', f'{np.mean(linear_eval):.1f}', f'{np.mean(dqn_eval):.1f}'],
        ['Std Eval Return', f'{np.std(linear_eval):.1f}', f'{np.std(dqn_eval):.1f}'],
        ['Max Eval Return', f'{np.max(linear_eval):.1f}', f'{np.max(dqn_eval):.1f}'],
        ['Min Eval Return', f'{np.min(linear_eval):.1f}', f'{np.min(dqn_eval):.1f}'],
        ['Final 50-ep Avg', f'{np.mean(linear_returns[-50:]):.1f}', f'{np.mean(dqn_returns[-50:]):.1f}'],
        ['Training Variance', f'{np.mean(linear_var):.1f}', f'{np.mean(dqn_var):.1f}'],
    ]
    
    table = ax4.table(cellText=stats_data[1:], colLabels=stats_data[0],
                      loc='center', cellLoc='center',
                      colWidths=[0.4, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    
    # Style the table
    for i in range(len(stats_data[0])):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    ax4.set_title('Performance Statistics', fontsize=12, fontweight='bold', pad=20)
    
    plt.suptitle('Value Function Approximation: Comprehensive Comparison', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


# =============================================================================
# SECTION 7: MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function."""
    
    print("="*70)
    print("VALUE FUNCTION APPROXIMATION IN REINFORCEMENT LEARNING")
    print("Linear vs Neural Network (DQN) Approaches")
    print("="*70)
    
    # Configuration
    ENV_NAME = "CartPole-v1"
    N_EPISODES = 500
    PRINT_EVERY = 50
    N_EVAL_EPISODES = 100
    
    print(f"\nConfiguration:")
    print(f"  Environment: {ENV_NAME}")
    print(f"  Training Episodes: {N_EPISODES}")
    print(f"  Evaluation Episodes: {N_EVAL_EPISODES}")
    print(f"  Random Seed: {SEED}")
    
    # Create environment
    env = gym.make(ENV_NAME)
    env.reset(seed=SEED)
    
    print(f"\nEnvironment Details:")
    print(f"  State Space: {env.observation_space}")
    print(f"  Action Space: {env.action_space}")
    
    # =========================================================================
    # PART A: Linear Value Function Approximation
    # =========================================================================
    
    linear_agent, linear_returns, td_errors = train_linear_agent(
        env, n_episodes=N_EPISODES, print_every=PRINT_EVERY
    )
    
    # =========================================================================
    # PART B: DQN (Neural Network) Approximation
    # =========================================================================
    
    # Reset environment seed for fair comparison
    env.reset(seed=SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    
    dqn_agent, dqn_returns, dqn_losses = train_dqn_agent(
        env, n_episodes=N_EPISODES, print_every=PRINT_EVERY
    )
    
    # =========================================================================
    # EVALUATION
    # =========================================================================
    
    print("\n" + "="*60)
    print("EVALUATION PHASE")
    print("="*60)
    
    print(f"\nEvaluating Linear Agent ({N_EVAL_EPISODES} episodes)...")
    linear_eval = evaluate_agent(linear_agent, env, N_EVAL_EPISODES)
    print(f"  Mean Return: {np.mean(linear_eval):.2f} ± {np.std(linear_eval):.2f}")
    
    print(f"\nEvaluating DQN Agent ({N_EVAL_EPISODES} episodes)...")
    dqn_eval = evaluate_agent(dqn_agent, env, N_EVAL_EPISODES)
    print(f"  Mean Return: {np.mean(dqn_eval):.2f} ± {np.std(dqn_eval):.2f}")
    
    # =========================================================================
    # GENERATE PLOTS
    # =========================================================================
    
    print("\n" + "="*60)
    print("GENERATING PLOTS")
    print("="*60)
    
    # 1. Raw learning curves
    plot_learning_curves(
        linear_returns, dqn_returns,
        save_path=f"{RESULTS_DIR}01_learning_curves.png"
    )
    
    # 2. Smoothed learning curves
    plot_smoothed_learning_curves(
        linear_returns, dqn_returns, window=20,
        save_path=f"{RESULTS_DIR}02_smoothed_learning_curves.png"
    )
    
    # 3. Convergence plot
    plot_convergence(
        linear_returns, dqn_returns,
        convergence_threshold=475.0, window=50,
        save_path=f"{RESULTS_DIR}03_convergence_analysis.png"
    )
    
    # 4. DQN Loss curve
    plot_dqn_loss(
        dqn_losses,
        save_path=f"{RESULTS_DIR}04_dqn_loss.png"
    )
    
    # 5. TD Error curve (Linear)
    plot_td_errors(
        td_errors,
        save_path=f"{RESULTS_DIR}05_td_errors.png"
    )
    
    # 6. Comprehensive comparison
    plot_comparison_summary(
        linear_returns, dqn_returns,
        linear_eval, dqn_eval,
        save_path=f"{RESULTS_DIR}06_comparison_summary.png"
    )
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print("\n📊 PERFORMANCE COMPARISON")
    print("-" * 50)
    print(f"{'Metric':<30} {'Linear':>10} {'DQN':>10}")
    print("-" * 50)
    print(f"{'Mean Evaluation Return':<30} {np.mean(linear_eval):>10.1f} {np.mean(dqn_eval):>10.1f}")
    print(f"{'Std Evaluation Return':<30} {np.std(linear_eval):>10.1f} {np.std(dqn_eval):>10.1f}")
    print(f"{'Max Evaluation Return':<30} {np.max(linear_eval):>10.1f} {np.max(dqn_eval):>10.1f}")
    print(f"{'Final 50-ep Training Avg':<30} {np.mean(linear_returns[-50:]):>10.1f} {np.mean(dqn_returns[-50:]):>10.1f}")
    print("-" * 50)
    
    print("\n📁 Generated Files:")
    print(f"  • {RESULTS_DIR}01_learning_curves.png")
    print(f"  • {RESULTS_DIR}02_smoothed_learning_curves.png")
    print(f"  • {RESULTS_DIR}03_convergence_analysis.png")
    print(f"  • {RESULTS_DIR}04_dqn_loss.png")
    print(f"  • {RESULTS_DIR}05_td_errors.png")
    print(f"  • {RESULTS_DIR}06_comparison_summary.png")
    
    print("\n✅ Experiment completed successfully!")
    
    env.close()
    
    return {
        'linear_returns': linear_returns,
        'dqn_returns': dqn_returns,
        'linear_eval': linear_eval,
        'dqn_eval': dqn_eval,
        'td_errors': td_errors,
        'dqn_losses': dqn_losses
    }


if __name__ == "__main__":
    results = main()
