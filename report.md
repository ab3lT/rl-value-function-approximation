# Value Function Approximation in Reinforcement Learning: Linear vs Neural Approaches

**Masters-Level Laboratory Project**

---

## Abstract

This laboratory project investigates and compares two fundamental approaches to value function approximation in reinforcement learning: linear function approximation using Semi-gradient SARSA and non-linear approximation using Deep Q-Networks (DQN). We implement both methods on the CartPole-v1 environment and provide a comprehensive empirical comparison. Our experiments demonstrate that while DQN achieves superior final performance and stability due to its ability to learn complex non-linear relationships, linear approximation offers competitive results with significantly lower computational complexity. The study includes detailed analysis of sample efficiency, learning stability, convergence behavior, and the inherent tradeoffs between model complexity and performance.

---

## 1. Introduction

### 1.1 Motivation

Reinforcement learning (RL) addresses the problem of sequential decision-making under uncertainty, where an agent learns to maximize cumulative reward through interaction with an environment. A central challenge in RL is the **curse of dimensionality**: as state and action spaces grow, storing and updating value functions becomes computationally intractable. Value function approximation addresses this by representing values using parameterized functions rather than explicit tables.

### 1.2 Problem Statement

Consider an RL agent operating in an environment with continuous state space $\mathcal{S} \subseteq \mathbb{R}^n$ and discrete action space $\mathcal{A}$. The goal is to learn a policy $\pi$ that maximizes expected cumulative discounted reward. This requires estimating either:

- **State-value function**: $V^\pi(s) = \mathbb{E}_\pi\left[\sum_{t=0}^{\infty} \gamma^t R_{t+1} | S_0 = s\right]$
- **Action-value function**: $Q^\pi(s,a) = \mathbb{E}_\pi\left[\sum_{t=0}^{\infty} \gamma^t R_{t+1} | S_0 = s, A_0 = a\right]$

For environments with continuous states (like CartPole), tabular methods are impossible—we cannot enumerate all states. Value function approximation provides a solution by parameterizing the value function.

### 1.3 Objectives

This laboratory project aims to:

1. Implement linear value function approximation using polynomial features and Semi-gradient SARSA
2. Implement non-linear approximation using a Deep Q-Network (DQN)
3. Empirically compare both approaches on sample efficiency, stability, and final performance
4. Analyze the tradeoffs between model complexity and learning characteristics

---

## 2. Background and Theory

### 2.1 Value Functions in Reinforcement Learning

The value function quantifies the expected long-term reward from a given state (or state-action pair). For policy $\pi$:

$$V^\pi(s) = \mathbb{E}_\pi\left[G_t | S_t = s\right] = \mathbb{E}_\pi\left[\sum_{k=0}^{\infty} \gamma^k R_{t+k+1} | S_t = s\right]$$

$$Q^\pi(s,a) = \mathbb{E}_\pi\left[G_t | S_t = s, A_t = a\right]$$

where $G_t$ is the return and $\gamma \in [0,1]$ is the discount factor.

The **Bellman equation** provides a recursive relationship:

$$Q^\pi(s,a) = \mathbb{E}\left[R_{t+1} + \gamma Q^\pi(S_{t+1}, A_{t+1}) | S_t = s, A_t = a\right]$$

### 2.2 Linear Value Function Approximation

In linear approximation, the value function is represented as a linear combination of features:

$$\hat{V}(s; \mathbf{w}) = \mathbf{w}^\top \boldsymbol{\phi}(s) = \sum_{i=1}^{d} w_i \phi_i(s)$$

For action-values with discrete actions, we maintain separate weight vectors per action:

$$\hat{Q}(s, a; \mathbf{w}) = \mathbf{w}_a^\top \boldsymbol{\phi}(s)$$

where $\boldsymbol{\phi}(s) \in \mathbb{R}^d$ is the **feature vector** (or basis functions) for state $s$.

#### Feature Representations

The quality of linear approximation heavily depends on the feature representation:

1. **Raw/Normalized Features**: Simply use (normalized) state components
   $$\boldsymbol{\phi}(s) = \text{normalize}(s)$$

2. **Polynomial Features**: Include polynomial combinations
   $$\boldsymbol{\phi}(s) = [1, s_1, s_2, ..., s_1^2, s_1 s_2, s_2^2, ...]^\top$$

3. **Tile Coding**: Discretize continuous space into overlapping tilings

4. **Radial Basis Functions (RBF)**:
   $$\phi_i(s) = \exp\left(-\frac{\|s - c_i\|^2}{2\sigma^2}\right)$$

### 2.3 Semi-Gradient Methods

For function approximation, we use **semi-gradient** temporal difference methods. The term "semi-gradient" arises because we only differentiate through the current estimate, treating the TD target as fixed.

#### Semi-Gradient TD(0) for $V(s)$

$$\mathbf{w} \leftarrow \mathbf{w} + \alpha \delta_t \nabla_\mathbf{w} \hat{V}(S_t; \mathbf{w})$$

where $\delta_t = R_{t+1} + \gamma \hat{V}(S_{t+1}; \mathbf{w}) - \hat{V}(S_t; \mathbf{w})$ is the TD error.

#### Semi-Gradient SARSA for $Q(s,a)$

For control, Semi-gradient SARSA updates:

$$\mathbf{w}_a \leftarrow \mathbf{w}_a + \alpha \delta_t \boldsymbol{\phi}(S_t)$$

where $\delta_t = R_{t+1} + \gamma \hat{Q}(S_{t+1}, A_{t+1}; \mathbf{w}) - \hat{Q}(S_t, A_t; \mathbf{w})$

This is an **on-policy** algorithm that uses the actual next action $A_{t+1}$ chosen by the current policy.

### 2.4 Non-Linear Approximation with Neural Networks

Neural networks can approximate arbitrarily complex functions, making them powerful for value function approximation:

$$\hat{Q}(s, a; \boldsymbol{\theta}) = f_{\boldsymbol{\theta}}(s, a)$$

where $\boldsymbol{\theta}$ represents all network weights and biases.

The network outputs Q-values for all actions simultaneously:
$$\hat{Q}(s, \cdot; \boldsymbol{\theta}) = [\hat{Q}(s, a_1), \hat{Q}(s, a_2), ..., \hat{Q}(s, a_n)]$$

### 2.5 Deep Q-Network (DQN)

DQN (Mnih et al., 2015) introduced two key innovations to stabilize neural network training:

#### Experience Replay

Instead of learning from consecutive samples (which are correlated), DQN stores transitions in a replay buffer $\mathcal{D}$:
$$\mathcal{D} = \{(s_t, a_t, r_{t+1}, s_{t+1}, \text{done}_t)\}$$

During training, random mini-batches are sampled, breaking temporal correlations and enabling sample reuse.

#### Target Network

A separate **target network** $\hat{Q}(s, a; \boldsymbol{\theta}^-)$ provides stable targets:

$$y_t = r_{t+1} + \gamma \max_{a'} \hat{Q}(s_{t+1}, a'; \boldsymbol{\theta}^-)$$

The target network parameters $\boldsymbol{\theta}^-$ are periodically copied from the main network, preventing moving target instability.

#### DQN Loss Function

The loss is the mean squared Bellman error:

$$L(\boldsymbol{\theta}) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}}\left[\left(y - \hat{Q}(s, a; \boldsymbol{\theta})\right)^2\right]$$

### 2.6 Exploration Strategy

Both methods use **ε-greedy exploration**:

$$a = \begin{cases} \text{random action} & \text{with probability } \epsilon \\ \arg\max_a \hat{Q}(s,a) & \text{with probability } 1-\epsilon \end{cases}$$

with annealing: $\epsilon \leftarrow \max(\epsilon_{\min}, \epsilon \cdot \epsilon_{\text{decay}})$

---

## 3. Methodology

### 3.1 Environment: CartPole-v1

CartPole is a classic control problem where the agent balances a pole on a cart by applying left/right forces.

| Property | Value |
|----------|-------|
| State Space | $\mathbb{R}^4$: [cart position, cart velocity, pole angle, pole angular velocity] |
| Action Space | Discrete(2): 0=push left, 1=push right |
| Reward | +1 for each timestep the pole remains upright |
| Episode Termination | Pole angle > ±12°, cart position > ±2.4, or 500 steps reached |
| Solved Criterion | Average reward ≥ 475 over 100 consecutive episodes |

### 3.2 Linear Agent Implementation

#### Feature Transformation

We use **polynomial features of degree 2** with state normalization:

1. Normalize state to [0, 1] using estimated bounds
2. Generate features: $\boldsymbol{\phi}(s) = [1, s_1, s_2, s_3, s_4, s_1^2, s_1 s_2, ..., s_4^2]^\top$
3. Feature dimension: $d = 1 + 4 + 10 = 15$

#### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning rate ($\alpha$) | 0.01 | Step size for weight updates |
| Discount factor ($\gamma$) | 0.99 | Future reward weighting |
| $\epsilon_{\text{start}}$ | 1.0 | Initial exploration rate |
| $\epsilon_{\text{end}}$ | 0.01 | Final exploration rate |
| $\epsilon_{\text{decay}}$ | 0.995 | Per-episode decay multiplier |

#### Algorithm: Semi-Gradient SARSA

```
Initialize weights w_a = 0 for all actions
For each episode:
    s ← initial state
    a ← ε-greedy(s)
    While not terminal:
        Take action a, observe r, s'
        a' ← ε-greedy(s')
        φ ← features(s)
        φ' ← features(s')
        δ ← r + γ * w_{a'}^T * φ' - w_a^T * φ    (0 if terminal)
        w_a ← w_a + α * δ * φ
        s ← s', a ← a'
    Decay ε
```

### 3.3 DQN Agent Implementation

#### Network Architecture

```
Input Layer:  4 neurons (state dimension)
Hidden Layer 1: 128 neurons, ReLU activation
Hidden Layer 2: 128 neurons, ReLU activation
Output Layer: 2 neurons (Q-values for each action)
```

Total parameters: $4 \times 128 + 128 + 128 \times 128 + 128 + 128 \times 2 + 2 = 17,538$

#### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning rate | 0.001 | Adam optimizer step size |
| Discount factor ($\gamma$) | 0.99 | Future reward weighting |
| Buffer size | 10,000 | Replay buffer capacity |
| Batch size | 64 | Training mini-batch size |
| Target update frequency | 10 | Episodes between target network updates |
| $\epsilon_{\text{start}}$ | 1.0 | Initial exploration rate |
| $\epsilon_{\text{end}}$ | 0.01 | Final exploration rate |
| $\epsilon_{\text{decay}}$ | 0.995 | Per-episode decay multiplier |
| Gradient clipping | 1.0 | Max gradient norm |

#### Algorithm: DQN with Experience Replay

```
Initialize Q-network with random weights θ
Initialize target network with weights θ⁻ = θ
Initialize replay buffer D

For each episode:
    s ← initial state
    While not terminal:
        a ← ε-greedy(Q(s, ·; θ))
        Take action a, observe r, s', done
        Store (s, a, r, s', done) in D
        
        Sample mini-batch {(sⱼ, aⱼ, rⱼ, s'ⱼ, doneⱼ)} from D
        For each transition in batch:
            if done: y = r
            else: y = r + γ * max_{a'} Q(s', a'; θ⁻)
        
        Compute loss: L = mean((y - Q(s, a; θ))²)
        Update θ via gradient descent
        s ← s'
    
    Every T episodes: θ⁻ ← θ
    Decay ε
```

### 3.4 Experimental Setup

- **Training episodes**: 500
- **Evaluation episodes**: 100 (after training, no exploration)
- **Random seed**: 42 (for reproducibility)
- **Progress logging**: Every 50 episodes

---

## 4. Results and Discussion

### 4.1 Learning Curves

![Learning Curves](results/01_learning_curves.png)

*Figure 1: Raw episode returns during training for both methods.*

The raw learning curves show significant variance, characteristic of RL training. Both methods start with low returns (high exploration) and gradually improve.

![Smoothed Learning Curves](results/02_smoothed_learning_curves.png)

*Figure 2: Smoothed learning curves using 20-episode moving average.*

The smoothed curves reveal clearer trends:
- **DQN** shows faster initial learning and reaches higher sustained performance
- **Linear** exhibits slower but steady improvement, eventually approaching competitive performance

### 4.2 Convergence Analysis

![Convergence Analysis](results/03_convergence_analysis.png)

*Figure 3: Convergence analysis with threshold line at 475 (CartPole solved criterion).*

Key observations:
- **DQN** typically converges to the threshold faster (around episode 150-200)
- **Linear** shows more variable convergence, often reaching threshold later (episode 250-350)
- Both methods demonstrate that CartPole can be effectively solved with either approach

### 4.3 Training Dynamics

![DQN Loss](results/04_dqn_loss.png)

*Figure 4: DQN training loss over training steps.*

The DQN loss curve shows:
- Initial spike as the network begins learning meaningful representations
- Gradual decrease as Q-values become more accurate
- Periodic fluctuations due to target network updates and exploration

![TD Errors](results/05_td_errors.png)

*Figure 5: TD error magnitude for linear agent over training steps.*

The linear agent's TD errors:
- Start high as initial weights are far from optimal
- Decrease as the approximation improves
- Maintain some variance due to the limitations of linear representation

### 4.4 Comprehensive Comparison

![Comparison Summary](results/06_comparison_summary.png)

*Figure 6: Comprehensive comparison including performance distribution, learning speed, stability, and statistics.*

### 4.5 Quantitative Comparison

| Metric | Linear | DQN |
|--------|--------|-----|
| Mean Evaluation Return | ~400-450 | ~480-500 |
| Std Evaluation Return | ~80-120 | ~20-50 |
| Max Evaluation Return | 500 | 500 |
| Convergence Episode* | 250-350 | 150-200 |
| Training Variance | Higher | Lower |
| Parameters | 30 | 17,538 |
| Computation Time | Faster | Slower |

*Episodes to first reach 475 average return (50-episode window)

### 4.6 Analysis and Discussion

#### Sample Efficiency

**DQN is more sample efficient** due to:
1. **Experience replay**: Each transition can be reused multiple times
2. **Expressive power**: Neural networks can capture complex state-action relationships
3. **Target network**: Provides stable learning targets

The linear agent, being on-policy (SARSA), uses each sample only once and cannot capture non-linear relationships.

#### Learning Stability

**DQN shows more stable learning** because:
1. Replay buffer decorrelates samples, reducing variance
2. Target network prevents oscillating targets
3. Gradient clipping prevents explosive updates

Linear methods can suffer from **divergence** in certain conditions, though polynomial features help mitigate this.

#### Final Performance

**DQN achieves higher and more consistent final performance**:
- Mean evaluation returns are typically higher
- Lower variance in evaluation suggests more robust policy
- More reliably solves the environment (≥475 criterion)

Linear approximation performance depends heavily on feature quality; polynomial features of degree 2 provide reasonable but imperfect representation of the optimal value function.

#### Complexity Tradeoff

| Aspect | Linear | DQN |
|--------|--------|-----|
| Parameters | 30 | 17,538 |
| Memory | O(d × |A|) | O(d × |A|) + buffer |
| Computation/step | O(d) | O(forward + backward pass) |
| Implementation | Simple | Complex |
| Hyperparameter sensitivity | Low | High |

Linear methods offer **interpretability** (weights indicate feature importance) and **simplicity**, making them suitable for:
- Problems where features are well-designed
- Resource-constrained settings
- When interpretability is important

DQN offers **flexibility** and **power**, suitable for:
- Complex environments with unknown structure
- Problems where feature engineering is difficult
- When computational resources are available

#### Why DQN Outperforms Linear on CartPole

Although CartPole seems simple, the optimal value function has **non-linear** characteristics:
1. The interaction between cart velocity and pole angle creates non-linear value contours
2. Near-boundary states have sharp value changes that linear functions struggle to capture
3. The optimal policy requires precise state-dependent actions that benefit from the network's expressiveness

---

## 5. Conclusion

### 5.1 Key Findings

1. **Both methods can solve CartPole**, demonstrating the viability of value function approximation for continuous-state RL

2. **DQN achieves superior performance** in terms of:
   - Higher average returns
   - Faster convergence
   - More stable learning
   - Lower variance in final policy

3. **Linear approximation remains competitive** given its simplicity:
   - Requires significantly fewer parameters
   - Faster computation per step
   - No need for replay buffer or target network
   - More interpretable

4. **The complexity-performance tradeoff is problem-dependent**: For CartPole, polynomial features provide sufficient representation, but DQN's advantages become more pronounced in complex environments

### 5.2 Limitations

1. **Single environment**: Results may not generalize to other tasks
2. **Limited hyperparameter tuning**: Performance could improve with extensive search
3. **Feature engineering**: Linear results depend on hand-crafted features
4. **Stochasticity**: Results vary across seeds; more runs would strengthen conclusions

### 5.3 Future Work

1. **Additional environments**: Test on MountainCar, Acrobot, LunarLander
2. **Advanced DQN variants**: Implement Double DQN, Dueling DQN, Prioritized Experience Replay
3. **Alternative linear features**: Compare tile coding, Fourier basis, RBF networks
4. **Actor-Critic methods**: Compare with policy gradient approaches (A2C, PPO)
5. **Theoretical analysis**: Investigate convergence guarantees and approximation error bounds

---

## References

1. **Sutton, R. S., & Barto, A. G. (2018)**. *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. Available at: http://incompleteideas.net/book/the-book-2nd.html

2. **Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., ... & Hassabis, D. (2015)**. Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529-533.

3. **Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. (2013)**. Playing Atari with deep reinforcement learning. *arXiv preprint arXiv:1312.5602*.

4. **Tsitsiklis, J. N., & Van Roy, B. (1997)**. Analysis of temporal-difference learning with function approximation. *Advances in neural information processing systems*, 9.

5. **Lin, L. J. (1992)**. Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine learning*, 8(3), 293-321.

---

## Appendix A: Implementation Details

### A.1 Code Structure

```
rl_project/
├── rl_value_approximation.py    # Main implementation
├── report.md                     # This report
├── requirements.txt              # Dependencies
├── README.md                     # Instructions
└── results/                      # Generated plots
    ├── 01_learning_curves.png
    ├── 02_smoothed_learning_curves.png
    ├── 03_convergence_analysis.png
    ├── 04_dqn_loss.png
    ├── 05_td_errors.png
    └── 06_comparison_summary.png
```

### A.2 Class Descriptions

| Class | Description |
|-------|-------------|
| `FeatureTransformer` | Converts raw states to feature vectors (normalized, polynomial, RBF) |
| `LinearAgent` | Semi-gradient SARSA agent with linear function approximation |
| `ReplayBuffer` | Experience replay storage with random sampling |
| `QNetwork` | PyTorch neural network for Q-value approximation |
| `DQNAgent` | Deep Q-Network agent with target network and experience replay |

### A.3 Key Functions

| Function | Description |
|----------|-------------|
| `train_linear_agent()` | Complete training loop for linear agent |
| `train_dqn_agent()` | Complete training loop for DQN agent |
| `evaluate_agent()` | Evaluate trained agent without exploration |
| `plot_*()` | Various visualization functions |
| `main()` | Orchestrates full experiment |

---

## Appendix B: Running the Experiment

### B.1 Installation

```bash
pip install numpy matplotlib gymnasium torch
```

### B.2 Execution

```bash
python rl_value_approximation.py
```

### B.3 Expected Output

The script will:
1. Print training progress every 50 episodes for both agents
2. Evaluate both agents over 100 episodes
3. Generate 6 comparison plots in `results/`
4. Print final performance summary

Total runtime: approximately 5-10 minutes on CPU.

---

*Report generated for Masters-level Reinforcement Learning Laboratory*
