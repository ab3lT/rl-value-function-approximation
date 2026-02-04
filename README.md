# Value Function Approximation in Reinforcement Learning

## Masters-Level Laboratory Project

This project implements and compares two fundamental approaches to value function approximation in reinforcement learning:

1. **Linear Function Approximation** (Semi-gradient SARSA with polynomial features)
2. **Non-linear Function Approximation** (Deep Q-Network / DQN)

Both methods are evaluated on the **CartPole-v1** environment from Gymnasium.

---

## 📁 Project Structure

```
rl_project/
├── rl_value_approximation.py   # Complete implementation (runnable)
├── report.md                    # Detailed written report (LaTeX-ready Markdown)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── results/                     # Generated plots (created after running)
    ├── 01_learning_curves.png
    ├── 02_smoothed_learning_curves.png
    ├── 03_convergence_analysis.png
    ├── 04_dqn_loss.png
    ├── 05_td_errors.png
    └── 06_comparison_summary.png
```

---

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install numpy matplotlib gymnasium torch
```

### Step 2: Run the Experiment

```bash
python rl_value_approximation.py
```

### Step 3: View Results

- **Plots**: Check the `results/` directory
- **Report**: Open `report.md` in any Markdown viewer

---

## 📊 Generated Plots

| Plot | Description |
|------|-------------|
| `01_learning_curves.png` | Raw episode returns for both methods |
| `02_smoothed_learning_curves.png` | Moving average (window=20) learning curves |
| `03_convergence_analysis.png` | Convergence with 475 threshold line |
| `04_dqn_loss.png` | DQN training loss over steps |
| `05_td_errors.png` | Linear agent TD error magnitude |
| `06_comparison_summary.png` | Comprehensive 4-panel comparison |

---

## 🧪 Experiment Configuration

| Parameter | Value |
|-----------|-------|
| Environment | CartPole-v1 |
| Training Episodes | 500 |
| Evaluation Episodes | 100 |
| Random Seed | 42 |

### Linear Agent Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning Rate | 0.01 |
| Discount Factor (γ) | 0.99 |
| ε-start | 1.0 |
| ε-end | 0.01 |
| ε-decay | 0.995 |
| Features | Polynomial (degree 2) |

### DQN Agent Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning Rate | 0.001 |
| Discount Factor (γ) | 0.99 |
| ε-start | 1.0 |
| ε-end | 0.01 |
| ε-decay | 0.995 |
| Buffer Size | 10,000 |
| Batch Size | 64 |
| Target Update Frequency | 10 episodes |
| Network Architecture | 4 → 128 → 128 → 2 |

---

## 📝 Implementation Highlights

### Linear Agent (Part A)

- **Algorithm**: Semi-gradient SARSA
- **Features**: Polynomial features (degree 2) with state normalization
- **Feature dimension**: 15 (1 bias + 4 linear + 10 quadratic)
- **Update rule**: `w_a ← w_a + α * δ * φ(s)`

### DQN Agent (Part B)

- **Algorithm**: Deep Q-Network
- **Network**: 2-layer MLP with ReLU activations
- **Experience Replay**: Buffer size 10,000, batch size 64
- **Target Network**: Updated every 10 episodes
- **Optimization**: Adam with gradient clipping

---

## 📈 Expected Results

After running the experiment, you should observe:

1. **DQN typically outperforms Linear** in terms of:
   - Higher average returns (~480-500 vs ~400-450)
   - Faster convergence (episode ~150-200 vs ~250-350)
   - Lower variance in final policy

2. **Linear approximation remains competitive** considering:
   - Much simpler implementation
   - Fewer parameters (30 vs 17,538)
   - Faster computation per step

---

## 🔧 Customization

### Change Environment

Edit `ENV_NAME` in the `main()` function:

```python
ENV_NAME = "MountainCar-v0"  # or "LunarLander-v2"
```

### Modify Hyperparameters

Edit parameters in `train_linear_agent()` or `train_dqn_agent()`:

```python
agent = DQNAgent(
    env=env,
    hidden_dims=[256, 256],  # Larger network
    learning_rate=0.0005,     # Lower learning rate
    buffer_size=50000,        # Larger buffer
    batch_size=128            # Larger batches
)
```

### Change Feature Type (Linear Agent)

```python
transformer = FeatureTransformer(
    env, 
    feature_type="rbf",  # Options: "normalized", "polynomial", "rbf"
    degree=3              # For polynomial features
)
```

---

## 📚 References

1. Sutton & Barto (2018). *Reinforcement Learning: An Introduction*
2. Mnih et al. (2015). *Human-level control through deep reinforcement learning*

---

## 📧 Notes

- **Runtime**: ~5-10 minutes on CPU
- **GPU**: Automatically used if available (via PyTorch)
- **Reproducibility**: Seeded with SEED=42

For questions about the implementation, refer to the detailed comments in `rl_value_approximation.py`.
