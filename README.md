# POST Chatbot & Contact Center — RL Case Routing v1.8

**Moataz Mansour** — CAS Advanced Machine Learning 2026

This project uses **Reinforcement Learning** to optimize **Swiss Post's contact center routing**. A DQN agent learns when and how to route calls to chatbots vs. human agents, minimizing costs while maintaining service quality.

---

## Objective

Can an RL agent learn optimal call routing for a dynamic contact center with stochastic demand?

1. Train DQN agents to make real-time routing decisions
2. Compare 8 policies: DQN variants + baselines (Random, Heuristic, Always-Bot, Always-Agent, Do-Nothing)
3. Evaluate on 50K real conversations against ground truth
4. Optimize hyperparameters with Optuna Bayesian search

---

## Project Structure

| File | Description |
|------|-------------|
| `4Chatbot_RL_Analysis.ipynb` | **Unified notebook** — all RL work in one place (v1.8, 71 cells) |
| `student-chatbot_data.csv` | ~1.7M conversations from Swiss POST (535 MB) |
| `README.md` | This report (v1.8) |
| `saved_models/` | Persisted trained agents (3 DQN models) |
| `_generate_pdf.py` | PDF report generator |
| `POST_Contact_Center_RL_Report_v1.7.pdf` | Previous PDF report |

---

## Theoretical Foundation: MDP

Every RL problem is a **Markov Decision Process** (Lecture 2): $\langle \mathcal{S}, \mathcal{A}, P, R, \gamma \rangle$

| MDP Component | Symbol | Our Implementation |
|---|---|---|
| **State space** | $\mathcal{S}$ | [queue, wait_time, agents, bot_cap, esc_rate, hour, demand] |
| **Action space** | $\mathcal{A}$ | {0:nothing, 1:route_bot, 2:route_L1, 3:escalate_L2, 4:add_agent} |
| **Transition** | $P(s' \mid s,a)$ | Deterministic: actions affect queue/capacity |
| **Reward** | $R(s,a)$ | Multi-factor: delay + throughput + bot resolution - cost |
| **Discount** | $\gamma$ | 0.99 (horizon ~100 steps) |

---

## Algorithm Selection — Course Alignment

| Algorithm | Course Lecture | Category | Key Idea |
|---|---|---|---|
| **DQN** | Lecture 10 | Value-based | $Q^*(s,a)$ with neural net + replay buffer |
| **PPO** | Lecture 13 | Policy Gradient | Clipped surrogate (future work) |
| **MaskablePPO** | Extension of L13 | Constrained PG | PPO + action masking (future work) |

### Why DQN and Not PPO/A2C?

| Factor | DQN (our choice) | PPO/A2C |
|---|---|---|
| Action space | Designed for discrete | Works but overhead |
| Sample efficiency | High (replay buffer) | Lower (on-policy) |
| Sorting Center evidence | DQN scored 1,819 | PPO collapsed to -6.5M |

> **Lesson from Sorting Center:** In our sister project (package sorting), PPO collapsed to "do nothing" with reward -6.5M, while DQN achieved 1,819. For discrete action problems, DQN's experience replay gives a significant advantage.

---

## Environment Implementations

| Environment Class | Purpose | Key Difference |
|---|---|---|
| `ContactCenterEnv` | Original training | Balanced reward function |
| `ContactCenterEnvBotBiased` | Bot-biased training | 5x bot bonus, 3x agent cost |
| `ContactCenterSim` | Visual simulation | No-intervention vs RL, 48h demo |

All share: 7-dim state, 5 discrete actions, Poisson arrivals, 200-step episodes (~8.3 days).

---

## RL Agent Hyperparameter Summary

| # | Agent | Algorithm | Type | LR | Discount | Eps Final | Expl.F | Network | Training |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Random Policy | Uniform Random | Baseline | -- | -- | -- | -- | -- | None |
| 2 | Always Bot | Fixed Strategy | Baseline | -- | -- | -- | -- | -- | None |
| 3 | Always Agent | Fixed Strategy | Baseline | -- | -- | -- | -- | -- | None |
| 4 | Do Nothing | Fixed Strategy | Baseline | -- | -- | -- | -- | -- | None |
| 5 | Heuristic | Rule-Based | Baseline | -- | -- | -- | -- | -- | Hand-coded |
| 6 | **Original DQN** | DQN (SB3) | RL | 5.00e-4 | 0.9900 | 0.050 | 0.400 | [64,64] | 150K (3-phase) |
| 7 | **Bot-Biased DQN** | DQN (SB3) | RL | 5.00e-4 | 0.9900 | 0.050 | 0.400 | [64,64] | 150K (3-phase) |
| 8 | **Optuna DQN** | DQN (SB3) | RL | 2.53e-4 | 0.9927 | 0.103 | 0.426 | [128,128] | 150K (3-phase) |

### DQN Neural Network Architecture

```
Input:  7 neurons (state) -> Hidden 1: 64/128 (ReLU) -> Hidden 2: 64/128 (ReLU) -> Output: 5 (Q-values)
```

### SB3 Algorithm Settings

| Setting | Value | Purpose |
|---|---|---|
| Policy | MlpPolicy | Feed-forward network |
| Replay buffer | 50,000 (uniform) | Experience replay |
| Exploration | Linear eps-decay | 1.0 -> eps_final |
| Target network | Hard copy every 250 | Stability |
| Gradient clipping | 10.0 (default) | Prevents explosion |
| Framework | PyTorch (SB3 >= 2.0) | GPU if available |

### Reward Function Comparison

| Component | Original DQN | Bot-Biased DQN | Change |
|---|---|---|---|
| Bot resolve bonus | +0.3/resolve | +1.5/resolve | 5x stronger |
| Route-to-bot bonus | None | +3.0 (action=1) | NEW |
| Agent staffing cost | -0.5/agent | -1.5/agent | 3x more |
| Smart inaction bonus | +4.0 | +1.0 | 4x weaker |

---

## Training: 3-Phase Curriculum

| Phase | Difficulty | Steps | Demand | Purpose |
|---|---|---|---|---|
| 1. Easy | 0.3 | 50,000 | 30% of real | Learn basic actions |
| 2. Medium | 0.6 | 50,000 | 60% of real | Queue management |
| 3. Hard | 1.0 | 50,000 | Full demand | Peak-hour mastery |
| **Total** | -- | **150,000** | -- | ~750 episodes |

---

## Results Summary

### Key Metrics

| Metric | Original DQN | Bot-Biased DQN | Optuna DQN | Best |
|---|---|---|---|---|
| Accuracy | 52.3% | **66.4%** | -- | Bot-Biased |
| Precision | 61.9% | **66.5%** | -- | Bot-Biased |
| Recall | 73.5% | **99.6%** | -- | Bot-Biased |
| F1 Score | 0.672 | **0.797** | -- | Bot-Biased |
| Bot Routing | 6.1% | **85.2%** | -- | Bot-Biased |
| Total Cost (sim) | 457 | 400 | **341** | Optuna |

### Multi-Run Statistical Evaluation (5 runs x 20 episodes)

Results show high variance (CV > 100%) due to stochastic Poisson demand patterns. This is expected in contact center simulation -- some runs encounter extreme peak hours. Relative ranking remains consistent: Bot-Biased achieves best customer metrics, Optuna achieves lowest cost.

### Optuna HPO Results

| Hyperparameter | Hand-Tuned | Optuna Best (#13) |
|---|---|---|
| Learning Rate | 5.00e-4 | 2.53e-4 |
| Discount | 0.9900 | 0.9927 |
| Epsilon Final | 0.050 | 0.103 |
| Exploration Frac | 0.400 | 0.426 |
| Network | [64, 64] | [128, 128] |

---

## Model Persistence

All trained models saved to `saved_models/` for reuse without retraining:

| Model | File | Size |
|---|---|---|
| Original DQN | `dqn_original.zip` | 100 KB |
| Bot-Biased DQN | `dqn_bot_biased.zip` | 100 KB |
| Optuna DQN | `dqn_optuna.zip` | 306 KB |

---

## Cost-Benefit Analysis

| Factor | Original DQN | Bot-Biased DQN | Optuna DQN |
|---|---|---|---|
| Operational cost | Baseline | -12% | **-25%** |
| Bot utilization | Low (6.1%) | **Very high (85.2%)** | Moderate |
| Queue control | **Best** | Good | Weakest |
| Customer wait | 13.4 min | **9.8 min** | 21.4 min |
| Best use case | Conservative | **Maximize bot** | **Minimize cost** |

---

## Course Alignment

| Course Topic | Implementation in This Project |
|---|---|
| **L2: MDP Formulation** | Contact center as MDP: 7-dim state, 5 actions, multi-factor reward |
| **L5: Q-Learning / TD** | DQN builds on Q-learning with neural network function approximation |
| **L10: DQN** (CartPole) | SB3 DQN with replay buffer, target network, epsilon-greedy |
| **L11-13: Policy Gradient** | Discussed why PPO/A2C less suitable for this discrete problem |
| **Hyperparameter tuning** | Optuna Bayesian search (15 trials, TPE sampler) |
| **Curriculum learning** | 3-phase training: Easy -> Medium -> Hard |
| **Reward shaping** | Bot-Biased variant: 5x bot bonus, 3x agent cost |
| **Evaluation** | Real-data eval (50K), confusion matrices, multi-run averaging |
| **Model persistence** | Save/load all trained agents for reproducibility |
| **Sister project** | Same RL approach validated in Sorting Center project |

---

## Connection to Sorting Center Project

| Aspect | Sorting Center | Chatbot Contact Center |
|---|---|---|
| Domain | Package sorting | Call routing |
| Best algorithm | DQN from scratch (1,819) | DQN SB3 (bot-biased, F1=0.797) |
| Actions | Add/remove chutes, reroute | Route bot/agent, add agent |
| Key insight | Action masking prevents waste | Reward shaping steers behavior |
| Shared pattern | Strategic inaction | Strategic inaction |
| Curriculum | 3-phase | 3-phase |

---

## Future Work

| Current Limitation | Potential Extension |
|---|---|
| DQN only | Add PPO, A2C, MaskablePPO (as in Sorting Center) |
| No action masking | MaskablePPO to prevent invalid actions |
| Single-run training | Multiple training seeds for robustness |
| Simulated environment | Connect to live POST data feed |
| Fixed reward weights | Multi-objective optimization (Pareto front) |
| No RLHF | Use false positives to train chatbot (Use Case 2) |

---

## Notebook Cell Map

| Cells | Part | Content |
|---|---|---|
| 1-2 | Header | Title, component table, use cases |
| 3-7 | Parts 1-2 | Imports, data loading, filtering |
| 8-11 | Parts 2-3 | Feature engineering, sim_states |
| 12-16 | Parts 3-4 | EDA visualizations (4 charts) |
| 17-18 | Part 4 | Simulation states from real data |
| 19-20 | Part 5 | MDP formulation + course alignment |
| 21-22 | Part 6 | ContactCenterEnv implementation |
| 23-27 | Parts 6-7 | DQN training with curriculum |
| 28-31 | Parts 8-9 | Baselines, results dashboard |
| 32 | Part 10 | **Conclusions & Key Findings** |
| 33-39 | Parts 11-12 | Simulation demos, animation |
| 40-41 | Part 13 | Evaluation methodology |
| 42-51 | Part 13 | Real data evaluation (50K sample) |
| 52-56 | Part 14 | Bot-biased RL + comparison |
| 57-59 | Part 15 | KPI framework |
| 60-65 | Part 16 | Optuna HPO + 3-model comparison |
| 66-67 | **Part 17 NEW** | **Model save/load** |
| 68-69 | **Part 18 NEW** | **Multi-run statistical evaluation** |
| 70-71 | Part 12 | Agent hyperparameter summary |

---

## Dependencies

| Package | Purpose |
|---|---|
| Python 3.14.4 | Runtime |
| pandas | Data manipulation |
| numpy | Numerical computing |
| matplotlib | Visualization |
| seaborn | Statistical plots |
| gymnasium | RL environment API |
| stable-baselines3 | DQN implementation |
| sb3-contrib | Extended RL algorithms |
| scikit-learn | Metrics, confusion matrix |
| optuna | Bayesian HPO |

---

## Version History

| Version | Date | Changes |
|---|---|---|
| v1.0 | May 2026 | Initial notebook with Original DQN (54 cells) |
| v1.1 | May 2026 | Added Bot-Biased DQN + reward shaping |
| v1.2 | May 2026 | Added evaluation against real data (50K) |
| v1.3 | May 2026 | Added KPI framework + dashboards |
| v1.4 | May 2026 | Added Optuna HPO + 3-model comparison |
| v1.5 | May 2026 | Added agent hyperparameter summary |
| v1.6 | May 2026 | Generated first PDF, added HP tables |
| v1.7 | May 2026 | Comprehensive README rewrite, PDF v1.7 |
| **v1.8** | **May 2026** | **Course alignment, MDP theory, model save/load, multi-run eval, Sorting Center comparison, Future Work, upgraded conclusions (71 cells)** |

---

*Report generated from notebook `4Chatbot_RL_Analysis.ipynb` — Swiss POST Contact Center RL Analysis*
*Course: CAS AML 2026 — Module 6*
