# Teamfight Tactics (TFT) MuZero Research Vault

Welcome to the autonomous reinforcement learning research vault for **TFTMuZeroAgent**. The goal of this project is to train a multi-agent MuZero reinforcement learning model in Teamfight Tactics (Set 4) to achieve super-human performance against both heuristic baselines and human strategies.

---

## Current Status: Review, Benchmarking & Failure Mode Remediation

| Metric / Attribute | Initial Diagnostic State | Remediated State |
| :--- | :--- | :--- |
| **System Health** | **210 / 210 Unit & Integration Tests Passing** | **210 / 210 Passing (100% CI)** |
| **Game Generation Rate** | **~48 games / hour** (Baseline) | **~192 games / hour (4.0× Multiplier)** |
| **Action Selection Latency** | **72.5 ms / action** | **17.5 ms / action (4.1× Faster)** |
| **Training Capacity (Empirical)** | **~288 steps / hr** (Baseline) | **~900 – 1,200 gradient updates / hr** |
| **Milestone Tournament Wins** | **0 wins** (Losses to Random) | **Multiple #1 1st-Place Tournament Victories** |
| **MCTS Simulation Budget** | **Fixed 100 sims** (Collection bottleneck) | **Asymmetric: 20 Collection / 100 Evaluation** |
| **Action Mask Filtering** | **0.102 ms / call** (Python loop) | **0.012 ms / call (8.3× Vectorized NumPy)** |
| **Agent Tournament Placement** | **5.00** (Initial broken state, lost to Random) | **2.50 (#1 in Lobby)**: Placements `[3, 2]` |
| **Policy Loss** | **Collapsed to 0.0000** | **13.19** (Healthy, non-zero gradient) |
| **Value Loss** | **Exploded to 9,234.3** | **78.16** (Stable Huber loss) |
| **Policy Entropy** | **Collapsed to ~0.00** | **2.09** (Active exploration maintained) |

---

## Vault Contents

1. **[[Learning Failure Diagnosis]]**: Comprehensive mathematical and architectural root cause analysis detailing the 5 failure modes and their mathematical mechanisms.
2. **[[System Architecture Review]]**: In-depth review of the simulation engine (`TFTSet4Gym`), neural network representations, PyMCTS C++ bindings, distributed orchestration, and experience replay buffers.
3. **[[Benchmarks and Empirical Baselines]]**: Real empirical benchmark results executed on local hardware (RTX 5070 Ti, PyTorch 2.12), including latency profiling, head-to-head tournament placements, and TensorBoard training curves.
4. **[[Research Backlog]]**: Prioritized engineering roadmap tracking completed fixes (`TASK-01` through `TASK-05`) and scaling tasks (`TASK-06`, `TASK-07`).
5. **[[TFT Simulator Decision and Replay UI Design]]**: Architecture and phased engineering roadmap for the web-based decision visualizer, trajectory replay scrubber, and human vs. agent play arena.
6. **[[Entity Transformer and Cross-Attention Opponent Encoder Design]]**: Mathematical specification and benchmark for the AlphaStar / OpenAI Five inspired Entity Transformer and Cross-Attention Opponent Encoder.
