# Teamfight Tactics (TFT) MuZero Research Vault

Welcome to the autonomous reinforcement learning research vault for **TFTMuZeroAgent**. The goal of this project is to train a multi-agent MuZero reinforcement learning model in Teamfight Tactics (Set 4) to achieve super-human performance against both heuristic baselines and human strategies.

---

## Current Status: Review, Benchmarking & Failure Mode Remediation

| Metric / Attribute | Initial Diagnostic State | Remediated State |
| :--- | :--- | :--- |
| **System Health** | **210 / 210 Unit & Integration Tests Passing** | **210 / 210 Passing (100% CI)** |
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
