# Teamfight Tactics (TFT) MuZero Agent

[![Python 3.13t](https://img.shields.io/badge/python-3.13t%20(free--threaded)-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20AMP-orange.svg)](https://pytorch.org/)
[![PettingZoo](https://img.shields.io/badge/Environment-PettingZoo%20ParallelEnv-brightgreen.svg)](https://pettingzoo.farama.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A high-performance Reinforcement Learning architecture for mastering **Teamfight Tactics (TFT) Set 4: Fates**. Powered by an AlphaZero/MuZero formulation with autoregressive conditioned action heads, entity-aware spatial attention, Prioritized Fictitious Self-Play (PFSP) historical leagues, and a browser-based Decision & Replay Arena.

---

## Highlights & Recent Breakthroughs

- **Browser Decision Visualizer & Replay Arena**: Zero-dependency pure-Python Web UI (`ui/server.py`) serving an interactive auto-chess dashboard at `http://localhost:8000`:
  - **Replay Scrubber**: Random-access timeline scrubbing across saved matches with 8-player seat inspection.
  - **Live Play Arena**: Play live against trained MuZero models with click-to-buy shop cards and hotkeys (`1–5` to buy, `D` to reroll, `F` to level, `Space` to battle).
  - **Tournament Match Auto-Saver**: Automatically records top-podium finishes to `./replays/` for visual analysis.
- **SOTA Policy Architecture**:
  - **Autoregressive Type Conditioning**: Decomposed 81-dimensional policy space (`[7, 37, 37]`) into type selection $\to$ type context projection $\to$ conditioned argument heads.
  - **Entity-Aware Spatial Coordinate Attention**: Learned query-key dot-product attention over the 28 board hexes and 9 bench slots for spatial generalization.
  - **Full Action Type 6 (Item Assignment)**: Integrated item placement from bench to units with 1-to-1 ground-truth occupancy masking.
  - **Action-Gated Policy Loss Masking** (*Huang & Ontañón, 2022*): Zero-loss gating on target heads for argument-less turns (`Pass`, `Reroll`, `Level`).
- **Canonical Tree Search & Exploration**:
  - **Visit Count Action Selection**: Eliminated single-visit $\arg\max Q(s, a)$ blunders; actions are selected strictly via visit count distributions $N(s, a)$ (sampling in self-play, greedy in tournament evaluation).
  - **Playout Cap Randomization (PCR)** (*KataGo, Wu 2019*): Dynamically blends 75% fast searches (4 sims) with 25% deep searches (32 sims) for 1.8× faster data generation.
  - **Value Normalization to $[0.0, 1.0]$**: Normalized returns matching C++ PUCT win-probability contracts, lowering value loss MAE to ~3.7%.
- **Hardware & Free-Threading Optimization**:
  - **True 28-Core Free-Threading**: Unlocked true multi-core parallel execution on Python 3.13t with `PYTHON_GIL=0`.
  - **Blackwell / Ada TF32 Tensor Cores**: Matrix multiplications accelerated 1.82× via `torch.set_float32_matmul_precision('high')`.
  - **$O(1)$ Simulator Hex Tables**: Precomputed distance and neighbor matrices in `TFTSet4Gym`, speeding up game simulation by 43.5%.
  - **Historical League Champion Trajectory Ingestion**: Ingests frozen tournament podium champions' trajectories, doubling training data throughput with zero extra compute.

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                       Training Orchestrator                             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
┌──────────────────┐       ┌──────────────────┐        ┌──────────────────┐
│   ENVIRONMENT    │       │    GPU BATCH     │        │     TRAINER      │
│     WORKERS      │       │ INFERENCE QUEUE  │        │  (Direct Torch)  │
├──────────────────┤       ├──────────────────┤        ├──────────────────┤
│ • N Subprocesses │──────►│ • Leader/Follower│───────►│ • BFloat16 AMP   │
│ • O(1) Hex Grid  │       │ • Dynamic Early  │        │ • TF32 MatMul    │
│ • Free-Threading │       │   Flush (K ≥ 4)  │        │ • Action Gating  │
│   (PYTHON_GIL=0) │       │ • Zero VRAM Ping │        │ • Smooth L1 Loss │
└──────────────────┘       └──────────────────┘        └──────────────────┘
        │                                                         │
        ▼                                                         ▼
┌──────────────────┐                                   ┌──────────────────┐
│  REPLAY BUFFER   │◄──────────────────────────────────│ LEAGUE POOL      │
│ • Trajectory Set │                                   │ • Prioritized    │
│ • [0, 1] Scaling │                                   │   Champions (PFSP│
│ • Champion Data  │                                   │ • Auto-Promotion │
└──────────────────┘                                   └──────────────────┘
```

---

## Quickstart

### Prerequisites
- **OS**: Linux or Windows Subsystem for Linux (WSL2 Ubuntu recommended)
- **Python**: Python 3.13 Free-Threading (`python3.13t`)
- **C++ Compiler**: GCC 7.5+ (C++11 compatible)
- **NVIDIA GPU**: Supported (RTX 30xx, 40xx, 50xx with CUDA 12+)

### Installation

1. **Clone the repository and submodules**:
   ```bash
   git clone --recursive https://github.com/Lobotuerk/TFTMuZeroAgent.git
   cd TFTMuZeroAgent
   ```

2. **Create and activate the Conda environment**:
   ```bash
   conda env create -f env.yml
   conda activate TFT
   ```

3. **Build the C++ MCTS PyBind11 extensions**:
   ```bash
   cd MonteCarloTreeSearch
   python3.13t setup.py build_ext --inplace
   cd ..
   ```

---

## Running the System

Always execute through the provided `./run_tft.sh` wrapper. It auto-resolves your conda environment, configures `PYTHONPATH`, and guarantees `PYTHON_GIL=0` free-threaded multi-core execution.

### 1. High-Performance Local Training

Launches the unified streaming collection and training loop with 4 concurrent games and live TensorBoard streaming:
```bash
./run_tft.sh python main.py --mode local
```

**Common Flags:**
```bash
# Run for a specific duration (e.g. 1 hour = 3600 seconds):
./run_tft.sh python main.py --mode local --duration 3600

# Resume from a specific checkpoint:
./run_tft.sh python main.py --mode local --checkpoint ./checkpoint/latest_model.pth

# Set custom milestone evaluation interval (in seconds):
./run_tft.sh python main.py --mode local --eval_interval 1200

# Adjust concurrent simulation environments (default: 4):
./run_tft.sh python main.py --mode local --concurrent_games 8
```

### 2. Browser Decision Visualizer & Arena (UI)

Launches the zero-dependency pure-Python Web UI on port 8000:
```bash
./run_tft.sh python ui/server.py 8000
```
Open **`http://localhost:8000`** in your browser:
* **Replay Mode**: Scrub through recorded matches, inspect board states, bench units, item slots, shop odds, and active synergies.
* **Interactive Live Play**: Switch mode to battle against active MuZero models and heuristic bots directly from your browser.

### 3. Monitoring with TensorBoard

Launch the TensorBoard server:
```bash
./run_tft.sh tensorboard --logdir ./logs --bind_all --port 6006
```
Navigate to **`http://localhost:6006`** to track real-time training curves:
* `losses/total`, `losses/policy`, `losses/value`, `losses/entropy`
* `metrics/policy_entropy` (verifying stable exploration without collapse)
* `metrics/value_mae` (placement prediction accuracy)
* `evaluation/placement` (tournament rank tracking against heuristic and league champions)

---

## Action Space & Masking Specification

TFT Set 4 is formulated as an autoregressive MultiDiscrete action space:
$$\text{Action} = [A_{\text{type}}, \text{Target}_1, \text{Target}_2]$$

| Action Type ($A_{\text{type}}$) | Name | Target 1 ($\text{Target}_1$) | Target 2 ($\text{Target}_2$) |
| :---: | :--- | :--- | :--- |
| **0** | **Pass** | $0$ (Unused) | $0$ (Unused) |
| **1** | **Move** | Source Slot ($0 \dots 27$ Board, $28 \dots 36$ Bench) | Destination Slot ($0 \dots 36$) |
| **2** | **Buy** | Shop Card Index ($0 \dots 4$) | $0$ (Unused) |
| **3** | **Sell** | Unit Slot ($0 \dots 36$) | $0$ (Unused) |
| **4** | **Reroll** | $0$ (Unused) | $0$ (Unused) |
| **5** | **Level Up** | $0$ (Unused) | $0$ (Unused) |
| **6** | **Item Assign** | Item Bench Slot ($0 \dots 9$) | Champion Target ($0 \dots 36$) |

The agent extracts ground-truth unit occupancy from tensor slice `[:4514]` and item bench occupancy from slice `[4514:4754]`, guaranteeing that invalid moves (e.g., selling empty tiles or assigning items to non-existent units) are completely masked out prior to tree expansion.

---

## Testing & Continuous Verification

All features are covered by a fast, deterministic test suite (enforcing a 15-second per-test timeout):
```bash
./run_tft.sh python -m pytest tests/ -q
```
**Current Test Coverage**: **215 / 215 Unit and Integration Tests Passing (100%)**.

---

## Research Vault (Obsidian)

Detailed mathematical derivations, diagnostic logs, empirical baselines, and architectural design notes are maintained in `./docs/obsidian/`:
- `Index.md`: Research vault home and current system health scorecard.
- `Learning Failure Diagnosis.md`: Root cause analysis of initial learning failures and their mathematical solutions.
- `System Architecture Review.md`: Deep dive into model heads, MCTS bindings, and IPC mechanics.
- `Benchmarks and Empirical Baselines.md`: Microsecond profiling and throughput measurements on local hardware.
- `TFT Simulator Decision and Replay UI Design.md`: Complete architecture and roadmap for the visualization engine.
- `Research Backlog.md`: Prioritized engineering task list (`TASK-01` through `TASK-20`).

---

## Community and Contributions

Contributions, questions, and discussions are welcome!
- **Discord**: [Join our community](https://discord.gg/cPKwGU7dbU)
- **License**: MIT
