# Teamfight Tactics (TFT) MuZero Agent

[![Python 3.13t](https://img.shields.io/badge/python-3.13t%20(free--threaded)-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20AMP-orange.svg)](https://pytorch.org/)
[![PettingZoo](https://img.shields.io/badge/Environment-PettingZoo%20ParallelEnv-brightgreen.svg)](https://pettingzoo.farama.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A high-performance Reinforcement Learning architecture for mastering **Teamfight Tactics (TFT) Set 4: Fates**. Powered by an AlphaZero/MuZero formulation with autoregressive type-conditioned action heads, Entity-Transformer encoders, Cross-Attention opponent modeling, AlphaStar Case B spatial heatmap decoders, Prioritized Fictitious Self-Play (PFSP) historical leagues, and an interactive browser-based Decision & Replay Arena.

---

## Highlights & Architectural Features

- **Browser Decision Visualizer & Replay Arena**: Zero-dependency pure-Python Web UI (`ui/server.py`) serving an interactive auto-chess dashboard at `http://localhost:8000`:
  - **Replay Scrubber**: Random-access timeline scrubbing across saved matches with 8-player seat inspection, synergy trackers, and shop odds.
  - **Interactive Live Play**: Battle live against trained MuZero models and meta-archetype bots with hotkeys (`1–5` buy, `D` reroll, `F` level, `E` sell, `Space` battle).
  - **Automated Tournament Trajectory Recorder**: Automatically records top-podium tournament finishes to `./replays/` for visual review.
- **SOTA Representation & Encoder Architecture**:
  - **Entity-Transformer Encoder**: 8-head Self-Attention encoder over own board units, bench champions, items, and traits for permutation-invariant entity representation.
  - **Cross-Attention Opponent Modeling**: Query-Key-Value Cross-Attention over 7 opponent board summaries, allowing the agent to scout opponent comps, positioning, and star levels.
  - **Full Unified 26 Set 4 Trait & Chosen Identity**: Complete 26-trait encoding with explicit Chosen trait identification (`slot[121]` and `shop_chosen`).
  - **Total Observation Dimension**: **28,892 floats** (`board`: 3416, `bench_champions`: 1098, `bench_items`: 240, `shop`: 160, `shop_chosen`: 1, `team_traits`: 20, `team_origins`: 10, `player_state`: 7, `opponent_boards`: 23912, `opponent_info`: 28). Action mask: **81 ints**.
- **Collapsed 49-Action MCTS Space & Macro Actions**:
  - **AlphaStar Case B Spatial Minimap Heatmaps**: Learnable 2D scaled dot-product heatmap decoders for unit positioning (`[1, 0, 0]`) and item equipping (`[6, 0, 0]`) using bipartite Hungarian matching.
  - **Macro Leveling Actions**: Added simulator-level macro moves `[5, 1, 0]` (Level to Next Level) and `[5, 2, 0]` (Level Above 50g Interest).
  - **Search Space Reduction**: Collapsed MCTS branching factor from 418 actions down to 49 focused actions (~12–15 legal moves per turn).
- **Canonical AlphaZero Terminal Formulation & Value Head**:
  - **Pure Monte Carlo Returns**: Anchors value targets to exact episodic placement returns $z \in [0.0, 1.0]$, eliminating self-referential bootstrap collapse in zero-intermediate-reward environments ($r_t = 0$).
  - **Sigmoid Value Projection & MSE Loss**: Strictly bounds predictions via $\sigma(v) \in [0.0, 1.0]$ matching C++ PUCT contracts, with balanced loss weighting (`VALUE_LOSS_WEIGHT = 2.0`).
  - **Long-Horizon Discount Factor ($\gamma = 0.995$)**: Restored early-game win signals across 200–300 turn games ($0.97^{200} = 0.0022 \to 0.995^{200} = 0.368$).
- **AlphaStar UPGO Advantage-Weighted Policy & Circular Replay**:
  - **UPGO Outcome Weighting**: Scales policy cross-entropy loss by placement score ($w(z) = 0.2 + 0.8 z$), maximizing reinforcement for 1st-place games while suppressing 8th-place collapses.
  - **Circular Rolling Replay Buffer**: Persistent 20,000-step replay buffer retaining winning trajectories across multiple gradient passes (2×–4× replay ratio).
- **Anti-Cycling Meta League & Tournament Evaluation**:
  - **8-Seat Meta Lobby**: Saturated training lobbies with 2 active learners, 2 historical league champions, and 4 rotating Set 4 meta archetypes (`NinjaAssassin`, `ElderwoodBrawler`, `VanguardMystic`, `DuelistExile`, `Divine`, `Warlord`, `Cultist`).
  - **4-Game Parallel Tournament Evals**: Runs 4 parallel tournament matches every 20 minutes with automatic podium promotion (mean placement $\le 3.5$).
- **Hardware & Free-Threading Optimization**:
  - **True 28-Core Free-Threading**: Unlocked true multi-core parallel execution on Python 3.13t with `PYTHON_GIL=0`.
  - **Ada / Blackwell TF32 Tensor Cores**: Matrix multiplications accelerated via `torch.set_float32_matmul_precision('high')`.
  - **$O(1)$ Simulator Hex Distance Tables**: Precomputed distance and neighbor matrices in `TFTSet4Gym`, speeding up game simulation by 43.5%.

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
│ • Free-Threading │       │   Flush (K ≥ 4)  │        │ • UPGO Weighting │
│   (PYTHON_GIL=0) │       │ • Zero VRAM Ping │        │ • AlphaZero MSE  │
└──────────────────┘       └──────────────────┘        └──────────────────┘
        │                                                         │
        ▼                                                         ▼
┌──────────────────┐                                   ┌──────────────────┐
│ CIRCULAR BUFFER  │◄──────────────────────────────────│ LEAGUE POOL      │
│ • 20k Trajectory │                                   │ • Prioritized    │
│ • Replay Ratio   │                                   │   Champions(PFSP)│
│ • [0, 1] Scaling │                                   │ • Meta Archetypes│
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

Launches unified streaming collection and training with 4 concurrent games and live TensorBoard streaming:
```bash
./run_tft.sh python main.py --mode local
```

**Common Flags:**
```bash
# Run for a specific duration (e.g. 1 hour = 3600 seconds):
./run_tft.sh python main.py --mode local --duration 3600

# Resume from a specific checkpoint:
./run_tft.sh python main.py --mode local --checkpoint ./checkpoint/latest_model.pth

# Set custom tournament evaluation interval (in seconds):
./run_tft.sh python main.py --mode local --eval_interval 1200

# Adjust concurrent simulation environments (default: 4):
./run_tft.sh python main.py --mode local --concurrent_games 4
```

### 2. Browser Decision Visualizer & Arena (UI)

Launches the zero-dependency pure-Python Web UI on port 8000:
```bash
./run_tft.sh python ui/server.py 8000
```
Open **`http://localhost:8000`** in your browser:
* **Replay Mode**: Scrub through recorded tournament matches, inspect board states, bench units, item slots, shop odds, and active synergies.
* **Interactive Live Play**: Play live against trained MuZero models and heuristic meta bots directly from your browser.

### 3. Monitoring with TensorBoard

Launch the TensorBoard server:
```bash
./run_tft.sh tensorboard --logdir ./logs --bind_all --port 6006
```
Navigate to **`http://localhost:6006`** to track real-time training curves:
* `losses/total`, `losses/policy`, `losses/value`, `losses/entropy`
* `prediction/value` vs `target/value` (placement probability convergence)
* `metrics/policy_entropy` (verifying stable exploration without collapse)
* `evaluation/placement` (tournament rank tracking against heuristic and league champions)

---

## Action Space & Masking Specification

TFT Set 4 is formulated as an autoregressive MultiDiscrete action space:
$$\text{Action} = [A_{\text{type}}, \text{Target}_1, \text{Target}_2]$$

| Action Type ($A_{\text{type}}$) | Name | Target 1 ($\text{Target}_1$) | Target 2 ($\text{Target}_2$) | Notes |
| :---: | :--- | :--- | :--- | :--- |
| **0** | **Pass** | $0$ (Unused) | $0$ (Unused) | Concludes planning turns |
| **1** | **Move** | Target 1 ($0 \dots 36$) | Target 2 ($0 \dots 36$) | Macro positioning: `[1, 0, 0]` uses AlphaStar Heatmap Decoder |
| **2** | **Buy** | Shop Card Index ($0 \dots 4$) | $0$ (Unused) | Buys champion into bench |
| **3** | **Sell** | Unit Slot ($0 \dots 36$) | $0$ (Unused) | Atomic unit sales with occupancy masking |
| **4** | **Reroll** | $0$ (Unused) | $0$ (Unused) | Refreshes shop for 2g |
| **5** | **Level Up** | Macro Sub-Action ($0 \dots 2$) | $0$ (Unused) | `0`: buy 4XP, `1`: macro level-to-next, `2`: macro level above 50g |
| **6** | **Item Assign** | Target 1 ($0 \dots 9$) | Target 2 ($0 \dots 36$) | Macro item assign: `[6, 0, 0]` uses Bipartite Item Heatmap |

The agent extracts ground-truth unit occupancy from tensor slice `[:4514]` and item bench occupancy from slice `[4514:4754]`, guaranteeing that invalid moves (e.g., selling empty tiles or assigning items to non-existent units) are completely masked out prior to tree expansion.

---

## Testing & Continuous Verification

All features are covered by a fast, deterministic test suite (enforcing a 15-second per-test timeout):
```bash
./run_tft.sh python -m pytest tests/ -q
```
**Current Test Coverage**: **233 / 233 Unit and Integration Tests Passing (100%)**.

---

## Research Vault (Obsidian)

Detailed mathematical derivations, diagnostic logs, empirical baselines, and architectural design notes are maintained in `./docs/obsidian/`:
- `Index.md`: Research vault home and current system health scorecard.
- `Learning Failure Diagnosis.md`: Root cause analysis of initial learning failures and value head bootstrap collapse.
- `Entity Transformer and Cross-Attention Opponent Encoder Design.md`: Transformer encoder and cross-attention design specifications.
- `System Architecture Review.md`: Deep dive into model heads, MCTS bindings, and IPC mechanics.
- `Benchmarks and Empirical Baselines.md`: Microsecond profiling and throughput measurements on local hardware.
- `TFT Simulator Decision and Replay UI Design.md`: Complete architecture and roadmap for the visualization engine.
- `Research Backlog.md`: Prioritized engineering task list (`TASK-01` through `TASK-69`).

---

## Community and Contributions

Contributions, questions, and discussions are welcome!
- **Discord**: [Join our community](https://discord.gg/cPKwGU7dbU)
- **License**: MIT
