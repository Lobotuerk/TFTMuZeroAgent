# System Architecture Review

## Overview

The `TFTMuZeroAgent` repository implements an asynchronous, distributed reinforcement learning pipeline targeting Teamfight Tactics (TFT Set 4). The architecture is engineered around Python 3.13 free-threading (GIL disabled), custom C++ Monte Carlo Tree Search (`PyMCTS`), PyTorch GPU acceleration, and PettingZoo multi-agent simulation.

```
                           ┌────────────────────────────┐
                           │    TrainingOrchestrator    │
                           └──────────────┬─────────────┘
                                          │
            ┌─────────────────────────────┼─────────────────────────────┐
            ▼                             ▼                             ▼
   [COLLECT Phase]                [TRAIN Phase]                 [EVALUATE Phase]
┌───────────────────────┐   ┌────────────────────────┐   ┌───────────────────────────┐
│ _MultiProcessEnvMgr   │   │ Trainer (Adam + Cosine)│   │ Evaluator Tournament      │
│ 4 Concurrent Envs     │   │ Sample GlobalBuffer    │   │ Current vs Best vs Rules  │
│ PettingZoo TFTSet4Gym │   │ Compute Unroll Losses  │   │ 8-Player Matches          │
└───────────┬───────────┘   └─────────────┬──────────┘   └───────────────────────────┘
            │                             │
            ▼                             ▼
┌───────────────────────┐   ┌────────────────────────┐
│ GlobalBuffer / Disk   │   │ Model Weights Sync     │
│ GameplayBuffer (deque)│   │ UDS / Network API      │
│ CombatBuffer (triplet)│   │ Checkpoint Manager     │
└───────────────────────┘   └────────────────────────┘
```

---

## 1. Simulation Environment: `TFTSet4Gym`

- **Type**: PettingZoo `parallel_env` multi-agent game simulator.
- **Rounds & Mechanics**: Full TFT Set 4 implementation (PvE rounds, PvP combats, shop rerolls, champion buying/selling, bench-to-board movement, item crafting, synergies/traits, and leveling).
- **Observation Space**:
  - Dynamically resolved via `observation_schema.py`.
  - Total size: `28,946` floats per agent (including embedded representations of 28 board slots, 9 bench slots, 10 item slots, 5 shop slots, player economy/level, and 7 opponent boards).
- **Action Space**:
  - Factored 3-dimensional integer action `[type, target_1, target_2]`:
    - `type`: 7 actions (`pass=0`, `move=1`, `buy=2`, `sell=3`, `reroll=4`, `level=5`, `item=6`).
    - `target_1`: 37 discrete slots (0–4 shop, 0–8 bench, 0–27 board).
    - `target_2`: 37 discrete slots (destination board/bench tile).
  - Mask dimension: $7 + 37 + 37 = 81$ boolean values.

---

## 2. Neural Network Architecture: `MuZeroNetwork`

Implemented in `Models/MuZero_torch_model.py`:

### Representation Network (`RepNetwork`)
- Input: Vector of 28,946 observation values.
- Learnable Embeddings:
  - Champions (58 units $\to$ 32-dim)
  - Items (37 items $\to$ 24-dim)
  - Traits (20 traits $\to$ 8-dim)
  - Origins (10 origins $\to$ 8-dim)
- Post-Embedding Concatenation: 28,892 embedded features + scalar state.
- Trunk: 5-layer Residual MLP with `LayerNorm` and `LeakyReLU` activations.
- Output: Normalized hidden state tensor $\mathbb{R}^{2048}$ scaled between $[0, 1]$.

### Prediction Network (`PredNetwork`)
- Input: Hidden state $\mathbb{R}^{2048}$.
- Trunk: 6-layer Residual MLP with `LayerNorm`.
- Heads:
  - Policy Head: Linear projection to $81$ logits (split into $[7, 37, 37]$ blocks).
  - Value Head: 2-layer MLP to scalar value prediction.

### Dynamics Network (`DynNetwork`)
- Input: Concatenation of hidden state ($\mathbb{R}^{2048}$) and one-hot 3D action encoding ($\mathbb{R}^{81}$).
- Trunk: 6-layer Residual MLP.
- Output: Next hidden state $\mathbb{R}^{2048}$ normalized to $[0, 1]$.
- Reward: Currently hardcoded dummy zero tensor.

---

## 3. Monte Carlo Tree Search (`PyMCTS`)

- **Implementation**: Native C++ library in `MonteCarloTreeSearch/` compiled via `pybind11`.
- **Search Logic**: PUCT tree search:
  $$U(s, a) = Q(s, a) + c_{\text{puct}} \cdot P(s, a) \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}$$
- **State Interface**: `TFTState` and `TFTMove` subclassing C++ base classes `MCTS_state` and `MCTS_move`.
- **Inference Acceleration**:
  - `BlockingBatchInferenceQueue` dynamically aggregates recurrent inference calls across concurrent tree searches to feed batched tensors to the GPU.
  - Multi-game evaluation runs across worker threads with thread-local state tracking.

---

## 4. Training Orchestrator & Distributed Workflow

- **Script Entry Points**:
  - `main.py --mode train_server`: GPU-bound training server serving weight checkpoints and receiving batched experiences.
  - `main.py --mode worker`: Distributed data collection workers running environment steps and sending rollout experiences.
- **Local Scripts**:
  - `run_server_distributed.sh`: Launches HTTP training server on port 8081.
  - `run_workers_distributed.sh`: Spawns CPU-bound collection workers and evaluator process.
- **Experience Buffers**:
  - `GameplayBuffer`: Deque of $(s_t, a_t, v_t, r_t, \pi_t, s_{t+k})$.
  - `CombatBuffer`: Circular reservoir buffer storing combat board states for auxiliary contrastive triplet loss.
  - `Spill-to-disk`: Flushes gameplay batches to `.pkl` files on memory pressure ($>75\%$).
