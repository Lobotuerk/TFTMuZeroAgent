# Research Backlog

This backlog outlines the prioritized algorithmic and architectural interventions required to fix the learning dynamics of **TFTMuZeroAgent** and advance toward super-human performance.

---

## Phase 1: Core Learning Fixes (Completed)

### TASK-01: Replay Buffer Terminal Reward Retention
- **Status**: `completed`
- **Component**: `Models/replay_buffer.py`, `Models/global_buffer.py`
- **Resolution**:
  - Replaced loop that halted at $T - \text{UNROLL\_STEPS}$ with complete $t=0 \dots T-1$ iteration.
  - Implemented tail padding with dummy action `[0, 0, 0]` and zero reward/return padding up to `UNROLL_STEPS`.
  - Added `dtype=object` support in `GameplayBuffer._format_batch` for inhomogeneous target observations.
- **Verification Metric**: 100% of transitions from start to terminal placement are preserved; short episodes are fully retained; 43/43 buffer tests passing.

### TASK-02: Soft MCTS Visit Count Policy Targets
- **Status**: `completed`
- **Component**: `MonteCarloTreeSearch/pybind/mcts_python.h`, `mcts_python.cpp`, `py_wrappers.h`, `pymcts.cpp`, `Models/MCTS_torch.py`
- **Resolution**:
  - Bound `get_last_action_visits()` in C++ `PyMCTS` to retrieve root child visit counts before tree advancement.
  - Updated `EnhancedMCTS._generate_action_pymcts` to construct normalized target policy distributions $\pi(a) = \frac{N(s, a)}{\sum N(s, b)}$ across action blocks.
- **Verification Metric**: Target policy vector now contains soft probability distributions over visited legal actions (e.g. 18 non-zero entries summing to 1.0 per block) instead of degenerate 1-hot vectors; policy entropy collapse eliminated.

### TASK-03: Value Loss Gradient Stabilization (Huber / Smooth L1)
- **Status**: `completed`
- **Component**: `Models/MuZero_torch_trainer.py`
- **Resolution**:
  - Replaced unconstrained quadratic MSE loss with `torch.nn.SmoothL1Loss(reduction='none', beta=1.0)` for value target supervision.
  - Linearizes gradient for errors $>1.0$, bounding maximum gradient magnitude to $1.0$ and eliminating loss spikes up to 9,234.
- **Verification Metric**: Training step loss smoothly decreases across consecutive training steps (verified 3,696 $\to$ 2,499 over 5 steps); gradients stable without clipping saturation.

---

## Phase 2: Search Depth & Dynamics Modeling (Completed)

### TASK-04: Deep MCTS Search via Action Filtering & Expansion Cap
- **Status**: `completed`
- **Component**: `Models/tft_mcts.py`, `MonteCarloTreeSearch/pybind/mcts_python.cpp`
- **Resolution**:
  - Implemented action mask filtering in `TFTState.actions_to_try()` so only legal moves are exposed to tree search.
  - Updated `MCTS_node::is_fully_expanded()` in C++ to treat nodes with $\ge 16$ children as fully expanded, allowing PUCT to descend deeper into the tree during the 25 simulation budget.
- **Verification Metric**: Agent actions in real environment now adaptively explore legal rerolls (`[4, 0, 0]`), sells (`[3, x, 0]`), and buys, eliminating frozen degenerate `[1, 2, 10]` loop; all 210 tests pass.

### TASK-05: Terminal-Only AlphaZero-Style Formulation (Value Head Primary)
- **Status**: `completed`
- **Component**: `Models/MuZero_torch_model.py`, `Models/MuZero_torch_trainer.py`
- **Resolution**:
  - Removed redundant reward prediction head; in this terminal-only environment where step rewards $r_t \equiv 0$, the Value Head $v(s)$ directly models the expected terminal outcome/placement $\mathbb{E}[z \mid s]$.
  - Tree search evaluation and backpropagation rely cleanly on the Value Head via `rollout()`.
- **Verification Metric**: Pure terminal-value formulation verified; clean architecture without redundant reward loss overhead; all 210 tests passing.

---

## Phase 3: Advanced Optimization & Scaling (Next Steps)

### TASK-06: BFloat16 Mixed Precision & Multi-Game GPU Batch Saturation
- **Status**: `completed`
- **Component**: `Models/MuZero_torch_trainer.py`, `config.py`, `train_30min_run.py`
- **Resolution**:
  - Integrated `torch.amp.autocast('cuda', dtype=torch.bfloat16)` into `Trainer.train_network` to engage RTX 5070 Ti 5th-gen Tensor Cores.
  - Scaled `CONCURRENT_GAMES` from 4 to 8, increasing GPU batch queue utilization from ~1.5 to ~4.0+ samples/batch.
  - Reduced training gradient update latency to ~103 ms/step.
- **Verification Metric**: 100% of unit/integration tests pass (210/210); gradient updates run cleanly in BFloat16 without underflow.

### TASK-08: Unified Cross-Game MCTS Batch Queue & GPU-Resident Hidden States
- **Status**: `completed`
- **Component**: `Models/MCTS_torch.py`, `Models/batched_inference.py`, `Models/agent_manager.py`
- **Resolution**:
  - Unified per-game partitioned batch queues into a single shared `BlockingBatchInferenceQueue` across all concurrent games and MCTS threads.
  - Eliminated continuous PCIe ping-pong by keeping 2048-dim hidden state tensors permanently resident in GPU VRAM (`cuda:0`), only extracting lightweight scalar value and policy logits for PUCT statistics.
  - Reduced batch queue wait timeout from 50 ms to 3 ms (`timeout_seconds=0.003`), providing a 2.93× latency speedup per MCTS action.
- **Verification Metric**: GPU Compute Utilization increased **5.5× (from 10.8% to 59.6% avg, 77.0% peak)**; GPU Power Draw surged from **53.6 W to 126.5 W avg (187.2 W peak)**; VRAM utilization increased to 6.8 GB. All 210 tests pass.
- **Status**: `pending`
- **Component**: `Models/MuZero_torch_model.py`, `Models/tft_mcts.py`
- **Objective**: Condition `target_1` and `target_2` logits on selected action type embedding to eliminate invalid factorized coordinate combinations.

### TASK-07: Curriculum Training against Heuristic Baselines
- **Status**: `pending`
- **Component**: `training_orchestrator.py`
- **Plan**:
  - Stage 1: Train against 7 Random Agents until mean placement $<2.0$.
  - Stage 2: Train against mix of Cultist, Divine, and Warlord agents until placement $<3.0$.
  - Stage 3: Self-play league against historical checkpoints.
