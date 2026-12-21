# Entity Transformer and Cross-Attention Opponent Encoder Design

## 1. Executive Summary & SOTA Motivation

In the baseline architecture, the Representation Network ($h(o)$) flattens the 28,892-dimensional observation vector and feeds it into a giant dense layer:
$$\text{Linear}(28892, 2048) \implies \mathbf{59,170,816 \text{ parameters in one layer!}}$$

Of these 28,892 floats, **23,940 floats (82.8%)** represent the 7 opponent boards and stats ($7 \times 28 \times 122 + 28$).
A flat MLP suffers from critical structural flaws:
1. **No Permutation Invariance**: Opponents 1 through 7 have identical game rules and semantics, but a flat dense layer allocates completely independent weights for each opponent seat.
2. **No Spatial Inductive Bias**: A linear layer cannot exploit hexagonal board adjacency or carry positioning concepts (frontline vs backline).
3. **Severe Parameter Bloat**: 59M weights are required just to project the input, leading to sample inefficiency.

Following **AlphaStar** (*Vinyals et al., Nature 2019*) and **OpenAI Five** (*Berner et al., 2019*), this design replaces the flat dense bottleneck with an **Entity Transformer and Cross-Attention Opponent Encoder**.

---

## 2. Architectural Blueprint

```text
Raw Observation (28,892-dim)
  │
  ├──► Own Board & Bench (37 slots x 122) ──► Slot Embed (d=128) + Spatial Emb (37) ──► Self-Attention (2 layers) ──┐
  │                                                                                                                   ▼
  ├──► 7 Opponent Boards (7 x 28 x 122)   ──► SHARED Slot Embed (d=128) + Pool (7 x 128) ──► Cross-Attention ──────► Concatenate
  │                                                                                              (Own Q, Opp K,V)     │
  ├──► Shop & Bench Items (15 tokens)    ──► Item/Shop Token Embeddings (d=128) ──────────────────────────────────────┤
  │                                                                                                                   │
  └──► Player Economy & State (7 scalars) ──► Player State MLP (d=128) ───────────────────────────────────────────────┘
                                                                                                                      │
                                                                                                                      ▼
                                                                                                       MuZero Hidden State s
                                                                                                          (d = 2048)
```

---

## 3. Mathematical Specification

### A. Own Entity Tokenization & Self-Attention
1. **Inputs**: 28 Board Hexes + 9 Bench Slots = 37 entities.
2. **Entity Features**: Each entity $e_i \in \mathbb{R}^{122}$ contains:
   - Champion Embedding ($d = 32$)
   - 3 Item Embeddings ($3 \times 24 = 72$)
   - Trait Embedding ($d = 8$) + Origin Embedding ($d = 8$)
   - Star Level ($1$) + Chosen Flag ($1$)
3. **Projection**:
   $$T_i^{(0)} = \text{Linear}(122, d_{\text{model}}) + P_{\text{spatial}}[i], \quad i \in \{0 \dots 36\}$$
4. **Self-Attention**:
   $$T^{(1)} = \text{TransformerEncoderLayer}(T^{(0)}) \in \mathbb{R}^{37 \times d_{\text{model}}}$$
   Champions exchange synergy and adjacency information across the board.

### B. Permutation-Invariant Opponent Encoder (Shared Weights)
Instead of 23,912 independent weights, all 7 opponent boards share **one single slot encoder**:
1. For opponent $k \in \{0 \dots 6\}$, project their 28 board slots:
   $$E_{k, j} = \text{SharedSlotLinear}(122, d_{\text{model}}) + P_{\text{spatial}}[j], \quad j \in \{0 \dots 27\}$$
2. **Attention Pooling**:
   Pool the 28 tiles into a compact summary vector:
   $$o_k = \text{Pool}(E_k) \in \mathbb{R}^{d_{\text{model}}}$$
3. **Opponent Sequence**:
   Combine with opponent info (health, level, gold, streak) to form:
   $$O = [O_0, O_1, \dots, O_6] \in \mathbb{R}^{7 \times d_{\text{model}}}$$

### C. Cross-Attention: Own Board Attends to Opponent Threats
Your board units query the opponent team summaries:
$$C = \text{MultiHeadAttention}(Q = T^{(1)}, K = O, V = O) \in \mathbb{R}^{37 \times d_{\text{model}}}$$
Each of your champions dynamically conditions its representation on enemy compositions.

### D. Canonical MuZero Hidden State Projection
The fused entity representation is pooled and projected into the standard 2048-dimensional hidden state:
$$s = \text{Linear}(D_{\text{fused}}, 2048) \in \mathbb{R}^{2048}$$
* **100% Backward Compatible**: Produces the exact hidden state tensor expected by `DynamicsNetwork` ($g$), `PredictionNetwork` ($f$), and MCTS.

---

## 4. Parameter Reduction

| Architecture Component | Baseline Flat MLP | Entity Transformer + Cross-Attention |
| :--- | :--- | :--- |
| **Input Projection Layer** | **59,170,816 parameters** | **~1,200,000 parameters (49× smaller!)** |
| **Opponent Board Weights** | 23,912 independent weights | **Shared 28-slot weights (Permutation Invariant)** |
| **Spatial Awareness** | None (blind flat vector) | **Hexagonal Coordinate Embeddings + Attention** |
| **Total Representation Network** | **80.2 Million parameters** | **~24.5 Million parameters** |

---

## 5. Phased Implementation Roadmap
- [ ] **Step 1**: Implement `EntityTransformerRepNetwork` in `Models/MuZero_torch_model.py`.
- [ ] **Step 2**: Add unit tests in `tests/test_transformer_encoder.py` validating forward pass, shapes, and backward gradient flow.
- [ ] **Step 3**: Benchmark inference latency on RTX 5070 Ti (verify $< 2.5\text{ ms}$).
- [ ] **Step 4**: Integrate toggle in `config.py` (`USE_TRANSFORMER_ENCODER = True/False`).
