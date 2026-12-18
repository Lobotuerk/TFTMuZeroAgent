# Learning Failure Diagnosis

## Executive Summary

Despite having a robust distributed pipeline and passing all 210 regression tests, **the agent is currently failing to learn and actually degrades over training** (mean placement degrading from ~4.5–5.1 to 5.8–6.7 in evaluation).

A rigorous audit of the training loop, model dynamics, MCTS bindings, and replay buffer reveals **six interconnected root causes**:

---

## 1. MCTS Search is Strictly Trapped at Depth 1

### Root Cause
In `MonteCarloTreeSearch/mcts/src/mcts.cpp`:
```cpp
MCTS_node *MCTS_tree::select(double c) {
    MCTS_node *node = root;
    while (!node->is_terminal()) {
        if (!node->is_fully_expanded()) {
            return node;
        } else {
            node = node->select_best_child(c);
        }
    }
    return node;
}

bool MCTS_node::is_fully_expanded() const {
    return is_terminal() || untried_actions.empty();
}
```
At every decision step:
1. `TFTState.actions_to_try()` generates **269 actions** (pass, reroll, level, 5 shop buys, 37 board sells, and 224 board moves).
2. `config.NUM_SIMULATIONS` is set to **25**.
3. In each simulation iteration, `select()` checks `!root->is_fully_expanded()`. Since `untried_actions` starts at 269 and only decreases by 1 per expansion, after 25 simulations `untried_actions` still has **244 actions remaining**.
4. Consequently, `root->is_fully_expanded()` is **never true**.
5. `select()` **never calls `select_best_child(c)`** from the root; it always returns the root node itself.
6. **Tree depth never exceeds 1.**

### Impact
No multi-step lookahead or tactical search occurs. The system is operating purely as a 1-step greedification over the top 25 actions according to the prior network, completely neutralizing the primary advantage of MuZero planning.

---

## 2. Degenerate Policy Target (1-Hot Vector Instead of Visit Counts)

### Root Cause
In `Models/MCTS_torch.py`:
```python
best_move = state.mcts_agent.genmove(None)
...
return best_move.to_env_action(), best_move.to_numpy()
```
And in `Models/tft_mcts.py`:
```python
def to_numpy(self) -> List[float]:
    env_action = self.to_env_action()
    policy = action_3d_to_policy(env_action, action_dims=config.ACTION_DIM)
    return policy.tolist()
```

In standard MuZero, the policy target is the normalized visit distribution over all actions:
$$\pi(a) = \frac{N(s, a)^{1/\tau}}{\sum_b N(s, b)^{1/\tau}}$$

In this codebase, the target policy stored in the replay buffer is **a one-hot encoding of the single selected move**.

In `Models/MuZero_torch_trainer.py`:
```python
for block_logits, block_target in zip(logits_blocks, target_blocks):
    log_probs = torch.nn.functional.log_softmax(block_logits, dim=-1)
    block_kl.append(kl_loss_fn(log_probs, block_target))
policy_loss += sum(block_kl)
```
When trained against a hard one-hot target without entropy regularization or soft visit distributions:
- Logits for one specific action explode to positive infinity while all other logits are driven to negative infinity.
- **Policy loss collapsed to 0.0000** in TensorBoard (verified in runs from July 2026).
- The network becomes hyper-confident and outputs the exact same action (e.g., `[1, 2, 10]`) in every state, regardless of context or action masking.

---

## 3. Replay Buffer Discards Terminal Experience & Placement Rewards

### Root Cause
In `Models/replay_buffer.py`:
```python
for t in range(config.UNROLL_STEPS, max_obs):
    unroll_steps = min(config.UNROLL_STEPS, max_obs - t)
    if unroll_steps < config.UNROLL_STEPS:
        continue

    start = t - config.UNROLL_STEPS
    unroll_returns = returns[start:start + unroll_steps]
```

Let $T = \text{max\_obs}$ and $K = \text{UNROLL\_STEPS} = 25$:
- The loop stops executing as soon as $T - t < 25$, meaning $t$ halts at $T - 25$.
- At $t = T - 25$, $\text{start} = (T - 25) - 25 = T - 50$.
- The slice extracted is `returns[T - 50 : T - 25]`.
- **Steps from $T - 25$ to $T$ are completely omitted from the replay buffer.**
- If an episode lasts fewer than 50 steps, `replay_set` is completely empty and zero samples are saved.

### Impact
In TFTSet4Gym, intermediate rewards during shop turns are $0$. Placement rewards (250 for 1st place, down to 0 for 8th place) are assigned at the terminal step $T-1$. Because the last 25 steps are discarded:
- The terminal state reward is never directly supervised.
- For the steps that are saved ($T-50$ to $T-25$), the reward is attenuated by $\gamma^{25} \approx 0.97^{25} \approx 0.46$.
- The network never learns what actions directly cause winning or losing.

---

## 4. Missing Dynamics Reward Head and Zero Reward Loss

### Root Cause
In `Models/MuZero_torch_model.py`:
```python
def dynamics(self, hidden_state, action):
    ...
    next_hidden_state = self.dynamics_network(hidden_state, cube_action)

    # Synthesize dummy zero reward (terminal-only environment)
    reward = torch.zeros(next_hidden_state.shape[0], 1, device=next_hidden_state.device)
    ...
    return next_hidden_state_normalized, reward
```
And in `Models/MuZero_torch_trainer.py`:
- `Trainer.compute_loss` predicts `reward`, but **computes no loss for reward**.
- `DynNetwork` has no output head for reward.

### Impact
In MuZero, predicting intermediate and terminal rewards via the dynamics model $g(s, a) \to (r, s')$ is essential for tree search evaluation. Without reward prediction, internal tree rollouts assume zero reward transitions throughout imagination.

---

## 5. Unbounded Value Head and Exploding Value Loss

### Root Cause
In `Models/MuZero_torch_model.py`:
```python
self.value_head = torch.nn.Sequential(
    torch.nn.Linear(layer_sizes[-1], layer_sizes[-1]),
    self.relu,
    torch.nn.Linear(layer_sizes[-1], 1)
)
```
The value head outputs an unconstrained linear scalar, trained with standard Mean Squared Error:
```python
MSE_loss = torch.nn.MSELoss(reduction='none')
value_loss_step = MSE_loss(value.squeeze(), target_value[:, tstep])
```

In TFTSet4Gym, placement rewards scale up to 250:
- Squared errors can reach $(250 - 0)^2 = 62,500$.
- In TensorBoard logs, `losses/value` consistently exploded from initial values of ~90 to over **9,234**.
- Such massive losses produce gradient shockwaves that destabilize representation and prediction layers.

Standard MuZero resolves this using a **two-hot categorical value distribution** over discrete bins with an invertible non-linear transform:
$$h(x) = \text{sign}(x)\left(\sqrt{|x| + 1} - 1\right) + \epsilon x$$
This guarantees cross-entropy loss bounded between $[0, \log(\text{num\_bins})]$.

---

## 6. Factorized Action Space Independence Assumption

### Root Cause
The action space is parameterized as three independent categorical heads:
1. Action Type: $7$ classes (`pass`, `move`, `buy`, `sell`, `reroll`, `level`, `item`)
2. Target 1 (Source): $37$ slots
3. Target 2 (Destination): $37$ slots

Joint probability is computed as:
$$P(a) = P(\text{type}) \times P(\text{target}_1) \times P(\text{target}_2)$$

However, in TFT:
- If `type == 2` (`buy`), only `target_1` (shop index 0–4) is meaningful; `target_2` is unused (must be 0).
- If `type == 0` (`pass`), `type == 4` (`reroll`), or `type == 5` (`level`), both `target_1` and `target_2` are completely unused (must be 0).
- If `type == 3` (`sell`), `target_1` is board/bench position (0–36); `target_2` is unused (must be 0).
- Only for `type == 1` (`move`) and `type == 6` (`item`) is `target_2` meaningful.

Forcing the policy head to predict all three dimensions independently without conditionality severely dilutes prior probabilities and produces invalid combinations.
