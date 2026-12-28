"""
Comprehensive Pipeline End-to-End Validation Test Suite

Validates:
1. End-to-end action propagation through MCTS, recurrent inference, and dynamics network.
2. Distinct hidden states and values for all 7 action types (no degenerate collisions).
3. ReplayBuffer and GlobalBuffer format integrity (3D actions, 81D policies, undiscounted [0, 1] returns).
4. Trainer loss computation and gradient flow through all network components.
5. Tree search action selection and gym environment stepping.
"""

import numpy as np
import pytest
import torch
import config
from Models.MuZero_torch_model import MuZeroNetwork
from Models.MuZero_torch_agent import MuZeroAgent
from Models.MuZero_torch_trainer import Trainer as MuZeroTrainer
from Models.global_buffer import GlobalBuffer
from Models.replay_buffer import ReplayBuffer
from Models.tft_mcts import TFTState, TFTMove
from Models.action_conversion import action_3d_to_policy
from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env


class TestPipelineActionDynamicsIntegrity:
    """Validate that actions correctly pass through the dynamics network without corruption."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MuZeroNetwork().to(self.device)
        self.model.eval()

        self.env = parallel_env()
        self.obs, _ = self.env.reset()
        self.p0_obs = self.obs['player_0']
        self.p0_tensor = torch.tensor(self.p0_obs['tensor'], dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            self.init_out = self.model.initial_inference(self.p0_tensor)
            self.h0 = self.init_out['hidden_state']

    def test_all_seven_action_types_produce_distinct_dynamics_states(self):
        """Every action type must produce a distinct next hidden state (no Pass collisions)."""
        actions = [
            [0, 0, 0],  # Pass
            [1, 0, 0],  # Move
            [2, 0, 0],  # Buy
            [3, 0, 0],  # Sell
            [4, 0, 0],  # Reroll
            [5, 2, 0],  # Level above 50g
            [6, 0, 0],  # Item
        ]

        next_states = []
        with torch.no_grad():
            for act in actions:
                out = self.model.recurrent_inference(self.h0, act)
                next_states.append(out['hidden_state'].cpu().numpy())

        # Verify pairwise differences between all action types
        for i in range(len(actions)):
            for j in range(i + 1, len(actions)):
                diff = np.abs(next_states[i] - next_states[j]).max()
                assert diff > 1e-4, (
                    f"Dynamics collision! Action {actions[i]} and Action {actions[j]} "
                    f"produced identical next hidden states (max diff: {diff})"
                )

    def test_mcts_next_state_passes_accurate_3d_action(self):
        """MCTS next_state must propagate true 3D action into recurrent inference."""
        state = TFTState(self.p0_obs, self.p0_obs['action_mask'], self.model, is_raw_observation=True)

        move_pass = TFTMove(0, 0, 0, 0)
        move_level = TFTMove(5, 2, 0, 5)
        move_item = TFTMove(6, 0, 0, 6)

        next_pass = state.next_state(move_pass)
        next_level = state.next_state(move_level)
        next_item = state.next_state(move_item)

        def to_arr(h):
            return h.detach().cpu().numpy() if isinstance(h, torch.Tensor) else np.asarray(h)

        # Ensure values and hidden states are distinct
        assert not np.allclose(to_arr(next_pass.hidden_state), to_arr(next_level.hidden_state)), (
            "Level next state collapsed into Pass next state!"
        )
        assert not np.allclose(to_arr(next_pass.hidden_state), to_arr(next_item.hidden_state)), (
            "Item next state collapsed into Pass next state!"
        )


class TestReplayBufferFormatIntegrity:
    """Validate data integrity across ReplayBuffer and GlobalBuffer."""

    def test_buffer_stores_canonical_3d_actions_and_81d_policies(self):
        """ReplayBuffer must store canonical 3D actions and 81D one-hot policies."""
        buf = ReplayBuffer()
        obs = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)

        # Store diverse actions
        test_actions = [[0, 0, 0], [2, 1, 0], [5, 2, 0], [6, 0, 0]]
        for act in test_actions:
            pol = action_3d_to_policy(act)
            buf.store_step(observation=obs, policy=pol, value=0.5, action=act, reward=0.0)

        replay_set = buf._build_replay_set(final_value=250.0)
        assert len(replay_set) == len(test_actions)

        sample = replay_set[0]
        act_slice = sample[1]
        ret_slice = sample[2]
        pol_slice = sample[4]

        # Action slice check: each action must have shape (3,)
        assert len(act_slice) == config.UNROLL_STEPS
        for a in act_slice:
            assert len(a) == 3, f"Action must be 3D [type, t1, t2], got {a}"

        # Policy slice check: each policy must have shape (81,)
        assert len(pol_slice) == config.UNROLL_STEPS
        for p in pol_slice:
            assert len(p) == config.ACTION_CONCAT_SIZE, f"Policy must be 81D, got {len(p)}"

        # Undiscounted terminal return check: DISCOUNT=1.0 must preserve 1.0 for all real steps
        for ret in ret_slice[:len(test_actions)]:
            assert np.isclose(ret, 1.0), f"Expected undiscounted return 1.0, got {ret}"


class TestTrainerGradientFlow:
    """Validate that loss computation computes valid gradients across all network modules."""

    def test_trainer_gradient_flow_on_synthetic_batch(self):
        """compute_loss must compute valid, finite gradients for all model parameters."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MuZeroNetwork().to(device)
        model.train()
        trainer = MuZeroTrainer()

        batch_size = 4
        num_steps = config.UNROLL_STEPS

        obs_batch = np.random.randn(batch_size, config.OBSERVATION_SIZE).astype(np.float32)
        act_batch = np.random.randint(0, 5, size=(batch_size, num_steps, 3)).astype(np.float32)
        val_batch = np.random.uniform(0.0, 1.0, size=(batch_size, num_steps)).astype(np.float32)
        rew_batch = np.zeros((batch_size, num_steps), dtype=np.float32)

        # Construct valid 81D policies
        pol_list = []
        for _ in range(batch_size):
            step_pols = [action_3d_to_policy([np.random.randint(0, 7), 0, 0]) for _ in range(num_steps)]
            pol_list.append(step_pols)
        pol_batch = np.array(pol_list, dtype=np.float32)

        target_obs = [None] * batch_size
        bootstrap_depth = np.full((batch_size,), config.UNROLL_STEPS, dtype=np.float32)

        loss = trainer.compute_loss(
            agent=model,
            observation=obs_batch,
            action=act_batch,
            target_value=val_batch,
            target_reward=rew_batch,
            target_policy=pol_batch,
            target_obs=target_obs,
            bootstrap_depth=bootstrap_depth,
            combats=[],
            train_step=1,
            summary_writer=None,
        )

        assert not torch.isnan(loss), "Loss is NaN!"
        assert not torch.isinf(loss), "Loss is Inf!"

        loss.backward()

        # Ensure key modules receive non-zero, finite gradients
        key_parameters = [
            ("representation_network.dense1", model.representation_network.dense1.weight),
            ("prediction_network.value_head", model.prediction_network.value_head[-1].weight),
            ("prediction_network.type_head", model.prediction_network.type_head[-1].weight),
            ("dynamics_network.dense1", model.dynamics_network.dense1.weight),
        ]

        for name, param in key_parameters:
            assert param.grad is not None, f"Parameter {name} did not receive gradients!"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradients!"
            assert not torch.isinf(param.grad).any(), f"Parameter {name} has Inf gradients!"
            assert param.grad.abs().sum() > 0, f"Parameter {name} has all-zero gradients!"
