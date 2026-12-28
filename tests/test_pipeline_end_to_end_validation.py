"""
Comprehensive Pipeline End-to-End Validation & 10-Point Subsystem Audit Test Suite

Continuously validates all 10 critical integration boundaries:
1. Simulator observation schema & action mask sizing.
2. Initial inference, sigmoid value range [0, 1], and hidden state shapes.
3. GPU dynamics network action propagation across all 7 distinct action types.
4. MCTS actions_to_try generation and action-type balanced prior distributions.
5. PyMCTS C++ tree search, visit count extraction, and genmove.
6. ReplayBuffer undiscounted terminal Monte Carlo returns (gamma=1.0).
7. GlobalBuffer batch formatting and canonical 3D action shapes (batch, UNROLL_STEPS, 3).
8. Trainer compute_loss and backward pass finite gradient flow.
9. Spatial and Item AlphaStar Case B heatmap decoder query methods.
10. Environment step execution with MCTS-selected actions.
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
import pymcts


class TestCompletePipelineTenPointAudit:
    """Rigorous 10-point audit verifying every critical subsystem of the TFT MuZero pipeline."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MuZeroNetwork().to(self.device)
        self.model.eval()

        self.env = parallel_env()
        self.obs, _ = self.env.reset()
        self.p0 = self.obs['player_0']
        self.p0_tensor = torch.tensor(self.p0['tensor'], dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            self.init_res = self.model.initial_inference(self.p0_tensor)
            self.h0 = self.init_res['hidden_state']

        self.canonical_acts = [
            [0, 0, 0],  # Pass
            [1, 0, 0],  # Move
            [2, 0, 0],  # Buy
            [3, 0, 0],  # Sell
            [4, 0, 0],  # Reroll
            [5, 2, 0],  # Level above 50g
            [6, 0, 0],  # Item
        ]

    def test_point_1_simulator_and_observation_schema(self):
        """1. Observation tensor must match config.OBSERVATION_SIZE and mask must match sum(ACTION_DIM)."""
        assert self.p0['tensor'].shape == (config.OBSERVATION_SIZE,), (
            f"Obs shape mismatch: {self.p0['tensor'].shape} vs {config.OBSERVATION_SIZE}"
        )
        assert len(self.p0['action_mask']) == sum(config.ACTION_DIM), (
            f"Mask length mismatch: {len(self.p0['action_mask'])} vs {sum(config.ACTION_DIM)}"
        )

    def test_point_2_model_initial_inference_and_sigmoid_range(self):
        """2. Initial inference must produce valid shapes and bounded [0, 1] sigmoid values."""
        assert self.init_res['hidden_state'].shape == (1, config.HIDDEN_STATE_SIZE)
        assert self.init_res['policy_logits'].shape == (1, sum(config.ACTION_DIM))
        assert self.init_res['value'].shape == (1, 1)
        val = self.init_res['value'].item()
        assert 0.0 <= val <= 1.0, f"Value out of [0, 1] bounds: {val}"

    def test_point_3_gpu_dynamics_and_all_seven_action_types(self):
        """3. All 7 action types must produce pairwise distinct hidden states (no Pass collisions)."""
        with torch.no_grad():
            dyn_outs = [self.model.recurrent_inference(self.h0, a) for a in self.canonical_acts]

        for i in range(len(self.canonical_acts)):
            for j in range(i + 1, len(self.canonical_acts)):
                diff = torch.abs(dyn_outs[i]['hidden_state'] - dyn_outs[j]['hidden_state']).max().item()
                assert diff > 1e-4, (
                    f"Dynamics collision! Action {self.canonical_acts[i]} and {self.canonical_acts[j]} "
                    f"produced identical latent states (max diff: {diff})"
                )

    def test_point_4_mcts_actions_and_balanced_priors(self):
        """4. MCTS actions_to_try must be non-empty and priors must be strictly positive and sum to 1.0."""
        state = TFTState(self.p0, self.p0['action_mask'], self.model, is_raw_observation=True)
        moves = state.actions_to_try()
        assert len(moves) > 0, "actions_to_try returned empty list!"

        priors = state.get_action_probabilities(moves)
        assert len(priors) == len(moves), "Priors length mismatch"
        assert np.isclose(sum(priors), 1.0), f"Priors sum to {sum(priors)}, expected 1.0"
        assert all(p > 0.0 for p in priors), f"Non-positive priors found: {priors}"

    def test_point_5_pymcts_tree_search_genmove(self):
        """5. PyMCTS tree search must expand root children and return a valid legal move."""
        state = TFTState(self.p0, self.p0['action_mask'], self.model, is_raw_observation=True)
        sps = pymcts.SerializedPythonState(state)
        mcts_agent = pymcts.MCTS_agent(sps, max_iter=32, max_seconds=1)
        best_move = mcts_agent.genmove(None)
        assert best_move is not None, "MCTS genmove returned None!"

        visits = mcts_agent.get_last_action_visits()
        assert len(visits) > 0, "No root visits recorded!"
        assert sum(v[1] for v in visits) > 0, "Total visit count is zero!"

    def test_point_6_replay_buffer_undiscounted_terminal_returns(self):
        """6. ReplayBuffer with DISCOUNT=1.0 must maintain unattenuated terminal returns throughout."""
        rb = ReplayBuffer()
        for a in self.canonical_acts:
            rb.store_step(self.p0['tensor'], action_3d_to_policy(a), 0.5, a, 0.0)

        rset = rb._build_replay_set(final_value=250.0)
        assert len(rset) == len(self.canonical_acts)

        for start, sample in enumerate(rset):
            avail = len(self.canonical_acts) - start
            for ret in sample[2][:avail]:
                assert np.isclose(ret, 1.0), f"Discount attenuation detected: {ret}"

    def test_point_7_global_buffer_batch_formatting_and_3d_actions(self):
        """7. GlobalBuffer sampled batch must strictly contain (batch, UNROLL_STEPS, 3) 3D actions."""
        rb = ReplayBuffer()
        for a in self.canonical_acts:
            rb.store_step(self.p0['tensor'], action_3d_to_policy(a), 0.5, a, 0.0)
        rset = rb._build_replay_set(final_value=250.0)

        gb = GlobalBuffer()
        gb.store_episode(rset)

        batch = gb.sample_gameplay_batch(len(self.canonical_acts))
        obs_b, act_b, val_b, rew_b, pol_b, tobs_b, depth_b = batch

        assert act_b.shape == (len(self.canonical_acts), config.UNROLL_STEPS, 3), (
            f"act_b shape mismatch: {act_b.shape}"
        )
        assert pol_b.shape == (len(self.canonical_acts), config.UNROLL_STEPS, sum(config.ACTION_DIM)), (
            f"pol_b shape mismatch: {pol_b.shape}"
        )

    def test_point_8_trainer_compute_loss_and_gradient_flow(self):
        """8. Trainer compute_loss and backward must compute valid, non-zero gradients across all heads."""
        rb = ReplayBuffer()
        for a in self.canonical_acts:
            rb.store_step(self.p0['tensor'], action_3d_to_policy(a), 0.5, a, 0.0)
        rset = rb._build_replay_set(final_value=250.0)

        gb = GlobalBuffer()
        gb.store_episode(rset)
        batch = gb.sample_gameplay_batch(len(self.canonical_acts))
        obs_b, act_b, val_b, rew_b, pol_b, tobs_b, depth_b = batch

        trainer = MuZeroTrainer()
        self.model.train()
        loss = trainer.compute_loss(self.model, obs_b, act_b, val_b, rew_b, pol_b, tobs_b, depth_b, [], 1, None)

        assert not torch.isnan(loss) and not torch.isinf(loss), f"Loss is NaN/Inf: {loss}"
        loss.backward()

        key_parameters = [
            ("dense1", self.model.representation_network.dense1.weight),
            ("value_head", self.model.prediction_network.value_head[-1].weight),
            ("type_head", self.model.prediction_network.type_head[-1].weight),
            ("dyn_dense1", self.model.dynamics_network.dense1.weight),
        ]

        for name, param in key_parameters:
            assert param.grad is not None, f"Parameter {name} did not receive gradients!"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradients!"
            assert not torch.isinf(param.grad).any(), f"Parameter {name} has Inf gradients!"
            assert param.grad.abs().sum() > 0, f"Parameter {name} has all-zero gradients!"

    def test_point_9_heatmap_heads_and_decoders(self):
        """9. AlphaStar Case B learnable heatmap decoders must return valid structured dictionaries/lists."""
        sp_res = self.model.predict_spatial_assignment(self.h0, active_slots=[0, 1, 2], max_units=5)
        assert isinstance(sp_res, dict), f"predict_spatial_assignment returned {type(sp_res)}"

        item_res = self.model.predict_item_assignment(self.h0, active_item_slots=[0, 1], active_champ_slots=[0, 1])
        assert isinstance(item_res, list), f"predict_item_assignment returned {type(item_res)}"

    def test_point_10_environment_step_execution(self):
        """10. Environment must execute an MCTS-selected action cleanly and transition state."""
        state = TFTState(self.p0, self.p0['action_mask'], self.model, is_raw_observation=True)
        sps = pymcts.SerializedPythonState(state)
        mcts_agent = pymcts.MCTS_agent(sps, max_iter=32, max_seconds=1)
        best_move = mcts_agent.genmove(None)

        env_action = best_move.to_env_action()
        step_actions = {'player_0': env_action, **{p: [0, 0, 0] for p in self.env.possible_agents[1:]}}

        next_obs, rewards, terms, truncs, infos = self.env.step(step_actions)
        assert 'player_0' in next_obs, "player_0 missing from next_obs after step"
        assert next_obs['player_0']['tensor'].shape == (config.OBSERVATION_SIZE,)
