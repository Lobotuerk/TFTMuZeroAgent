import torch
import numpy as np
import asyncio
import os
import random
from typing import List, Optional, Any, Union, Dict, Tuple
import config

# MCTS and Model imports
from Models.MCTS_torch import EnhancedMCTS, create_enhanced_mcts
from Models.MuZero_torch_model import MuZeroNetwork
from Models.inference_client import RemoteMuZeroNetwork

# Enhanced buffer system
from Models.replay_buffer import ReplayBuffer
from Models.global_buffer import GlobalBuffer

# New observation schema system
from Models.Common_agents import extract_field_from_observation, BaseAgent

# Import TFTSet4Gym config for action dimensions
try:
    from TFTSet4Gym.tft_set4_gym.config import ACTION_DIM
    from TFTSet4Gym.tft_set4_gym.observation_schema import get_observation_schema
except ImportError:
    ACTION_DIM = [7, 37, 37]
    class _DummySchema:
        total_size = 256
    def get_observation_schema(game_mode=None):
        return _DummySchema()


class MuZeroAgent(BaseAgent):
    """
    MuZero Agent using new observation schema and Ray-free buffers

    Key improvements:
    - Uses new observation schema for field extraction
    - Ray-free buffer system with async capabilities
    - Better memory management and error handling
    - Cleaner separation of concerns
    - Support for both sync and async operations
    """
    
    def __init__(self,
                 agent_name: str = "MuZeroAgent",
                 global_buffer: Optional[Any] = None,
                 config_obj: Optional[Any] = None,
                 action_size: Optional[int] = None,
                 action_limits: Optional[List[int]] = None,
                 obs_size: Optional[int] = None,
                 simulations: Optional[int] = None,
                 weights: Optional[Dict[str, Any]] = None,
                 training: bool = True,
                 use_remote_inference: bool = False,
                 uds_path: Optional[str] = None,
                 model_version: str = "latest"):
        super().__init__(agent_name, global_buffer)

        self.config = config_obj if config_obj is not None else config

        # Read action dimensions from observation schema/config
        self.action_limits = action_limits if action_limits is not None else ACTION_DIM.copy()
        self.action_size = action_size if action_size is not None else len(self.action_limits)
        
        # Read observation size from schema if available
        if obs_size is not None:
            self.obs_size = obs_size
        else:
            schema = get_observation_schema("current_player")
            self.obs_size = schema.total_size
        
        # Set simulations from config (asymmetric budget: fast collection, deep evaluation)
        if simulations is not None:
            self.simulations = simulations
        elif training:
            self.simulations = getattr(self.config, 'COLLECTION_SIMULATIONS', getattr(self.config, 'NUM_SIMULATIONS', 20))
        else:
            self.simulations = getattr(self.config, 'EVALUATION_SIMULATIONS', getattr(self.config, 'NUM_SIMULATIONS', 100))
        
        # Model and MCTS initialization
        if use_remote_inference:
            if uds_path is None:
                uds_path = "/tmp/tft_muzero_inference.sock"
            self.model = RemoteMuZeroNetwork(uds_path, model_version=model_version)
        else:
            self.model = MuZeroNetwork()
            # Load weights if provided
            if weights is not None:
                self.load_weights_from_state_dict(weights)

            # Move model to GPU if available
            if torch.cuda.is_available():
                self.model.to('cuda')

        # Initialize Enhanced MCTS with action dimensions from schema/config
        # For TFTSet4Gym: ACTION_DIM = [7, 37, 37], so policy_size = sum(ACTION_DIM) = 81
        policy_size = sum(self.action_limits)

        self.mcts = EnhancedMCTS(
            sample_size=80,
            action_size=self.action_size,  # Read from ACTION_DIM
            action_limits=self.action_limits,  # Read from ACTION_DIM
            policy_size=policy_size,  # Calculate policy size based on action dimensions
            network=self.model
        )

        # Control exploration noise: added during training, disabled during evaluation
        self.training = training
        self.mcts.training = training

    def set_model(self, model: torch.nn.Module):
        """Update active network reference across agent, MCTS, and batch queue."""
        self.model = model
        if hasattr(self, 'mcts') and self.mcts is not None:
            self.mcts.network = model
            if hasattr(self.mcts, 'batch_queue') and self.mcts.batch_queue is not None:
                self.mcts.batch_queue.network = model

    def set_training(self, training: bool):
        """Toggle training mode and update asymmetric simulation budget."""
        self.training = training
        self.mcts.training = training
        if training:
            self.simulations = getattr(self.config, 'COLLECTION_SIMULATIONS', getattr(self.config, 'NUM_SIMULATIONS', 20))
        else:
            self.simulations = getattr(self.config, 'EVALUATION_SIMULATIONS', getattr(self.config, 'NUM_SIMULATIONS', 100))
        


        # Performance monitoring
        self.stats = {
            'total_actions': 0,
            'episodes_completed': 0,
            'buffer_stores': 0,
            'combat_encounters': 0
        }

    def _batch_select_action_impl(self, observations, masks, rewards=None, terminated=None, precomputed_results=None, **kwargs):
        batch_size = len(observations)
        if batch_size == 0:
            return []

        player_ids = kwargs.get('player_ids')

        if precomputed_results is not None:
            precomputed_list = precomputed_results
        else:
            obs_tensors = []
            for obs in observations:
                if isinstance(obs, np.ndarray):
                    obs_tensors.append(torch.from_numpy(obs).float())
                else:
                    obs_tensors.append(torch.tensor(obs, dtype=torch.float32))
            batch_tensor = torch.stack(obs_tensors)
            if torch.cuda.is_available():
                batch_tensor = batch_tensor.cuda()

            with torch.no_grad():
                network_outputs = self.model.initial_inference(batch_tensor)

            precomputed_list = []
            for i in range(batch_size):
                precomputed_list.append({
                    'hidden_state': network_outputs['hidden_state'][i].detach(),
                    'policy': network_outputs['policy_logits'][i].cpu().numpy(),
                    'value': network_outputs['value'][i].cpu().numpy(),
                })

        def run_mcts_item(i):
            obs = observations[i]
            mask = masks[i] if i < len(masks) else np.ones(sum(config.ACTION_DIM), dtype=bool)
            pc = precomputed_list[i]

            pid = player_ids[i] if player_ids and i < len(player_ids) else "default"
            game_id = "default"
            if "thread_env_" in pid:
                game_id = pid.split("_player")[0]
            elif "env_" in pid:
                game_id = pid.split("_player")[0]

            env_move, action_vector = self._generate_action_with_mcts(obs, mask, precomputed=pc, game_id=game_id)
            env_move = self._attach_heatmap_assignments(env_move, obs, pc.get('hidden_state'))

            value = 0.0
            if 'value' in pc:
                v = pc['value']
                value = float(v.item() if hasattr(v, 'item') else v)
            return env_move, action_vector, value

        import concurrent.futures

        # Use ThreadPoolExecutor to run PyMCTS searches concurrently.
        # Since we use python-freethreading (GIL disabled), this allows all 
        # games in the batch to hit the BlockingBatchInferenceQueue simultaneously, 
        # creating massive GPU batch sizes and eliminating the sequential bottleneck.
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = [executor.submit(run_mcts_item, i) for i in range(batch_size)]
            results = []
            for f in futures:
                try:
                    res = f.result(timeout=6.0)
                except Exception:
                    res = ([0, 0, 0], np.zeros(config.ACTION_CONCAT_SIZE, dtype=np.float32), 0.5)
                results.append(res)

        return results

    def load_weights_from_state_dict(self, weights: Dict[str, Any], strict: bool = False):
        """Load model weights from a state dict (no-op for remote inference) with shape adaptation."""
        if isinstance(self.model, RemoteMuZeroNetwork):
            return
        device = next(self.model.parameters()).device
        model_dict = self.model.state_dict()
        adapted_dict = {}
        for k, v in weights.items():
            if k in model_dict:
                v_tensor = torch.as_tensor(v).to(device)
                if v_tensor.shape == model_dict[k].shape:
                    adapted_dict[k] = v_tensor
                elif v_tensor.dim() == model_dict[k].dim() and v_tensor.shape[1:] == model_dict[k].shape[1:]:
                    # Adapt embedding table expansion (e.g. 20 -> 27 rows): copy existing trained rows
                    target = model_dict[k].clone()
                    min_rows = min(v_tensor.shape[0], target.shape[0])
                    target[:min_rows] = v_tensor[:min_rows]
                    adapted_dict[k] = target
                elif v_tensor.dim() == 2 and model_dict[k].dim() == 2 and v_tensor.shape[0] == model_dict[k].shape[0]:
                    # Adapt linear input projection size change (e.g. dense1 input dim reduction from opponent pooling)
                    target = model_dict[k].clone()
                    min_cols = min(v_tensor.shape[1], target.shape[1])
                    target[:, :min_cols] = v_tensor[:, :min_cols]
                    adapted_dict[k] = target

        self.model.load_state_dict(adapted_dict, strict=False)

    def load_weights(self, weights_path: str):
        """Load model weights from a specified path"""
        try:
            device = next(self.model.parameters()).device
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = torch.load(weights_path, map_location=device)
        self.load_weights_from_state_dict(weights)
        print(f"Weights loaded successfully from {weights_path}")
    
    def _attach_heatmap_assignments(self, env_move, observation, hidden_state):
        """AlphaStar Case B: If Move [1, 0, 0] or Item [6, 0, 0], query neural heatmap decoders and attach assignments."""
        env_move_list = list(env_move)
        if len(env_move_list) < 3 or hidden_state is None:
            return env_move
        flat_obs = np.asarray(observation).flatten()
        noise_temp = 0.8 if self.training else 0.0

        if env_move_list[0] == 1 and env_move_list[1] == 0 and env_move_list[2] == 0:
            if flat_obs.size >= 4952:
                board_occ = np.any(flat_obs[:3416].reshape(28, 122) != 0, axis=1)
                bench_occ = np.any(flat_obs[3416:4514].reshape(9, 122) != 0, axis=1)
                occ = np.concatenate([board_occ, bench_occ])
                active_slots = [int(i) for i in np.flatnonzero(occ)]
                level = int(flat_obs[4947]) if flat_obs.size > 4947 else 5
                assignment = self.model.predict_spatial_assignment(hidden_state, active_slots, max_units=level, noise_temperature=noise_temp)
                for u, h in assignment.items():
                    env_move_list.extend([int(u), int(h)])
                return env_move_list

        elif env_move_list[0] == 6 and env_move_list[1] == 0 and env_move_list[2] == 0:
            if flat_obs.size >= 4754:
                item_occ = np.any(flat_obs[4514:4754].reshape(10, 24) != 0, axis=1)
                active_items = [int(i) for i in np.flatnonzero(item_occ)]
                board_occ = np.any(flat_obs[:3416].reshape(28, 122) != 0, axis=1)
                bench_occ = np.any(flat_obs[3416:4514].reshape(9, 122) != 0, axis=1)
                occ = np.concatenate([board_occ, bench_occ])
                active_champs = [int(i) for i in np.flatnonzero(occ)]
                assignment = self.model.predict_item_assignment(hidden_state, active_items, active_champs, noise_temperature=noise_temp)
                for i_slot, c_slot in assignment:
                    env_move_list.extend([int(i_slot), int(c_slot)])
                return env_move_list

        return env_move

    def _select_action_impl(self, 
                     observation, action_mask, reward=None, terminated=None, precomputed_results=None) -> Tuple[List[int], np.ndarray, float]:
        """
        Select actions using MCTS with enhanced observation processing
        """
        # Generate actions using MCTS
        env_move, action_vector = self._generate_action_with_mcts(
            observation, action_mask, precomputed=precomputed_results
        )
        
        hs = precomputed_results.get('hidden_state') if precomputed_results else None
        env_move = self._attach_heatmap_assignments(env_move, observation, hs)

        # Extract value from precomputed if available
        value = 0.0
        if precomputed_results and 'value' in precomputed_results:
            v = precomputed_results['value']
            value = float(v.item() if hasattr(v, 'item') else v)

        return env_move, action_vector, value
    
    def _generate_action_with_mcts(self, 
                                   observation: np.ndarray, 
                                   mask: np.ndarray,
                                   precomputed: Optional[Dict[str, Any]] = None,
                                   game_id: str = "default") -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate actions using Enhanced MCTS
        
        Args:
            observation: Current observation
            mask: Action mask
            precomputed: Pre-computed NN results (hidden_state, policy, value)
                         to avoid redundant initial_inference
            game_id: Identifier of the game environment
        """        
        # Playout Cap Randomization (KataGo style) during training
        sims = self.simulations
        if getattr(config, 'PCR_ENABLED', False) and self.training:
            if random.random() < getattr(config, 'PCR_FULL_PROBABILITY', 0.25):
                sims = getattr(config, 'PCR_FULL_SIMULATIONS', 32)
            else:
                sims = getattr(config, 'PCR_FAST_SIMULATIONS', 4)

        # Use Enhanced MCTS for action generation
        actions, action_vector = self.mcts.generate_action(
            sims, 
            observation=observation, 
            mask=mask,
            precomputed=precomputed,
            game_id=game_id
        )
        
        return actions, action_vector
    
    def get_weights(self) -> Dict[str, Any]:
        """Get model weights for sharing/saving"""
        return self.model.state_dict()
    
    def update_weights(self, weights):
        """Update model weights (no-op for remote inference)"""
        if isinstance(self.model, RemoteMuZeroNetwork):
            return
        self.model.load_state_dict(weights)

    def save_model(self, episode):
        """Save model weights to the configured results path"""
        results_path = getattr(self.config, 'results_path', getattr(self.config, 'RESULTS_PATH', './Checkpoints'))
        if not os.path.exists(results_path):
            os.makedirs(results_path)

        path = os.path.join(results_path, f"checkpoint_{episode}")
        torch.save(self.get_weights(), path)
        print(f"Model saved to {path}")

    def get_stats(self):
        """Get performance statistics"""
        stats = self.stats.copy()
        stats['active_players'] = 1  # For now
        stats['async_buffers_enabled'] = True
        return stats

    def terminate(self, final_value, player_id=None):
        super().terminate(final_value, player_id)
        if hasattr(self, 'mcts') and self.mcts is not None:
            if player_id is None and isinstance(final_value, dict):
                game_ids = set()
                for key in final_value.keys():
                    if "thread_env_" in key:
                        game_ids.add(key.split("_player")[0])
                    elif "env_" in key:
                        game_ids.add(key.split("_player")[0])
                for g_id in game_ids:
                    self.mcts.cleanup_game(g_id)

    def reset(self):
        """Reset agent state"""
        self.stats = {
            'total_actions': 0,
            'episodes_completed': 0,
            'buffer_stores': 0,
            'combat_encounters': 0
        }



