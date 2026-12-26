#!/usr/bin/env python3
"""
TFT MCTS Implementation

This module provides MCTS-compatible classes for Teamfight Tactics (TFT)
that integrate with both the TFTSet4Gym environment and the PyMCTS library.
It unifies legacy string-based actions with modern integer-based 3D actions.
"""

import numpy as np
import random
import torch
import threading
from typing import List, Dict, Any, Optional, Tuple, Union
from Models.action_conversion import action_3d_to_policy
import sys
import os

# Add MonteCarloTreeSearch build directory to path
mcts_build_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                               'MonteCarloTreeSearch')
if mcts_build_path not in sys.path:
    sys.path.insert(0, mcts_build_path)

try:
    import pymcts
    PYMCTS_AVAILABLE = True
    MCTS_MoveBase = pymcts.MCTS_move
    MCTS_StateBase = pymcts.MCTS_state
except ImportError:
    PYMCTS_AVAILABLE = False
    MCTS_MoveBase = object
    MCTS_StateBase = object

try:
    from TFTSet4Gym.tft_set4_gym.observation_builder import COST, COST_INDEX
    _CHAMP_COST_TABLE = np.zeros(65, dtype=np.int32)
    for _name, _idx in COST_INDEX.items():
        if 0 <= _idx < 65:
            _CHAMP_COST_TABLE[_idx] = COST.get(_name, 1)
    from TFTSet4Gym.tft_set4_gym.origin_class_stats import origin_class as _ORIGIN_CLASS
    _ID_TO_CHAMP = {v: k for k, v in COST_INDEX.items()}
except Exception:
    _CHAMP_COST_TABLE = np.ones(65, dtype=np.int32)
    _ORIGIN_CLASS = {}
    _ID_TO_CHAMP = {}

# Add parent directory to access config
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import config
from Models.Common_agents import extract_field_from_observation


class TFTMove(MCTS_MoveBase):
    """
    Represents a single move/action in TFT.
    Supports both legacy string-based and modern 3D integer-based actions.
    """
    __slots__ = ['action_type', 'target_1', 'target_2', 'index', 'player_id', 
                 'shop_index', 'board_index', 'from_index', 'to_index', 'item_index']
    
    def __init__(self, action_type: Union[int, str], target_1: int = 0, target_2: int = 0, 
                 index: int = 0, player_id: str = "player_0", **kwargs):
        if PYMCTS_AVAILABLE:
            super().__init__()
        
        # Action data
        self.action_type = action_type
        self.target_1 = target_1
        self.target_2 = target_2
        self.index = index
        self.player_id = player_id
        
        # Legacy/Extra parameters support
        self.shop_index = kwargs.get('shop_index')
        self.board_index = kwargs.get('board_index')
        self.from_index = kwargs.get('from_index')
        self.to_index = kwargs.get('to_index')
        self.item_index = kwargs.get('item_index')
        
        # Map parameters bi-directionally
        if self.shop_index is not None and self.target_1 == 0 and self.shop_index != 0:
            self.target_1 = self.shop_index
        elif self.shop_index is None and action_type in [2, "buy"]:
            self.shop_index = target_1

        if self.board_index is not None and self.target_1 == 0 and self.board_index != 0:
            self.target_1 = self.board_index
        elif self.board_index is None and action_type in [3, "sell"]:
            self.board_index = target_1

        if self.from_index is not None and self.target_1 == 0 and self.from_index != 0:
            self.target_1 = self.from_index
        elif self.from_index is None and action_type in [1, "move"]:
            self.from_index = target_1

        if self.to_index is not None and self.target_2 == 0 and self.to_index != 0:
            self.target_2 = self.to_index
        elif self.to_index is None and action_type in [1, "move"]:
            self.to_index = target_2

        if self.item_index is not None and self.target_1 == 0 and self.item_index != 0:
            self.target_1 = self.item_index
        elif self.item_index is None and action_type in [6, "item"]:
            self.item_index = target_1

    def __eq__(self, other) -> bool:
        if not isinstance(other, TFTMove):
            return False
        
        return (self.action_type == other.action_type and
                self.target_1 == other.target_1 and
                self.target_2 == other.target_2 and
                self.index == other.index and
                self.player_id == other.player_id and
                self.shop_index == other.shop_index and
                self.board_index == other.board_index and
                self.from_index == other.from_index and
                self.to_index == other.to_index and
                self.item_index == other.item_index)
    
    def sprint(self) -> str:
        """String representation of the move for PyMCTS."""
        return f"TFTMove(type={self.action_type}, t1={self.target_1}, t2={self.target_2}, idx={self.index})"
    
    def __str__(self) -> str:
        return self.sprint()
    
    def __repr__(self):
        return self.sprint()

    def to_env_action(self) -> List[int]:
        """Convert to environment action format [action_type, target_1, target_2]."""
        # Map string types to integers if necessary
        type_map = {"pass": 0, "move": 1, "buy": 2, "sell": 3, "reroll": 4, "level": 5, "item": 6}
        a_type = type_map.get(self.action_type, self.action_type)
        if isinstance(a_type, str):
            a_type = 0 # Fallback
            
        return [int(a_type), int(self.target_1), int(self.target_2)]

    def to_numpy(self) -> List[float]:
        """Convert move to one-hot numpy array for neural network processing."""
        env_action = self.to_env_action()
        policy = action_3d_to_policy(env_action, action_dims=config.ACTION_DIM)
        return policy.tolist()


_GLOBAL_MOVES_CACHE = {}
_GLOBAL_MOVES_ARRAY = {}
_GLOBAL_MOVES_LOCK = threading.RLock()

def get_precreated_moves(player_id: str) -> List[TFTMove]:
    """Retrieve pre-created TFTMove objects to avoid high dynamic allocation cost."""
    global _GLOBAL_MOVES_CACHE
    if player_id in _GLOBAL_MOVES_CACHE:
        return _GLOBAL_MOVES_CACHE[player_id]
        
    with _GLOBAL_MOVES_LOCK:
        if player_id in _GLOBAL_MOVES_CACHE:
            return _GLOBAL_MOVES_CACHE[player_id]
            
        actions = []
        # Pass (0), Roll (4)
        for i in [0, 4]:
            actions.append(TFTMove(i, 0, 0, index=i, player_id=player_id))

        # Level Up (5): Macro Next Level (1), Macro Interest (2)
        for t1 in [1, 2]:
            actions.append(TFTMove(5, t1, 0, index=5, player_id=player_id))
        
        # Buy: 5 shop slots
        for i in range(5):
            actions.append(TFTMove(2, i, 0, index=2, player_id=player_id))
            
        # Sell: 37 positions
        for i in range(37):
            actions.append(TFTMove(3, i, 0, index=3, player_id=player_id))
            
        # Move (1): AlphaStar One-Shot Spatial Auto-Formation Macro Action
        # Replaces 224 noisy micro-swaps with a single macro deployment decision [1, 0, 0]
        actions.append(TFTMove(1, 0, 0, index=1, player_id=player_id))

        # Item Assign (6): AlphaStar One-Shot Spatial Item Heatmap Macro Action
        # Replaces 370 noisy permutations with a single macro item decision [6, 0, 0]
        actions.append(TFTMove(6, 0, 0, index=6, player_id=player_id))
                    
        _GLOBAL_MOVES_CACHE[player_id] = actions
        _GLOBAL_MOVES_ARRAY[player_id] = np.array([m.to_env_action() for m in actions], dtype=np.int32)
        return actions

def get_precreated_moves_and_array(player_id: str):
    with _GLOBAL_MOVES_LOCK:
        if player_id not in _GLOBAL_MOVES_ARRAY:
            get_precreated_moves(player_id)
        return _GLOBAL_MOVES_CACHE[player_id], _GLOBAL_MOVES_ARRAY[player_id]


class TFTState(MCTS_StateBase):
    """
    Represents a TFT game state for MCTS simulation.
    Unifies raw environment observations with MuZero-style recurrent inference.
    """
    
    def __init__(self, observation: Any = None, mask: Optional[np.ndarray] = None, 
                 network=None, is_raw_observation: bool = True,
                 precomputed: Optional[Dict[str, Any]] = None,
                 current_player: str = "player_0", round_num: int = 1,
                 batch_queue=None,
                 add_root_noise: bool = False,
                 **kwargs):
        if PYMCTS_AVAILABLE:
            super().__init__()
            
        self.observation = observation if observation is not None else kwargs.get('observations')
        self.mask = mask.copy() if mask is not None else self._create_default_mask()
        self.network = network
        self.is_raw_observation = is_raw_observation
        self.current_player = current_player
        self.round_num = round_num
        self.batch_queue = batch_queue
        self.add_root_noise = add_root_noise
        
        # MCTS Values
        self.hidden_state = None
        self.policy = None
        self.value = 0.5
        
        # Cache for actions to avoid redundant generation
        self._cached_actions = None
        self._occupied_slots = None
        self._items_on_bench = None
        self._shop_occupied = None
        self._shop_available = None
        self._bench_full = False
        self._gold = 0.0
        self._health = 100.0
        self._my_champ_counts = {}
        self._my_traits = {}
        if self.is_raw_observation and self.observation is not None:
            raw_t = self.observation.get('tensor') if isinstance(self.observation, dict) else self.observation
            if isinstance(raw_t, dict) and self.current_player in raw_t:
                raw_t = raw_t[self.current_player].get('tensor', raw_t[self.current_player])
            if isinstance(raw_t, np.ndarray) and raw_t.size >= 4952:
                flat = raw_t.flatten()
                board_occ = np.any(flat[:3416].reshape(28, 122) != 0, axis=1)
                bench_occ = np.any(flat[3416:4514].reshape(9, 122) != 0, axis=1)
                self._occupied_slots = np.concatenate([board_occ, bench_occ])
                self._items_on_bench = np.any(flat[4514:4754].reshape(10, 24) != 0, axis=1)
                self._shop_occupied = np.any(flat[4754:4914].reshape(5, 32) != 0, axis=1)
                self._bench_full = bool(np.all(bench_occ))
                self._health = float(flat[4945])
                self._gold = float(flat[4946])

                # Extract living champions and traits on own board and bench
                from collections import Counter
                champs_list = []
                for slot_arr in [flat[:3416].reshape(28, 122), flat[3416:4514].reshape(9, 122)]:
                    for s_i in range(len(slot_arr)):
                        if np.any(slot_arr[s_i] != 0):
                            cid = int(round(slot_arr[s_i, 0]))
                            cname = _ID_TO_CHAMP.get(cid)
                            if cname and cname != ' ':
                                champs_list.append(cname)
                self._my_champ_counts = Counter(champs_list)
                self._my_traits = Counter([t for c in champs_list for t in _ORIGIN_CLASS.get(c, [])])

                # Exact per-slot shop affordability (card present, bench has room, gold >= cost)
                self._shop_available = np.zeros(5, dtype=bool)
                if not self._bench_full and self._gold >= 1.0:
                    shop_tensor = flat[4754:4914].reshape(5, 32)
                    chosen_slot = int(flat[4914]) - 1 if flat[4914] >= 1.0 else -1
                    for i in range(5):
                        if np.any(shop_tensor[i] != 0):
                            champ_id = int(round(shop_tensor[i, 0]))
                            cost = _CHAMP_COST_TABLE[champ_id] if 0 <= champ_id < len(_CHAMP_COST_TABLE) else 1
                            if i == chosen_slot:
                                cost *= 3
                            if self._gold >= cost:
                                self._shop_available[i] = True
        
        if self.observation is not None:
            self._initialize_state(self.observation, is_raw_observation, precomputed)

    @property
    def player_turn(self):
        return True # Default for MCTS integration

    @property
    def health(self):
        if hasattr(self, '_health') and self._health is not None:
            return self._health
        if self.observation is not None:
            obs = self.observation.get(self.current_player, self.observation) if isinstance(self.observation, dict) else self.observation
            if isinstance(obs, dict) and 'tensor' in obs:
                obs = obs['tensor']
            val = extract_field_from_observation(obs, 'health')
            if val is not None:
                if isinstance(val, (np.ndarray, list)):
                    if hasattr(val, 'size'): # numpy
                        return float(val.flat[0]) if val.size > 0 else 100.0
                    return float(val[0]) if len(val) > 0 else 100.0
                return float(val)
        return 100.0

    @property
    def level(self):
        if self.observation is not None:
            val = extract_field_from_observation(self.observation, 'level')
            if val is not None:
                if isinstance(val, (np.ndarray, list)):
                    if hasattr(val, 'size'): # numpy
                        return int(val.flat[0]) if val.size > 0 else 1
                    return int(val[0]) if len(val) > 0 else 1
                return int(val)
        return 1

    @property
    def turns_for_combat(self):
        if self.observation is not None:
            val = extract_field_from_observation(self.observation, 'turns_for_combat')
            if val is not None:
                if isinstance(val, (np.ndarray, list)):
                    if hasattr(val, 'size'): # numpy
                        return int(val.flat[0]) if val.size > 0 else 0
                    return int(val[0]) if len(val) > 0 else 0
                return int(val)
        return 0

    def _initialize_state(self, observation, is_raw_observation, precomputed):
        if precomputed is not None:
            # Keep hidden_state as tensor if it already is one, otherwise convert to numpy
            hs = precomputed['hidden_state']
            if isinstance(hs, torch.Tensor):
                self.hidden_state = hs.detach()
            else:
                self.hidden_state = np.asarray(hs, dtype=np.float32).flatten()
                
            self.policy = np.asarray(precomputed['policy'], dtype=np.float32)
            self.value = np.asarray(precomputed['value'], dtype=np.float32)
        elif self.network is not None:
            with torch.no_grad():
                try:
                    device = next(self.network.parameters()).device
                except Exception:
                    device = getattr(self.network, 'device', torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                if isinstance(observation, dict):
                    obs_data = observation.get('tensor', observation)
                else:
                    obs_data = observation
                if isinstance(obs_data, torch.Tensor):
                    input_obs = obs_data.to(device)
                else:
                    input_obs = torch.tensor(obs_data, dtype=torch.float32).to(device)
                
                # Handle batching
                if input_obs.ndim == 1:
                    input_obs = input_obs.unsqueeze(0)
                elif is_raw_observation and input_obs.ndim == 3:
                    input_obs = input_obs.unsqueeze(0)
                
                if is_raw_observation:
                    res = self.network.initial_inference(input_obs)
                    if isinstance(res, tuple):
                        network_output = res[0]
                    else:
                        network_output = res
                    self.hidden_state = network_output["hidden_state"].squeeze(0).detach()
                    self.policy = network_output["policy_logits"].squeeze(0).cpu().numpy()
                    self.value = network_output["value"].squeeze(0).cpu().numpy()
                else:
                    # If not raw, observation is already a hidden state
                    self.hidden_state = input_obs.squeeze(0).detach()
                    self.policy, self.value = self.network.prediction(input_obs)
                    self.policy = self.policy.squeeze(0).cpu().numpy()
                    self.value = self.value.squeeze(0).cpu().numpy()
        else:
            self.hidden_state = observation
            self.value = 0.5

    def _create_default_mask(self) -> np.ndarray:
        return np.ones((sum(config.ACTION_DIM),), dtype=bool)

    def actions_to_try(self) -> List[TFTMove]:
        """Generate legal moves from current state, filtered by action mask using vectorized indexing."""
        all_moves, moves_arr = get_precreated_moves_and_array(self.current_player)
        if self.mask is None or not np.any(self.mask):
            return all_moves

        dims = config.ACTION_DIM  # [7, 37, 37]
        total_dim = sum(dims)
        mask = np.asarray(self.mask, dtype=bool)
        if len(mask) != total_dim:
            return all_moves

        type_mask = mask[:dims[0]]
        t1_mask = mask[dims[0]:dims[0] + dims[1]]
        t2_mask = mask[dims[0] + dims[1]:]

        types = moves_arr[:, 0]
        t1s = moves_arr[:, 1]
        t2s = moves_arr[:, 2]

        type_valid = type_mask[types]
        is_pass = (types == 0)
        is_move = (types == 1)
        is_buy = (types == 2)
        is_sell = (types == 3)
        is_reroll = (types == 4)
        is_level = (types == 5)
        is_item = (types == 6)

        has_units = self._occupied_slots is not None and np.any(self._occupied_slots)

        # 1. Buy validation: slot must be available in shop (card present, bench has room, gold >= cost)
        shop_mask_full = np.zeros(dims[1], dtype=bool)
        if self._shop_available is not None:
            shop_mask_full[:len(self._shop_available)] = self._shop_available
        elif self._shop_occupied is not None:
            can_buy = (not self._bench_full) and (self._gold >= 1.0)
            if can_buy:
                shop_mask_full[:len(self._shop_occupied)] = self._shop_occupied
        else:
            shop_mask_full[:5] = t1_mask[:5]
        buy_valid = is_buy & shop_mask_full[t1s]

        # 2. Sell validation: slot must contain a unit
        if self._occupied_slots is not None:
            occ_mask = self._occupied_slots[t1s]
            sell_valid = is_sell & occ_mask
        else:
            sell_valid = is_sell & t1_mask[t1s]

        # 3. Level validation:
        # [5, 0, 0] (buy 4xp): needs gold >= 4
        # [5, 1, 0] (macro next level): needs gold >= 4
        # [5, 2, 0] (macro above 50g): needs gold >= 54
        level_mode_valid = np.ones(len(moves_arr), dtype=bool)
        is_level_above_50 = is_level & (t1s == 2)
        if self.is_raw_observation:
            level_mode_valid[is_level_above_50] = (self._gold >= 54.0)
        level_valid = is_level & level_mode_valid

        # 4. Move validation: governed by type_valid (action_mask[1])
        move_valid = is_move

        # 5. Item validation: governed by type_valid (action_mask[6])
        item_valid = is_item

        # 6. Pass and Reroll: governed by type_valid
        pass_valid = is_pass
        reroll_valid = is_reroll

        valid = type_valid & (
            pass_valid |
            move_valid |
            buy_valid |
            sell_valid |
            reroll_valid |
            level_valid |
            item_valid
        )

        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) == 0:
            return all_moves

        return [all_moves[i] for i in valid_indices]

    def next_state(self, move: TFTMove) -> 'TFTState':
        """Apply a move to get the next game state."""
        if self.network is not None:
            if self.batch_queue is not None:
                res = self.batch_queue.predict(self.hidden_state, move.to_numpy())
                new_hidden = res["hidden_state"]
                precomputed = {
                    "hidden_state": new_hidden,
                    "policy": res["policy_logits"],
                    "value": res["value"],
                }
                return TFTState(new_hidden, self.mask, self.network, is_raw_observation=False,
                               precomputed=precomputed, current_player=self.current_player,
                               round_num=self.round_num, batch_queue=self.batch_queue)

            with torch.no_grad():
                try:
                    device = next(self.network.parameters()).device
                except Exception:
                    device = getattr(self.network, 'device', torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                # hidden_state is already a tensor on GPU
                if isinstance(self.hidden_state, torch.Tensor):
                    input_obs = self.hidden_state.unsqueeze(0).to(device)
                else:
                    input_obs = torch.tensor(self.hidden_state, dtype=torch.float32).unsqueeze(0).to(device)
                
                network_output = self.network.recurrent_inference(input_obs, move.to_numpy())
                new_hidden = network_output["hidden_state"].squeeze(0).detach()
                
                precomputed = None
                if "policy_logits" in network_output and "value" in network_output:
                    precomputed = {
                        "hidden_state": new_hidden,
                        "policy": network_output["policy_logits"].squeeze(0).cpu().numpy(),
                        "value": network_output["value"].squeeze(0).cpu().numpy()
                    }
                
                return TFTState(new_hidden, self.mask, self.network, is_raw_observation=False, 
                               precomputed=precomputed, current_player=self.current_player, 
                               round_num=self.round_num, batch_queue=self.batch_queue)
        
        # Basic state transition for prototype
        return TFTState(self.observation, self.mask, None, is_raw_observation=True,
                       current_player=self.current_player, round_num=self.round_num + 1)

    def rollout(self) -> float:
        """Estimate value of current state strictly in [0, 1]."""
        val = float(self.value.item() if hasattr(self.value, 'item') else self.value)
        return float(np.clip(val, 0.0, 1.0))

    def is_terminal(self) -> bool:
        return self.round_num > 50

    def is_self_side_turn(self) -> bool:
        return True

    def clone(self) -> 'TFTState':
        hs = self.hidden_state
        if isinstance(hs, torch.Tensor):
            hs = hs.clone()
        elif hs is not None:
            hs = hs.copy()
            
        cloned = TFTState(
            observation=hs if hs is not None else self.observation,
            mask=self.mask.copy() if self.mask is not None else None,
            network=self.network,
            is_raw_observation=False,
            current_player=self.current_player,
            round_num=self.round_num,
            batch_queue=self.batch_queue
        )
        cloned._occupied_slots = self._occupied_slots
        cloned._items_on_bench = self._items_on_bench
        return cloned

    def get_action_probabilities(self, moves: Optional[List[TFTMove]] = None) -> List[float]:
        if moves is None:
            moves = self.actions_to_try()

        if self.policy is None:
            return [1.0 / len(moves)] * len(moves)

        # Split policy into 3 independent softmax distributions per ACTION_DIM
        dims = config.ACTION_DIM  # [7, 37, 37]
        policy_arr = np.array(self.policy, dtype=np.float64, copy=True)
        blocks = np.split(policy_arr, np.cumsum(dims[:-1]))
        type_logits, t1_logits, t2_logits = [np.copy(b) for b in blocks]

        # Extract masks
        if self.mask is not None and len(self.mask) == sum(dims):
            type_mask = np.array(self.mask[:dims[0]], dtype=bool, copy=True)
            t1_mask = np.array(self.mask[dims[0]:dims[0] + dims[1]], dtype=bool, copy=True)
            t2_mask = np.array(self.mask[dims[0] + dims[1]:], dtype=bool, copy=True)
        else:
            type_mask = np.ones(dims[0], dtype=bool)
            t1_mask = np.ones(dims[1], dtype=bool)
            t2_mask = np.ones(dims[2], dtype=bool)

        def _masked_softmax(logits, mask):
            l = np.array(logits, dtype=np.float64, copy=True)
            if mask is not None and len(mask) == len(l):
                l = np.where(mask, l, -1e9)
            max_l = np.max(l)
            if max_l < -1e8:
                p = np.zeros_like(l)
                valid_cnt = np.sum(mask) if mask is not None else len(l)
                if mask is not None and valid_cnt > 0:
                    p[mask] = 1.0 / valid_cnt
                else:
                    p[:] = 1.0 / len(l)
                return p
            exp_l = np.exp(l - max_l)
            if mask is not None and len(mask) == len(l):
                exp_l = np.where(mask, exp_l, 0.0)
            sum_exp = np.sum(exp_l)
            return exp_l / sum_exp if sum_exp > 0 else np.ones_like(l) / len(l)

        type_probs = _masked_softmax(type_logits, type_mask)

        # Shop buy distribution: conditioned on shop slots 0..4
        shop_mask = np.zeros(dims[1], dtype=bool)
        shop_mask[:5] = t1_mask[:5]
        buy_probs = _masked_softmax(t1_logits, shop_mask)

        # Item bench distribution: conditioned on real item bench slots
        item_mask = np.zeros(dims[1], dtype=bool)
        if self._items_on_bench is not None and np.any(self._items_on_bench):
            item_mask[:10] = self._items_on_bench[:10]
        else:
            item_mask[:10] = t1_mask[:10]
        item_probs = _masked_softmax(t1_logits, item_mask)

        # Level up mode distribution: conditioned on macro next level (1), macro interest (2)
        level_mask = np.zeros(dims[1], dtype=bool)
        level_mask[1:3] = True
        level_probs = _masked_softmax(t1_logits, level_mask)

        # Unit sell / move source distribution: conditioned on real occupied slots
        unit_probs = _masked_softmax(t1_logits, t1_mask)

        # Move / Item destination distribution: conditioned on destination tiles
        dest_probs = _masked_softmax(t2_logits, t2_mask)

        scores = np.zeros(len(moves), dtype=np.float64)
        for i, move in enumerate(moves):
            action = move.to_env_action()
            a_type, t1, t2 = int(action[0]), int(action[1]), int(action[2])

            p_type = type_probs[a_type] if 0 <= a_type < dims[0] else 0.0

            if a_type == 0:
                # Pass: Suppress premature pass when holding excess gold above 50g interest
                if self.is_raw_observation and self._gold >= 54.0 and self.level < 8:
                    scores[i] = p_type * 0.2
                else:
                    scores[i] = p_type
            elif a_type in (1, 4, 6):
                # Move (Spatial Auto-Formation), Reroll, Item (Spatial Auto-Equip): single macro actions!
                scores[i] = p_type
            elif a_type == 5:
                # Level Up: P(Level) * P(Mode | Level)
                p_mode = level_probs[t1] if 1 <= t1 < 3 else 1.0
                effective_p = p_type
                if self.is_raw_observation and self._gold >= 54.0 and self.level < 8:
                    effective_p = max(effective_p, 0.35)
                    if t1 == 2:
                        p_mode = max(p_mode, 0.60)
                scores[i] = effective_p * p_mode
            elif a_type == 2:
                # Buy: Prior conditioned on Pair/Triple upgrade, Chosen identity, and Trait synergy!
                p_shop = buy_probs[t1] if 0 <= t1 < 5 else 0.0
                if self.is_raw_observation and 0 <= t1 < 5 and self._shop_occupied is not None and self._shop_occupied[t1]:
                    flat = self.observation.get('tensor', self.observation) if isinstance(self.observation, dict) else self.observation
                    flat = np.asarray(flat).flatten()
                    shop_tensor = flat[4754:4914].reshape(5, 32)
                    cid = int(round(shop_tensor[t1, 0]))
                    cname = _ID_TO_CHAMP.get(cid)
                    chosen_slot = int(flat[4914]) - 1 if flat[4914] >= 1.0 else -1
                    affinity_mult = 1.0
                    if cname and cname != ' ':
                        count = self._my_champ_counts.get(cname, 0)
                        if count >= 2:
                            affinity_mult += 3.5  # Immediate 2-star or 3-star upgrade!
                        elif count == 1:
                            affinity_mult += 2.0  # Holding a pair!
                        if t1 == chosen_slot:
                            affinity_mult += 3.0  # Chosen champion power spike!
                        for t in _ORIGIN_CLASS.get(cname, []):
                            if self._my_traits.get(t, 0) >= 1:
                                affinity_mult += 1.2  # Active trait synergy match!
                    scores[i] = p_type * p_shop * affinity_mult
                else:
                    scores[i] = p_type * p_shop
            elif a_type == 3:
                # Sell: P(Sell) * P(UnitSlot | Sell)
                p_unit = unit_probs[t1] if 0 <= t1 < dims[1] else 0.0
                scores[i] = p_type * p_unit
            else:
                p_t1 = t1_mask[t1] if 0 <= t1 < dims[1] else 0.0
                p_t2 = t2_mask[t2] if 0 <= t2 < dims[2] else 0.0
                scores[i] = p_type * p_t1 * p_t2

        total = scores.sum()
        if total > 0:
            raw_probs = scores / total
            # SOTA AlphaStar / KataGo epsilon-uniform prior floor (eps=0.20)
            # Guarantees all legal moves receive PUCT exploration visits, breaking policy freeze
            eps = 0.20
            floor = eps / len(moves)
            probs = ((1.0 - eps) * raw_probs + floor).tolist()
        else:
            probs = [1.0 / len(moves)] * len(moves)

        if self.add_root_noise:
            alpha = config.ROOT_DIRICHLET_ALPHA
            frac = config.ROOT_EXPLORATION_FRACTION
            noise = np.random.dirichlet([alpha] * len(probs))
            probs = ((1 - frac) * np.array(probs) + frac * noise).tolist()

        return probs
    
    def print(self):
        print(f"TFTState(player={self.current_player}, round={self.round_num}, value={self.value:.3f})")


def create_tft_state_from_env() -> TFTState:
    """Factory function for environment-based states."""
    from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env
    env = parallel_env()
    observations, infos = env.reset()
    first_player = list(observations.keys())[0]
    return TFTState(observation=observations[first_player], current_player=first_player)


if __name__ == "__main__":
    print("Testing unified TFT MCTS implementation...")
    move = TFTMove(2, target_1=2)
    print(f"Created move: {move}")
    print(f"Env action: {move.to_env_action()}")
    
    # Mock observation
    obs = np.zeros(getattr(config, 'OBSERVATION_SIZE', 5152))
    state = TFTState(obs)
    print(f"Created state: {state}")
    state.print()
