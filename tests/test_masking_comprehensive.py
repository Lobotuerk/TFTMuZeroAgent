"""
Comprehensive Action Masking Verification Test Suite
Tests every action type across all game conditions (empty board, full bench, 0 gold, empty shop, interest leveling, items).
"""

import numpy as np
import pytest
import config
from Models.tft_mcts import TFTState
from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env


class TestComprehensiveActionMasking:
    def setup_method(self):
        self.env = parallel_env()
        self.obs, _ = self.env.reset()
        self.raw_obs = self.obs['player_0']

    def test_pass_always_legal(self):
        """Pass [0, 0, 0] must always be present in legal actions."""
        state = TFTState(self.raw_obs, mask=self.raw_obs['action_mask'])
        actions = [m.to_env_action() for m in state.actions_to_try()]
        assert [0, 0, 0] in actions, "Pass action [0, 0, 0] must always be legal"

    def test_move_requires_at_least_one_unit(self):
        """Move [1, 0, 0] must be illegal if player has 0 units on board and bench."""
        tensor = self.raw_obs['tensor'].copy()
        tensor[:4514] = 0.0  # Clear all 28 board and 9 bench slots
        mask = self.raw_obs['action_mask'].copy()
        mask[1] = 0  # Action mask marks move invalid
        obs = {'tensor': tensor, 'action_mask': mask}

        state = TFTState(obs, mask=mask)
        actions = [m.to_env_action() for m in state.actions_to_try()]
        assert [1, 0, 0] not in actions, "Move [1, 0, 0] must be illegal when player has zero units"

    def test_buy_masked_when_shop_slot_is_empty(self):
        """Buying slot i must be masked out when slot i in the shop is empty."""
        tensor = self.raw_obs['tensor'].copy()
        tensor[4946] = 50.0  # Ensure plenty of gold to isolate occupancy check
        # Empty out shop slot 0 (slice 4754 to 4754+32)
        tensor[4754:4754 + 32] = 0.0
        obs = {'tensor': tensor, 'action_mask': self.raw_obs['action_mask']}

        state = TFTState(obs, mask=self.raw_obs['action_mask'])
        actions = [m.to_env_action() for m in state.actions_to_try()]
        assert [2, 0, 0] not in actions, "Buy [2, 0, 0] must be masked out when shop slot 0 is empty"
        assert [2, 1, 0] in actions, "Buy [2, 1, 0] must remain legal when shop slot 1 is occupied"

    def test_buy_masked_when_bench_is_full(self):
        """Buying any shop slot must be masked out when the champion bench is full (9 units)."""
        tensor = self.raw_obs['tensor'].copy()
        # Mark all 9 bench slots as occupied (each slot is 122 floats; fill with 1.0)
        tensor[3416:4514] = 1.0
        obs = {'tensor': tensor, 'action_mask': self.raw_obs['action_mask']}

        state = TFTState(obs, mask=self.raw_obs['action_mask'])
        actions = [m.to_env_action() for m in state.actions_to_try()]
        buy_actions = [a for a in actions if a[0] == 2]
        assert len(buy_actions) == 0, f"No buy actions allowed when bench is full, got {buy_actions}"

    def test_buy_masked_when_zero_gold(self):
        """Buying any shop slot must be masked out when player has 0 gold."""
        tensor = self.raw_obs['tensor'].copy()
        tensor[4946] = 0.0  # Set gold to 0
        mask = self.raw_obs['action_mask'].copy()
        mask[2] = 0  # Action mask marks buy invalid
        obs = {'tensor': tensor, 'action_mask': mask}

        state = TFTState(obs, mask=mask)
        actions = [m.to_env_action() for m in state.actions_to_try()]
        buy_actions = [a for a in actions if a[0] == 2]
        assert len(buy_actions) == 0, "No buy actions allowed when player has 0 gold"

    def test_buy_masked_when_unaffordable(self):
        """Buying slot i must be masked out if card cost > player gold."""
        from TFTSet4Gym.tft_set4_gym.observation_builder import COST_INDEX
        tensor = self.raw_obs['tensor'].copy()
        tensor[4946] = 2.0  # 2 gold
        tensor[4914] = 0.0  # Clear chosen modifier so base costs apply
        # Slot 0: Ahri (cost 4)
        tensor[4754 + 0*32 : 4754 + 1*32] = COST_INDEX['ahri']
        # Slot 1: Diana (cost 1)
        tensor[4754 + 1*32 : 4754 + 2*32] = COST_INDEX['diana']
        obs = {'tensor': tensor, 'action_mask': self.raw_obs['action_mask']}

        state = TFTState(obs, mask=self.raw_obs['action_mask'])
        actions = [m.to_env_action() for m in state.actions_to_try()]
        assert [2, 0, 0] not in actions, "Buy slot 0 (Ahri, 4g) MUST BE MASKED OUT when player has 2g"
        assert [2, 1, 0] in actions, "Buy slot 1 (Diana, 1g) MUST BE LEGAL when player has 2g"

    def test_sell_only_legal_for_occupied_slots(self):
        """Selling slot i must be illegal if slot i is empty, and legal if occupied."""
        tensor = self.raw_obs['tensor'].copy()
        # Clear board entirely except board slot 0
        tensor[:3416] = 0.0
        tensor[0:122] = 1.0  # Occupy board slot 0
        tensor[3416:4514] = 0.0  # Clear bench entirely
        obs = {'tensor': tensor, 'action_mask': self.raw_obs['action_mask']}

        state = TFTState(obs, mask=self.raw_obs['action_mask'])
        actions = [m.to_env_action() for m in state.actions_to_try()]
        sell_actions = [a for a in actions if a[0] == 3]

        # Board slot 0 is target_1 = 0
        assert [3, 0, 0] in sell_actions, "Board slot 0 must be sellable because it is occupied"
        # Board slot 1 (target_1 = 1) is empty
        assert [3, 1, 0] not in sell_actions, "Board slot 1 must NOT be sellable because it is empty"
        assert len(sell_actions) == 1, f"Expected exactly 1 sell action, got {len(sell_actions)}"

    def test_reroll_requires_2_gold(self):
        """Reroll [4, 0, 0] requires at least 2 gold and meeting interest threshold."""
        tensor = self.raw_obs['tensor'].copy()
        tensor[4946] = 50.0  # Meet interest threshold
        obs = {'tensor': tensor, 'action_mask': self.raw_obs['action_mask']}
        mask = self.raw_obs['action_mask'].copy()
        mask[4] = 0  # Under 2 gold
        state_no_gold = TFTState(obs, mask=mask)
        assert [4, 0, 0] not in [m.to_env_action() for m in state_no_gold.actions_to_try()]

        mask[4] = 1  # At least 2 gold
        state_with_gold = TFTState(obs, mask=mask)
        assert [4, 0, 0] in [m.to_env_action() for m in state_with_gold.actions_to_try()]

    def test_reroll_pruned_below_interest_threshold(self):
        """Reroll [4, 0, 0] must be pruned when gold < 50 and health > 25 to prevent early bankruptcy."""
        tensor = self.raw_obs['tensor'].copy()
        tensor[4945] = 100.0  # Healthy
        tensor[4946] = 20.0   # 20 gold (has 2 gold, but below 50g interest threshold)
        mask = self.raw_obs['action_mask'].copy()
        mask[4] = 1
        obs = {'tensor': tensor, 'action_mask': mask}
        state = TFTState(obs, mask=mask)
        assert [4, 0, 0] not in [m.to_env_action() for m in state.actions_to_try()]

        # When health is low (<= 25), emergency reroll is permitted
        tensor[4945] = 20.0  # Lethal danger
        obs_danger = {'tensor': tensor, 'action_mask': mask}
        state_danger = TFTState(obs_danger, mask=mask)
        assert [4, 0, 0] in [m.to_env_action() for m in state_danger.actions_to_try()]

    def test_level_up_modes_and_interest_threshold(self):
        """Level above 50g interest [5, 2, 0] must be illegal when gold < 54, legal when gold >= 54."""
        tensor = self.raw_obs['tensor'].copy()
        tensor[4946] = 20.0  # 20 gold (can level, but not above 50g)
        mask = self.raw_obs['action_mask'].copy()
        mask[5] = 1
        obs = {'tensor': tensor, 'action_mask': mask}

        state_20g = TFTState(obs, mask=mask)
        actions_20g = [m.to_env_action() for m in state_20g.actions_to_try()]
        assert [5, 0, 0] not in actions_20g, "Atomic level [5, 0, 0] is pruned from MCTS actions"
        assert [5, 1, 0] in actions_20g, "Level to next [5, 1, 0] should be legal at 20g"
        assert [5, 2, 0] not in actions_20g, "Level above 50g [5, 2, 0] MUST BE ILLEGAL at 20g"

        # Now test with 55 gold
        tensor[4946] = 55.0
        obs_55g = {'tensor': tensor, 'action_mask': mask}
        state_55g = TFTState(obs_55g, mask=mask)
        actions_55g = [m.to_env_action() for m in state_55g.actions_to_try()]
        assert [5, 2, 0] in actions_55g, "Level above 50g [5, 2, 0] MUST BE LEGAL at 55g"

    def test_item_placement_masking(self):
        """Item placement [6, 0, 0] must be illegal when item bench is empty."""
        mask = self.raw_obs['action_mask'].copy()
        mask[6] = 0  # No items
        state_no_items = TFTState(self.raw_obs, mask=mask)
        assert [6, 0, 0] not in [m.to_env_action() for m in state_no_items.actions_to_try()]

        mask[6] = 1  # Has items
        state_with_items = TFTState(self.raw_obs, mask=mask)
        assert [6, 0, 0] in [m.to_env_action() for m in state_with_items.actions_to_try()]
