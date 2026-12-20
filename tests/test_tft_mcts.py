#!/usr/bin/env python3
"""
Test suite for TFT MCTS implementation using TDD approach.

This test file defines the expected behavior of TFT MCTS integration
before implementing the actual functionality.
"""

import pytest
import numpy as np
import sys
import os
import config

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Test imports - these will initially fail until we implement them
try:
    from Models.tft_mcts import TFTMove, TFTState
    from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env
    MCTS_AVAILABLE = True
except ImportError:
    MCTS_AVAILABLE = False

# Skip all tests if MCTS components not available
pytestmark = pytest.mark.skipif(not MCTS_AVAILABLE, reason="TFT MCTS components not implemented yet")


class TestTFTMove:
    """Test the TFT move class for MCTS integration."""
    
    def test_move_creation(self):
        """Test that we can create different types of TFT moves."""
        # Test shop purchase move
        buy_move = TFTMove(action_type="buy", shop_index=0, player_id="player_0")
        assert buy_move.action_type == "buy"
        assert buy_move.shop_index == 0
        assert buy_move.player_id == "player_0"
        
        # Test sell move
        sell_move = TFTMove(action_type="sell", board_index=5, player_id="player_0")
        assert sell_move.action_type == "sell"
        assert sell_move.board_index == 5
        
        # Test move units on board
        move_unit = TFTMove(action_type="move", from_index=0, to_index=7, player_id="player_0")
        assert move_unit.action_type == "move"
        assert move_unit.from_index == 0
        assert move_unit.to_index == 7
        
        # Test level up move
        level_move = TFTMove(action_type="level", player_id="player_0")
        assert level_move.action_type == "level"
        
        # Test reroll move
        reroll_move = TFTMove(action_type="reroll", player_id="player_0")
        assert reroll_move.action_type == "reroll"

        # Test item assignment move
        item_move = TFTMove(action_type="item", item_index=2, target_2=14, player_id="player_0")
        assert item_move.action_type == "item"
        assert item_move.item_index == 2
        assert item_move.to_env_action() == [6, 2, 14]

    def test_move_equality(self):
        """Test that move equality works correctly."""
        move1 = TFTMove(action_type="buy", target_1=0, player_id="player_0")
        move2 = TFTMove(action_type="buy", target_1=0, player_id="player_0")
        move3 = TFTMove(action_type="buy", target_1=1, player_id="player_0")
        
        assert move1 == move2
        assert move1 != move3

    def test_move_string_representation(self):
        """Test that moves have meaningful string representations."""
        buy_move = TFTMove(action_type="buy", shop_index=2, player_id="player_0")
        move_str = str(buy_move)
        assert "buy" in move_str.lower()
        assert "2" in move_str


class TestTFTState:
    """Test the TFT game state class for MCTS integration."""
    
    def test_state_creation_from_env(self):
        """Test that we can create a TFT state from environment observation."""
        env = parallel_env()
        observations, infos = env.reset()
        
        # Get observation for first player
        first_player = list(observations.keys())[0]
        observation = observations[first_player]
        
        # Create TFT state from observation
        tft_state = TFTState(observations=observations, current_player=first_player)
        
        assert tft_state.current_player == first_player
        assert tft_state.observation is not None
        assert len(tft_state.observation) == len(observations)

    def test_exact_item_move_filtering(self):
        """Verify that exactly num_items * num_units valid item moves are generated."""
        # 1 unit on board slot 0, 1 item on bench slot 0
        obs = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
        obs[0] = 1.0       # board unit at slot 0
        obs[4514] = 1.0    # item at bench slot 0
        mask = np.ones(sum(config.ACTION_DIM), dtype=bool)

        state = TFTState(obs, mask=mask)
        moves = state.actions_to_try()
        item_moves = [m for m in moves if m.action_type == 6]
        assert len(item_moves) == 1, f"Expected exactly 1 item move, got {len(item_moves)}"
        assert item_moves[0].to_env_action() == [6, 0, 0]

        # 2 units on board (slots 0, 1) and 2 items on bench (slots 0, 1) -> 4 valid item moves
        obs[122] = 1.0
        obs[4514 + 24] = 1.0
        state2 = TFTState(obs, mask=mask)
        item_moves2 = [m for m in state2.actions_to_try() if m.action_type == 6]
        assert len(item_moves2) == 4, f"Expected 4 item moves (2 items x 2 units), got {len(item_moves2)}"

    def test_state_actions_to_try(self):
        """Test that the state can generate valid moves."""
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        moves = tft_state.actions_to_try()
        
        # Should return a list of TFTMove objects
        assert isinstance(moves, list)
        assert len(moves) > 0
        assert all(isinstance(move, TFTMove) for move in moves)
        
        # Should include basic actions like reroll, level, buy
        action_types = [move.action_type for move in moves]
        assert 4 in action_types or 5 in action_types

    def test_state_next_state(self):
        """Test that we can apply a move to get the next state."""
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        moves = tft_state.actions_to_try()
        
        if moves:
            # Apply first valid move
            next_state = tft_state.next_state(moves[0])
            
            assert isinstance(next_state, TFTState)
            assert next_state != tft_state  # Should be different state
            # Player might change to next player or stay same depending on game phase
            assert next_state.current_player is not None

    def test_state_is_terminal(self):
        """Test terminal state detection."""
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        
        # Fresh game should not be terminal
        assert not tft_state.is_terminal()

    def test_state_is_self_side_turn(self):
        """Test turn detection for MCTS."""
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        
        # Should return boolean
        result = tft_state.is_self_side_turn()
        assert isinstance(result, bool)

    def test_state_rollout(self):
        """Test random rollout simulation."""
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        
        # Rollout should return a probability between 0 and 1
        result = tft_state.rollout()
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0


try:
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'MonteCarloTreeSearch'))
    import pymcts
    _MCTS_MOVE_BASE = pymcts.MCTS_move
    _MCTS_STATE_BASE = pymcts.MCTS_state
except ImportError:
    _MCTS_MOVE_BASE = object
    _MCTS_STATE_BASE = object


class TFTMoveWrapper(_MCTS_MOVE_BASE):
    """Wrapper to make TFTMove compatible with PyMCTS."""
    
    def __init__(self, tft_move):
        super().__init__()
        self.tft_move = tft_move
    
    def __eq__(self, other):
        if isinstance(other, TFTMoveWrapper):
            return self.tft_move == other.tft_move
        return False
    
    def sprint(self):
        return str(self.tft_move)


class TFTStateWrapper(_MCTS_STATE_BASE):
    """Wrapper to make TFTState compatible with PyMCTS."""
    
    def __init__(self, tft_state):
        super().__init__()
        self.tft_state = tft_state
    
    def actions_to_try(self):
        """Return wrapped moves for PyMCTS."""
        tft_moves = self.tft_state.actions_to_try()
        return [TFTMoveWrapper(move) for move in tft_moves]
    
    def next_state(self, move):
        """Apply move and return wrapped next state."""
        if isinstance(move, TFTMoveWrapper):
            next_tft_state = self.tft_state.next_state(move.tft_move)
            return TFTStateWrapper(next_tft_state)
        raise ValueError(f"Expected TFTMoveWrapper, got {type(move)}")
    
    def rollout(self):
        """Delegate to TFT state rollout."""
        return self.tft_state.rollout()
    
    def is_terminal(self):
        """Delegate to TFT state terminal check."""
        return self.tft_state.is_terminal()
    
    def is_self_side_turn(self):
        """Delegate to TFT state turn check."""
        return self.tft_state.is_self_side_turn()
    
    def print(self):
        """Print state information."""
        print(str(self.tft_state))
    
    def clone(self):
        """Create deep copy."""
        return TFTStateWrapper(self.tft_state.clone())


class TestTFTMCTSIntegration:
    """Test integration of TFT with PyMCTS library."""
    
    @pytest.mark.skipif(False, reason="Testing PyMCTS integration")
    def test_pymcts_integration(self):
        """Test that TFT classes work with PyMCTS library."""
        if _MCTS_MOVE_BASE is object:
            pytest.skip("PyMCTS not available for integration testing")
            
        # Create TFT state
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        wrapped_state = TFTStateWrapper(tft_state)
        
        moves = wrapped_state.actions_to_try()
        assert isinstance(moves, list)
        assert len(moves) > 0
        
        if moves:
            next_state = wrapped_state.next_state(moves[0])
            assert isinstance(next_state, TFTStateWrapper)
        
        result = wrapped_state.rollout()
        assert 0.0 <= result <= 1.0
        
        print("✅ PyMCTS interface compatibility confirmed")

    def test_full_agent_integration(self):
        """Test MCTS agent creation with TFT state."""
        if _MCTS_MOVE_BASE is object:
            pytest.skip("PyMCTS not available for integration testing")
        try:
            import pymcts
            from Models.tft_mcts import create_tft_state_from_env
            
            tft_state = create_tft_state_from_env()
            serialized_state = pymcts.SerializedPythonState(tft_state)
            agent = pymcts.MCTS_agent(serialized_state, max_iter=10, max_seconds=1)
            
            move = agent.genmove(None)
            assert move is not None
            
        except ImportError:
            pytest.skip("PyMCTS not available for integration testing")

    def test_performance_basic(self):
        """Test basic performance characteristics."""
        env = parallel_env()
        observations, infos = env.reset()
        first_player = list(observations.keys())[0]
        
        tft_state = TFTState(observations=observations, current_player=first_player)
        
        # Generating moves should be reasonably fast
        import time
        start_time = time.time()
        moves = tft_state.actions_to_try()
        elapsed = time.time() - start_time
        
        assert elapsed < 1.0, f"Move generation took too long: {elapsed:.3f}s"
        assert len(moves) > 0, "Should generate at least some moves"


if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v"])