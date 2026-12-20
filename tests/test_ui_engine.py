#!/usr/bin/env python3
"""Unit tests for TFT UI serialization and replay engine."""

import os
import pytest
from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env
from ui.engine import (
    serialize_champion,
    serialize_player,
    serialize_game_snapshot,
    ReplaySession,
)


def test_serialize_champion_and_player():
    env = parallel_env()
    env.reset(seed=42)

    p0 = env.PLAYERS["player_0"]
    p_data = serialize_player("player_0", p0, shop=[], is_alive=True)

    assert p_data["player_id"] == "player_0"
    assert p_data["is_alive"] is True
    assert len(p_data["board"]) == 28
    assert len(p_data["bench"]) == 9
    assert len(p_data["item_bench"]) == 10
    assert len(p_data["shop"]) == 5
    assert isinstance(p_data["synergies"], list)


def test_serialize_game_snapshot():
    env = parallel_env()
    env.reset(seed=42)

    snap = serialize_game_snapshot(env, step_idx=0, total_steps=50)

    assert snap["step_index"] == 0
    assert snap["total_steps"] == 50
    assert len(snap["players"]) == 8
    assert len(snap["scoreboard"]) == 8
    assert "current_round" in snap


def test_replay_session():
    demo_path = os.path.join(os.path.dirname(__file__), "..", "replays", "demo_game.json")
    if not os.path.isfile(demo_path):
        pytest.skip("replays/demo_game.json does not exist yet")

    session = ReplaySession(demo_path)
    summary = session.get_summary()

    assert summary["total_steps"] > 0
    assert "game_id" in summary

    snap = session.get_snapshot(0)
    assert snap["step_index"] == 0
    assert len(snap["players"]) == 8


def test_live_game_session():
    from ui.engine import LiveGameSession

    live = LiveGameSession()
    snap = live.get_snapshot()
    assert snap["step_index"] == 0
    assert "player_0" in snap["players"]

    # Step human buy action: Buy shop slot 0
    snap_after = live.step_human_action([2, 0, 0])
    assert snap_after["step_index"] == 1
    assert "player_0" in snap_after["players"]
