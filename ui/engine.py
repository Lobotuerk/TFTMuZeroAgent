"""TFT Set 4 Gym - Game State Serialization & Replay Engine (Phase 1)

Provides serialization of TFT game states into clean, JSON-serializable
snapshots for browser-based visualization and decision inspection.
"""

import json
import os
import time
from typing import Dict, Any, List, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from TFTSet4Gym.tft_set4_gym.stats import COST
    from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env
    from TFTSet4Gym.tft_set4_gym import origin_class_stats
except ImportError:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "TFTSet4Gym"))
    from TFTSet4Gym.tft_set4_gym.stats import COST
    from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env
    from TFTSet4Gym.tft_set4_gym import origin_class_stats


def serialize_champion(champ: Any) -> Optional[Dict[str, Any]]:
    """Serialize a Champion object to a clean JSON-ready dict."""
    if champ is None:
        return None
    name = getattr(champ, "name", "unknown")
    cost = COST.get(name, 1)
    stars = getattr(champ, "stars", 1)
    chosen = getattr(champ, "chosen", False)
    chosen_trait = str(chosen) if chosen and isinstance(chosen, str) else None
    items = [str(item) for item in getattr(champ, "items", []) if item]
    traits = list(getattr(champ, "origin", origin_class_stats.origin_class.get(name, [])))
    health = float(getattr(champ, "health", 100.0))
    max_health = float(getattr(champ, "max_health", 100.0))

    return {
        "name": name,
        "cost": cost,
        "stars": stars,
        "chosen": bool(chosen),
        "chosen_trait": chosen_trait,
        "traits": traits,
        "items": items,
        "health": health,
        "max_health": max_health,
    }


def serialize_player(player_id: str, player: Any, shop: List[Any], is_alive: bool,
                     agent_labels: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Serialize a Player's complete decision board state."""
    # 28 board slots: 4 rows (y) x 7 cols (x), row-major
    board_slots = []
    for y in range(4):
        for x in range(7):
            champ = player.board[x][y] if hasattr(player, "board") else None
            board_slots.append(serialize_champion(champ))

    # 9 bench slots
    bench_slots = []
    for i in range(9):
        champ = player.bench[i] if hasattr(player, "bench") and i < len(player.bench) else None
        bench_slots.append(serialize_champion(champ))

    # 10 item bench slots
    item_slots = []
    for i in range(10):
        item = player.item_bench[i] if hasattr(player, "item_bench") and i < len(player.item_bench) else None
        item_slots.append(str(item) if item else None)

    # 5 shop slots with traits and chosen status
    shop_cards = []
    for s in (shop or []):
        if s and s != " ":
            is_chosen = s.endswith("_c")
            if is_chosen:
                parts = s.split('_')
                base_name = parts[0]
                chosen_trait = parts[1] if len(parts) >= 3 else parts[0]
                card_cost = COST.get(base_name, 1) * 3
                card_traits = list(origin_class_stats.origin_class.get(base_name, []))
            else:
                base_name = s
                chosen_trait = None
                card_cost = COST.get(base_name, 1)
                card_traits = list(origin_class_stats.origin_class.get(base_name, []))
            shop_cards.append({
                "name": base_name,
                "cost": card_cost,
                "is_chosen": is_chosen,
                "chosen_trait": chosen_trait,
                "traits": card_traits,
            })
        else:
            shop_cards.append(None)
    while len(shop_cards) < 5:
        shop_cards.append(None)

    # Active synergies / traits with chosen +2 bonus tracking
    player_chosen = getattr(player, "chosen", None)
    chosen_trait_name = str(player_chosen) if player_chosen and isinstance(player_chosen, str) else None

    synergies = []
    comp = getattr(player, "team_composition", {})
    tiers = getattr(player, "team_tiers", {})
    for trait, count in comp.items():
        if count > 0:
            tier = tiers.get(trait, 0)
            thresholds = origin_class_stats.tiers.get(trait, [1])
            is_chosen_trait = (chosen_trait_name == trait)

            # Calculate active and next threshold intervals
            active_thresh = 0
            next_thresh = thresholds[0]
            is_max = False
            for t_val in thresholds:
                if count >= t_val:
                    active_thresh = t_val
                elif count < t_val:
                    next_thresh = t_val
                    break
            else:
                if count >= thresholds[-1]:
                    is_max = True
                    next_thresh = thresholds[-1]

            interval_str = f"{count} / {next_thresh}" if not is_max else f"{count} / {next_thresh} (MAX)"
            milestones_str = " > ".join(str(x) for x in thresholds)

            synergies.append({
                "trait": trait,
                "count": count,
                "tier": tier,
                "is_active": tier > 0,
                "is_chosen": is_chosen_trait,
                "thresholds": thresholds,
                "active_thresh": active_thresh,
                "next_thresh": next_thresh,
                "interval_str": interval_str,
                "milestones_str": milestones_str,
            })
    synergies.sort(key=lambda s: (s["tier"], s["count"]), reverse=True)

    # Level costs and exp calculation
    cur_level = int(getattr(player, "level", 1))
    cur_exp = int(getattr(player, "exp", 0))
    max_lvl = int(getattr(player, "max_level", 9))
    lvl_costs = getattr(player, "level_costs", [0, 2, 2, 6, 10, 20, 36, 56, 80, 100])
    target_cost = int(lvl_costs[cur_level]) if cur_level < len(lvl_costs) and cur_level < max_lvl else 0
    exp_to_level = max(0, target_cost - cur_exp) if cur_level < max_lvl else 0

    # Last combat outcome with resolved opponent agent label
    opp_raw = getattr(player, "last_opponent_name", None)
    opp_label = (agent_labels or {}).get(opp_raw, opp_raw)

    last_combat = {
        "won": getattr(player, "last_combat_won", None),
        "opponent": opp_label,
        "opponent_id": opp_raw,
        "damage": int(getattr(player, "last_combat_damage", 0)),
    }

    return {
        "player_id": player_id,
        "is_alive": is_alive,
        "health": int(getattr(player, "health", 0)),
        "gold": int(getattr(player, "gold", 0)),
        "level": cur_level,
        "exp": cur_exp,
        "exp_to_level": exp_to_level,
        "level_cost": target_cost,
        "exp_cost": int(getattr(player, "exp_cost", 4)),
        "max_units": int(getattr(player, "max_units", 1)),
        "num_units_in_play": int(getattr(player, "num_units_in_play", 0)),
        "win_streak": int(getattr(player, "win_streak", 0)),
        "loss_streak": int(getattr(player, "loss_streak", 0)),
        "turns_for_combat": int(getattr(player, "turns_for_combat", 10)),
        "chosen": chosen_trait_name,
        "last_combat": last_combat,
        "board": board_slots,
        "bench": bench_slots,
        "item_bench": item_slots,
        "shop": shop_cards,
        "synergies": synergies,
    }


def serialize_game_snapshot(env: Any, step_idx: int, total_steps: int,
                            last_actions: Optional[Dict[str, Any]] = None,
                            agent_labels: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Capture full 8-player state snapshot of current planning phase."""
    shops = getattr(getattr(env, "step_function", None), "shops", {})

    game_round_obj = getattr(env, "game_round", None)
    current_round = str(getattr(game_round_obj, "current_round", 1)) if game_round_obj else "1"

    players_dict = {}
    scoreboard = []

    for pid in env.possible_agents:
        player = env.PLAYERS.get(pid)
        if player is None:
            continue
        shop = shops.get(pid, [])
        alive = pid in env.agents and getattr(player, "health", 0) > 0
        p_serialized = serialize_player(pid, player, shop, is_alive=alive, agent_labels=agent_labels)
        players_dict[pid] = p_serialized

        label = (agent_labels or {}).get(pid, pid)
        scoreboard.append({
            "player_id": pid,
            "label": label,
            "health": p_serialized["health"],
            "level": p_serialized["level"],
            "gold": p_serialized["gold"],
            "is_alive": alive,
        })

    scoreboard.sort(key=lambda p: (p["is_alive"], p["health"], p["gold"]), reverse=True)

    return {
        "step_index": step_idx,
        "total_steps": total_steps,
        "current_round": current_round,
        "scoreboard": scoreboard,
        "players": players_dict,
        "last_actions": last_actions or {},
        "agent_labels": agent_labels or {},
    }


class ReplaySession:
    """Loads a deterministic trajectory JSON and provides random-access scrubbing."""

    def __init__(self, trajectory_path: str):
        self.trajectory_path = trajectory_path
        with open(trajectory_path, "r") as f:
            self.data = json.load(f)

        self.seed = self.data.get("seed", 42)
        self.steps = self.data.get("steps", [])
        self.metadata = self.data.get("metadata", {})
        self.total_steps = len(self.steps)
        self.agent_labels = self.metadata.get("agent_names", {})
        if not self.agent_labels:
            self.agent_labels = {f"player_{i}": f"Seat {i}" for i in range(8)}

        # Pre-cache all step snapshots for instantaneous scrubber dragging
        self._snapshots: Dict[int, Dict[str, Any]] = {}
        self._build_cache()

    def _build_cache(self):
        """Simulate the deterministic trajectory and cache all decision snapshots."""
        env = parallel_env()
        env.reset(seed=self.seed)

        for idx, step_data in enumerate(self.steps):
            actions = step_data.get("actions", {})
            snapshot = serialize_game_snapshot(env, idx, self.total_steps, last_actions=actions, agent_labels=self.agent_labels)
            self._snapshots[idx] = snapshot

            if env.agents:
                env.step(actions)

        # Final terminal state snapshot
        self._snapshots[self.total_steps] = serialize_game_snapshot(env, self.total_steps, self.total_steps, agent_labels=self.agent_labels)
        env.close()

    def get_snapshot(self, step_idx: int) -> Dict[str, Any]:
        """Retrieve cached snapshot for any step index [0 .. total_steps]."""
        clamped = max(0, min(step_idx, self.total_steps))
        return self._snapshots.get(clamped, {})

    def get_summary(self) -> Dict[str, Any]:
        """Get replay metadata summary."""
        return {
            "game_id": self.metadata.get("game_id", os.path.basename(self.trajectory_path)),
            "timestamp": self.metadata.get("timestamp", ""),
            "total_steps": self.total_steps,
            "seed": self.seed,
            "filepath": self.trajectory_path,
        }


class LiveGameSession:
    """Manages an interactive game where player_0 is controlled by a human and seats 1..7 by AI."""

    def __init__(self, load_latest_muzero: bool = True):
        import glob
        from Models.Common_agents import RandomAgent, CultistAgent, DivineAgent, WarlordAgent
        self.env = parallel_env()
        self.observations = self.env.reset()[0]
        self.step_index = 0
        self.last_actions: Dict[str, Any] = {}
        self.terminated: Dict[str, bool] = {pid: False for pid in self.env.possible_agents}

        self.bots: Dict[str, Any] = {}
        self.agent_labels: Dict[str, str] = {"player_0": "Human (You)"}

        # Seat 1: Latest MuZero Checkpoint
        if load_latest_muzero:
            try:
                from Models.MuZero_torch_agent import MuZeroAgent
                muzero_latest = MuZeroAgent(agent_name="MuZero_Latest", training=False, simulations=15)
                ckpt_path = os.path.join(ROOT_DIR, "checkpoint", "latest_model.pth")
                if os.path.isfile(ckpt_path):
                    muzero_latest.load_weights(ckpt_path)
                    self.bots["player_1"] = muzero_latest
                    self.agent_labels["player_1"] = "MuZero (Latest)"
            except Exception as e:
                print(f"Could not load MuZero_Latest for player_1: {e}")

        # Seat 2: Historical League Champion Checkpoint
        if load_latest_muzero:
            try:
                from Models.MuZero_torch_agent import MuZeroAgent
                league_files = sorted(glob.glob(os.path.join(ROOT_DIR, "checkpoint", "league", "*.pth")))
                if league_files:
                    champ_file = league_files[0]
                    muzero_champ = MuZeroAgent(agent_name="League_Champ", training=False, simulations=15)
                    muzero_champ.load_weights(champ_file)
                    self.bots["player_2"] = muzero_champ
                    champ_name = os.path.basename(champ_file).replace(".pth", "")
                    self.agent_labels["player_2"] = f"Champ ({champ_name[:12]})"
            except Exception as e:
                print(f"Could not load League Champion for player_2: {e}")

        # Remaining seats: Heuristics & Baselines (5 distinct meta-archetypes without replacement)
        from Models.Common_agents import get_random_meta_archetype_agents
        meta_bots = get_random_meta_archetype_agents(5)

        if "player_1" not in self.bots:
            self.bots["player_1"] = meta_bots[0]
            self.agent_labels["player_1"] = meta_bots[0].agent_type.replace("Agent", " Bot")
        if "player_2" not in self.bots:
            self.bots["player_2"] = meta_bots[1]
            self.agent_labels["player_2"] = meta_bots[1].agent_type.replace("Agent", " Bot")

        for idx in range(5):
            pid = f"player_{3 + idx}"
            self.bots[pid] = meta_bots[idx]
            self.agent_labels[pid] = meta_bots[idx].agent_type.replace("Agent", " Bot")

    def get_snapshot(self) -> Dict[str, Any]:
        return serialize_game_snapshot(
            self.env,
            step_idx=self.step_index,
            total_steps=max(self.step_index, 1),
            last_actions=self.last_actions,
            agent_labels=self.agent_labels,
        )

    def step_human_action(self, action_3d: List[int], fast_forward_round: bool = False) -> Dict[str, Any]:
        """Apply human action for player_0, query AI bots, and advance simulation.
        If action is Pass [0, 0, 0] or fast_forward_round=True, fast-forwards all remaining
        action slots so combat executes and the next round begins immediately.
        """
        processed_action = list(action_3d)

        is_pass = (processed_action == [0, 0, 0])
        should_fast_forward = is_pass or fast_forward_round

        self._step_internal(processed_action)

        if should_fast_forward:
            while self.env.agents and getattr(self.env, "actions_taken", 0) != 0:
                self._step_internal([0, 0, 0])

        return self.get_snapshot()

    def _step_internal(self, human_action: List[int]):
        actions = {}
        if "player_0" in self.env.agents and not self.terminated.get("player_0", False):
            actions["player_0"] = [int(x) for x in human_action]
        else:
            actions["player_0"] = [0, 0, 0]

        for pid, bot in self.bots.items():
            if pid in self.env.agents and not self.terminated.get(pid, False):
                obs = self.observations.get(pid)
                if obs is not None:
                    mask = obs.get("action_mask") if isinstance(obs, dict) else None
                    tensor = obs.get("tensor") if isinstance(obs, dict) else obs
                    actions[pid] = bot.select_action(tensor, mask)
                else:
                    actions[pid] = [0, 0, 0]
            else:
                actions[pid] = [0, 0, 0]

        self.last_actions = actions
        if self.env.agents:
            self.observations, rewards, self.terminated, _, _ = self.env.step(actions)
            self.step_index += 1

    def reset(self) -> Dict[str, Any]:
        self.observations = self.env.reset()[0]
        self.step_index = 0
        self.last_actions = {}
        self.terminated = {pid: False for pid in self.env.possible_agents}
        return self.get_snapshot()
