# TFT Simulator Decision & Replay UI Design

## Overview
A lightweight, browser-based decision visualizer and interactive arena for Teamfight Tactics Set 4. Built with Python (FastAPI / ASGI) and HTML5/CSS/JavaScript, designed to run smoothly inside WSL2 without X-Server display dependencies and accessible directly on Windows at `http://localhost:8000`.

The UI focuses on **decision turns** (planning, shop buys, leveling, bench-to-board positioning, item equipping, synergy optimization) while combat rounds are computed by the simulator engine behind the scenes.

---

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        TFT Simulator Web Server                        │
│                   (FastAPI / ASGI on port 8000)                        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
         ┌──────────────────────────┴──────────────────────────┐
         ▼                                                     ▼
┌─────────────────────────┐                           ┌──────────────────┐
│       REPLAY MODE       │                           │    PLAY MODE     │
│   (Recorded Trajectory) │                           │ (Human vs Agents)│
├─────────────────────────┤                           ├──────────────────┤
│ • Loads trajectory.json │                           │ • ParallelEnv    │
│ • Step scrubber (◀ / ▶) │                           │ • Human on Seat 0│
│ • Inspect any of 8 seats│                           │ • MCTS on Seats 1-7
│ • Replay speed control  │                           │ • Click to Buy/Move
└───────────┬─────────────┘                           └────────┬─────────┘
            │                                                  │
            └──────────────────────────┬───────────────────────┘
                                       ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   Frontend Dashboard (Browser UI)                      │
├────────────────────────────────────────────────────────────────────────┤
│ • 7x4 Hex Grid Board (Champions, Star Levels, Equipped Items)          │
│ • 9-Slot Champion Bench & 10-Slot Item Bench                           │
│ • 5-Card Rolling Shop + Reroll (D) & Level Up (F) Controls             │
│ • Active Synergies Sidebar (Cultist, Ninja, Assassin, Divine, etc.)   │
│ • 8-Player Lobby Scoreboard (HP, Level, Gold, Streak Status)           │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Implementation Phases

### Phase 1: State Snapshot & Schema Serialization (`TFTSet4Gym`)
- Extract clean, comprehensive JSON state representations of planning turns from `parallel_env` and player objects.
- Payload includes:
  - **Player Status**: Health, Level, Gold, Current XP / Next XP, Streaks.
  - **Board (28 Hexes)**: Unit name, cost, star level ($1\bigstar, 2\bigstar, 3\bigstar$), chosen flag, equipped items (0–3), stats.
  - **Bench (9 Slots)**: Unit data structure.
  - **Item Bench (10 Slots)**: Component and completed item names.
  - **Shop (5 Cards)**: Champion names, costs, traits, chosen indicator.
  - **Active Traits**: Tier counts and active synergy tiers.
  - **Lobby Leaderboard**: HP, Level, Gold, and rank for all 8 players.

### Phase 2: Trajectory Auto-Saver Integration (`TFTMuZeroAgent`)
- Integrate `GameRecorder` into tournament evaluation and milestone matches in `main.py`.
- Automatically save podium matches (Rank $\le 3$) to `./replays/game_<timestamp>_step<step>_rank<rank>.json`.

### Phase 3: Web Dashboard Frontend (Single-Page HTML5/CSS/JS)
- Dark-themed auto-chess interface with:
  - 4x7 Hex board layout with unit portraits/stars and item icons.
  - 9-slot bench and 10-slot item bench.
  - 5-slot rolling shop bar with TFT hotkeys (1-5 to buy, D to reroll, F to level).
  - Active synergies sidebar with tiered badges (Bronze, Silver, Gold, Chromatic).
  - Mini scoreboard for all 8 players.

### Phase 4: Replay Engine & Interactive Timeline Scrubber
- Step-by-step frame advance (◀ / ▶) and timeline slider from Stage 1-1 to end game.
- Seat switcher allowing user to view any of the 8 players' boards.
- Action log detailing purchases, sales, item attaches, and positioning moves.

### Phase 5: Interactive Human vs. Agent Mode
- Live `parallel_env` where `player_0` is human-controlled and opponents are active MuZero / League Champion checkpoints.
- Mouse and hotkey support for buying, selling, equipping, positioning, rerolling, and passing turns.
- End-turn triggers background combat simulation and delivers the next planning phase state.
