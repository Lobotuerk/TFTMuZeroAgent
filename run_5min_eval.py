#!/usr/bin/env python3
"""
5-Minute Speed & Performance Validation with 100 MCTS Simulations
Loads previous 30-minute checkpoint, runs collection + training with NUM_SIMULATIONS=100.
"""

import asyncio
import os
import sys
import time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT_DIR)
sys.path.insert(0, ROOT_DIR)

import config
from Models.global_buffer import create_global_buffer
from Models.MuZero_torch_agent import MuZeroAgent
from Models.MuZero_torch_trainer import Trainer
from Models.Common_agents import RandomAgent, CultistAgent, DivineAgent, WarlordAgent
from Models.agent_manager import create_custom_agent_setup
from training_orchestrator import _MultiProcessEnvManager

TARGET_DURATION = 5 * 60  # 300 seconds (5 minutes)
CHECKPOINT_PATH = "./checkpoint/model_30min_trained.pth"

def log(msg):
    print(msg, flush=True)

async def run_5min():
    log("=" * 65)
    log("TFT MuZero Agent: 5-Minute Run (100 MCTS Simulations / Action)")
    log(f"Device: {torch.cuda.get_device_name(0)} (CUDA: {torch.cuda.is_available()})")
    log(f"Simulation Budget: {config.NUM_SIMULATIONS} simulations / action")
    log(f"Loading Base Checkpoint: {CHECKPOINT_PATH}")
    log(f"Target Duration: {TARGET_DURATION} seconds ({TARGET_DURATION / 60:.1f} minutes)")
    log("=" * 65)

    os.makedirs("./checkpoint", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    # Initialize Global Buffer and Trainer
    batch_size = 64
    global_buffer = create_global_buffer(batch_size=batch_size)
    trainer = Trainer()

    # Create MuZero Agent with 100 simulations and load checkpoint
    agent = MuZeroAgent(
        agent_name="MuZero_100Sims",
        global_buffer=global_buffer,
        training=True,
        simulations=config.NUM_SIMULATIONS,
    )
    if os.path.isfile(CHECKPOINT_PATH):
        agent.load_weights_from_state_dict(torch.load(CHECKPOINT_PATH, map_location="cuda" if torch.cuda.is_available() else "cpu"))
        log(f"[Setup] Successfully loaded weights from {CHECKPOINT_PATH}")
    else:
        log(f"[Setup] Warning: {CHECKPOINT_PATH} not found, starting with random weights")

    # Balanced roster for diverse play
    collection_configs = [
        (agent, 2),
        (RandomAgent("Random"), 2),
        (CultistAgent(), 2),
        (DivineAgent(), 1),
        (WarlordAgent(), 1),
    ]
    agent_mgr, _ = create_custom_agent_setup(collection_configs)
    env_mgr = _MultiProcessEnvManager(num_workers=2)

    # TensorBoard logging
    run_ts = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"./logs/run5min_100sims_{run_ts}"
    writer = SummaryWriter(log_dir)
    log(f"[Training] TensorBoard active: {log_dir}")

    training_step = 0
    games_completed = 0
    loss_history = []
    action_times = []

    start_time = time.time()
    last_report_time = start_time

    try:
        while time.time() - start_time < TARGET_DURATION:
            # 1. Run 2 parallel games
            t_game = time.perf_counter()
            results = await env_mgr.run_fixed_games(agent_mgr, 2)
            dt_game = time.perf_counter() - t_game
            games_completed += len(results)

            # Record action times from agent manager
            for times in agent_mgr.last_action_times.values():
                if times > 0:
                    action_times.append(times)

            # 2. Train on newly gathered experience
            train_steps_this_cycle = 0
            while global_buffer.available_gameplay_batch() and train_steps_this_cycle < 12:
                batch = global_buffer.read_gameplay_batch()
                if batch is None:
                    break

                loss = trainer.compute_loss(
                    agent.model,
                    batch[0], batch[1], batch[2], batch[3], batch[4], batch[5], batch[6],
                    combats=[],
                    train_step=training_step,
                    summary_writer=writer,
                )
                trainer.train_network(
                    batch,
                    combats=[],
                    agent=agent.model,
                    train_step=training_step,
                    summary_writer=writer,
                )
                training_step += 1
                train_steps_this_cycle += 1
                loss_history.append(loss.item())

            # 3. Report every 30s
            now = time.time()
            if now - last_report_time >= 30:
                elapsed = now - start_time
                rem = TARGET_DURATION - elapsed
                recent_loss = np.mean(loss_history[-10:]) if loss_history else 0.0
                buf_size = global_buffer.get_gameplay_buffer_size()
                avg_action_ms = (np.mean(action_times[-100:]) * 1000) if action_times else 0.0
                log(f"[{time.strftime('%H:%M:%S')}] Elapsed: {elapsed/60:.1f}m | Rem: {rem/60:.1f}m | Games: {games_completed} | Steps: {training_step} | Loss: {recent_loss:.2f} | Act Latency: {avg_action_ms:.1f}ms | Buffer: {buf_size}")
                last_report_time = now

        log("\n" + "=" * 65)
        log(f"[Complete] 5-Minute Run with 100 Simulations Complete!")
        log(f"Games Simulated: {games_completed} | Gradient Updates: {training_step}")
        if action_times:
            log(f"Average Action Latency (100 MCTS sims): {np.mean(action_times)*1000:.1f} ms/action")
            log(f"Median Action Latency (100 MCTS sims): {np.median(action_times)*1000:.1f} ms/action")
        log("=" * 65)

        # Save checkpoint
        out_ckpt = "./checkpoint/model_100sims_trained.pth"
        torch.save(agent.model.state_dict(), out_ckpt)
        log(f"[Checkpoint] Saved updated model to {out_ckpt}")

        # Run Tournament Benchmark with 100 simulations
        log("\n[Tournament] Running 2-game tournament evaluation with 100 MCTS simulations...")
        agent.mcts.training = False
        eval_configs = [
            (agent, 1),
            (RandomAgent("EvalRandom"), 3),
            (CultistAgent(), 2),
            (DivineAgent(), 1),
            (WarlordAgent(), 1),
        ]
        eval_mgr, _ = create_custom_agent_setup(eval_configs)
        eval_env_mgr = _MultiProcessEnvManager(num_workers=2)
        eval_results = await eval_env_mgr.run_fixed_games(eval_mgr, 2)

        placements_by_agent = {}
        for er in eval_results:
            for pid, place in er.placements.items():
                ag = er.agent_mapping.get(pid)
                ag_name = getattr(ag, 'agent_name', type(ag).__name__)
                placements_by_agent.setdefault(ag_name, []).append(place)

        eval_mgr.shutdown()
        eval_env_mgr.stop()

        log("\n" + "=" * 65)
        log("TOURNAMENT STANDINGS WITH 100 MCTS SIMULATIONS (1 = 1st, 8 = 8th)")
        log("=" * 65)
        for name, places in sorted(placements_by_agent.items(), key=lambda x: np.mean(x[1])):
            log(f"  {name:20s}: Mean Placement = {np.mean(places):.2f} (Placements: {places})")
        log("=" * 65)

    finally:
        agent_mgr.shutdown()
        env_mgr.stop()
        writer.close()

if __name__ == "__main__":
    asyncio.run(run_5min())
