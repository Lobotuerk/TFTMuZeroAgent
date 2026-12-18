#!/usr/bin/env python3
"""
30-Minute High-Performance Training Run for TFT MuZero Agent
Runs direct GPU accelerated collection + training with live loss tracking and periodic tournament evaluations.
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

TARGET_DURATION = 30 * 60  # 1800 seconds (30 minutes)

def log(msg):
    print(msg, flush=True)

async def run_30min():
    log("=" * 65)
    log("TFT MuZero Agent: 30-Minute High-Performance Training Run")
    log(f"Device: {torch.cuda.get_device_name(0)} (CUDA: {torch.cuda.is_available()})")
    log(f"Target Duration: {TARGET_DURATION} seconds ({TARGET_DURATION / 60:.1f} minutes)")
    log("=" * 65)

    os.makedirs("./checkpoint", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    # Initialize Global Buffer and Trainer
    batch_size = 64
    global_buffer = create_global_buffer(batch_size=batch_size)
    trainer = Trainer()

    # Create primary MuZero Agent
    agent = MuZeroAgent(
        agent_name="MuZero_Learner",
        global_buffer=global_buffer,
        training=True,
        simulations=config.NUM_SIMULATIONS,
    )

    # Setup balanced collection roster (2 MuZero learners, 6 diverse baselines)
    collection_configs = [
        (agent, 2),
        (RandomAgent("Random"), 2),
        (CultistAgent(), 2),
        (DivineAgent(), 1),
        (WarlordAgent(), 1),
    ]
    agent_mgr, _ = create_custom_agent_setup(collection_configs)
    env_mgr = _MultiProcessEnvManager(num_workers=4)

    # TensorBoard logging
    run_ts = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"./logs/run30min_{run_ts}"
    writer = SummaryWriter(log_dir)
    log(f"[Training] TensorBoard active: {log_dir}")

    training_step = 0
    games_completed = 0
    loss_history = []
    eval_records = []

    start_time = time.time()
    last_report_time = start_time
    last_eval_time = start_time

    try:
        while time.time() - start_time < TARGET_DURATION:
            # 1. Run 1 parallel batch of games (4 concurrent games across workers)
            results = await env_mgr.run_fixed_games(agent_mgr, 4)
            games_completed += len(results)

            # 2. Train on collected experience
            train_steps_this_cycle = 0
            while global_buffer.available_gameplay_batch() and train_steps_this_cycle < 15:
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

            # 3. Status Report every 60s
            now = time.time()
            if now - last_report_time >= 60:
                elapsed = now - start_time
                rem = TARGET_DURATION - elapsed
                recent_loss = np.mean(loss_history[-15:]) if loss_history else 0.0
                buf_size = global_buffer.get_gameplay_buffer_size()
                log(f"[{time.strftime('%H:%M:%S')}] Elapsed: {elapsed/60:.1f}m | Rem: {rem/60:.1f}m | Games: {games_completed} | Steps: {training_step} | Loss: {recent_loss:.2f} | Buffer: {buf_size}")
                last_report_time = now

            # 4. Evaluation Tournament every 5 minutes (300s)
            if now - last_eval_time >= 300:
                last_eval_time = now
                log(f"\n[Tournament] Running 5-minute milestone evaluation at step {training_step}...")
                agent.mcts.training = False
                eval_configs = [
                    (agent, 1),
                    (RandomAgent("EvalRandom"), 3),
                    (CultistAgent(), 2),
                    (DivineAgent(), 1),
                    (WarlordAgent(), 1),
                ]
                eval_mgr, _ = create_custom_agent_setup(eval_configs)
                eval_env_mgr = _MultiProcessEnvManager(num_workers=1)
                eval_results = await eval_env_mgr.run_fixed_games(eval_mgr, 1)
                for er in eval_results:
                    for pid, place in er.placements.items():
                        if er.agent_mapping.get(pid) is agent:
                            eval_records.append((training_step, place))
                            writer.add_scalar("evaluation/placement", place, training_step)
                            log(f"  >>> Step {training_step} Tournament Placement: #{place} of 8")
                eval_mgr.shutdown()
                eval_env_mgr.stop()
                agent.mcts.training = True

        log("\n" + "=" * 65)
        log(f"[Complete] 30-Minute Training Run Finished!")
        log(f"Total Games Played: {games_completed} | Total Gradient Steps: {training_step}")
        log("=" * 65)

        # Save Checkpoint
        ckpt_path = "./checkpoint/model_30min_trained.pth"
        torch.save(agent.model.state_dict(), ckpt_path)
        log(f"[Checkpoint] Saved model checkpoint to {ckpt_path}")

        # Final 3-Game Tournament Benchmark
        log("\n[Final Benchmark] Pitting trained model in 3 full tournament games...")
        agent.mcts.training = False
        eval_configs = [
            (agent, 1),
            (RandomAgent("EvalRandom"), 3),
            (CultistAgent(), 2),
            (DivineAgent(), 1),
            (WarlordAgent(), 1),
        ]
        final_mgr, _ = create_custom_agent_setup(eval_configs)
        final_env_mgr = _MultiProcessEnvManager(num_workers=1)
        final_results = await final_env_mgr.run_fixed_games(final_mgr, 3)

        placements_by_agent = {}
        for er in final_results:
            for pid, place in er.placements.items():
                ag = er.agent_mapping.get(pid)
                ag_name = getattr(ag, 'agent_name', type(ag).__name__)
                placements_by_agent.setdefault(ag_name, []).append(place)
        final_mgr.shutdown()
        final_env_mgr.stop()

        log("\n" + "=" * 65)
        log("FINAL 3-GAME TOURNAMENT RESULTS (1 = 1st, 8 = 8th)")
        log("=" * 65)
        for name, places in sorted(placements_by_agent.items(), key=lambda x: np.mean(x[1])):
            log(f"  {name:20s}: Mean Placement = {np.mean(places):.2f} (Placements: {places})")
        log("=" * 65)

    finally:
        agent_mgr.shutdown()
        env_mgr.stop()
        writer.close()

if __name__ == "__main__":
    asyncio.run(run_30min())
