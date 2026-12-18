#!/usr/bin/env python3
"""
10-Minute Rapid Validation Training Run for TFT MuZero Agent
Runs direct GPU collection + training loop with live loss tracking and evaluation.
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

TARGET_DURATION = 10 * 60  # 600 seconds

def log(msg):
    print(msg, flush=True)

async def run_validation():
    log("=" * 65)
    log("TFT MuZero Agent: 10-Minute Rapid Validation Training Run")
    log(f"Device: {torch.cuda.get_device_name(0)} (CUDA available: {torch.cuda.is_available()})")
    log(f"Target Duration: {TARGET_DURATION} seconds ({TARGET_DURATION / 60:.1f} minutes)")
    log("=" * 65)

    os.makedirs("./checkpoint", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    # Initialize Global Buffer and Trainer
    batch_size = 64
    global_buffer = create_global_buffer(batch_size=batch_size)
    trainer = Trainer()

    # Create MuZero Agent with direct GPU access
    agent = MuZeroAgent(
        agent_name="MuZero_Learner",
        global_buffer=global_buffer,
        training=True,
        simulations=config.NUM_SIMULATIONS,
    )

    # Setup agent roster for collection (2 MuZero learners, 6 baselines for rich diversity)
    collection_configs = [
        (agent, 2),
        (RandomAgent("Random"), 2),
        (CultistAgent(), 2),
        (DivineAgent(), 1),
        (WarlordAgent(), 1),
    ]
    agent_mgr, _ = create_custom_agent_setup(collection_configs)
    env_mgr = _MultiProcessEnvManager(num_workers=2)

    # Summary writer
    run_ts = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"./logs/validation_{run_ts}"
    writer = SummaryWriter(log_dir)
    log(f"[Validation] TensorBoard logging active: {log_dir}")

    training_step = 0
    games_completed = 0
    total_samples_collected = 0
    loss_history = []
    eval_history = []

    start_time = time.time()
    last_report_time = start_time
    last_eval_time = start_time

    try:
        while time.time() - start_time < TARGET_DURATION:
            # 1. Run 1 parallel batch of games (2 concurrent games across 2 workers)
            game_t0 = time.perf_counter()
            results = await env_mgr.run_fixed_games(agent_mgr, 2)
            game_dt = time.perf_counter() - game_t0
            games_completed += len(results)

            new_samples = global_buffer.get_gameplay_buffer_size()
            total_samples_collected = new_samples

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

            # 3. Periodic Reporting (every ~30s)
            now = time.time()
            if now - last_report_time >= 30:
                elapsed = now - start_time
                rem = TARGET_DURATION - elapsed
                recent_loss = np.mean(loss_history[-10:]) if loss_history else 0.0
                log(f"[{time.strftime('%H:%M:%S')}] Elapsed: {elapsed/60:.1f}m | Remaining: {rem/60:.1f}m | Games: {games_completed} | Steps: {training_step} | Loss: {recent_loss:.2f} | Buffer: {global_buffer.get_gameplay_buffer_size()}")
                last_report_time = now

            # 4. Periodic Evaluation Benchmark (every ~2.5 minutes)
            if now - last_eval_time >= 150:
                last_eval_time = now
                log(f"\n[Validation] Running intermediate evaluation tournament at step {training_step}...")
                agent.mcts.training = False  # Disable exploration noise for evaluation
                eval_configs = [
                    (agent, 1),
                    (RandomAgent("EvalRandom"), 3),
                    (CultistAgent(), 2),
                    (DivineAgent(), 1),
                    (WarlordAgent(), 1),
                ]
                eval_mgr, _ = create_custom_agent_setup(eval_configs)
                eval_results = await env_mgr.run_fixed_games(eval_mgr, 1)
                for er in eval_results:
                    for pid, place in er.placements.items():
                        if er.agent_mapping.get(pid) is agent:
                            eval_history.append((training_step, place))
                            writer.add_scalar("evaluation/placement", place, training_step)
                            log(f"  --> Step {training_step} Evaluation Placement: {place} (1st = best, 8th = worst)")
                eval_mgr.shutdown()
                agent.mcts.training = True  # Re-enable exploration noise

        log("\n" + "=" * 65)
        log(f"[Validation] 10-Minute Validation Complete! Total steps: {training_step}, Total games: {games_completed}")
        log("=" * 65)

        # Save final checkpoint
        torch.save(agent.model.state_dict(), "./checkpoint/validated_model.pth")
        log("[Validation] Saved checkpoint to ./checkpoint/validated_model.pth")

        # Run final 2-game evaluation
        log("\n[Validation] Running final evaluation tournament...")
        agent.mcts.training = False
        eval_configs = [
            (agent, 1),
            (RandomAgent("EvalRandom"), 3),
            (CultistAgent(), 2),
            (DivineAgent(), 1),
            (WarlordAgent(), 1),
        ]
        final_mgr, _ = create_custom_agent_setup(eval_configs)
        final_results = await env_mgr.run_fixed_games(final_mgr, 2)
        final_places = []
        for er in final_results:
            for pid, place in er.placements.items():
                if er.agent_mapping.get(pid) is agent:
                    final_places.append(place)
        final_mgr.shutdown()

        mean_final = float(np.mean(final_places)) if final_places else 8.0
        log(f"[Validation] Final Evaluated Placements: {final_places} | Mean: {mean_final:.2f}")

    finally:
        agent_mgr.shutdown()
        env_mgr.stop()
        writer.close()

if __name__ == "__main__":
    asyncio.run(run_validation())
