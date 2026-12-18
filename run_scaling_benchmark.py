#!/usr/bin/env python3
"""
Sequential Concurrency Scaling Benchmark for TFT MuZero Agent
Benchmarks system throughput, GPU/CPU utilization, and learning speed across worker counts.
"""

import asyncio
import argparse
import os
import sys
import time
import threading
import subprocess
import numpy as np
import psutil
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

def log(msg):
    print(msg, flush=True)

class ResourceMonitor:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.cpu_samples = []
        self.gpu_util_samples = []
        self.gpu_mem_samples = []
        self.gpu_power_samples = []
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._sample_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)

    def _sample_loop(self):
        while self.running:
            self.cpu_samples.append(psutil.cpu_percent(interval=None))
            try:
                out = subprocess.check_output([
                    'nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw',
                    '--format=csv,noheader,nounits'
                ]).decode().strip()
                parts = [float(p.strip()) for p in out.split(',')]
                self.gpu_util_samples.append(parts[0])
                self.gpu_mem_samples.append(parts[1])
                self.gpu_power_samples.append(parts[2])
            except Exception:
                pass
            time.sleep(self.interval)

    def stats(self):
        return {
            "cpu_avg": float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0,
            "cpu_peak": float(np.max(self.cpu_samples)) if self.cpu_samples else 0.0,
            "gpu_util_avg": float(np.mean(self.gpu_util_samples)) if self.gpu_util_samples else 0.0,
            "gpu_util_peak": float(np.max(self.gpu_util_samples)) if self.gpu_util_samples else 0.0,
            "gpu_vram_avg": float(np.mean(self.gpu_mem_samples)) if self.gpu_mem_samples else 0.0,
            "gpu_vram_peak": float(np.max(self.gpu_mem_samples)) if self.gpu_mem_samples else 0.0,
            "gpu_power_avg": float(np.mean(self.gpu_power_samples)) if self.gpu_power_samples else 0.0,
            "gpu_power_peak": float(np.max(self.gpu_power_samples)) if self.gpu_power_samples else 0.0,
        }

async def run_benchmark(num_workers: int, duration_sec: int, base_checkpoint: str = "./checkpoint/model_30min_trained.pth"):
    log("=" * 65)
    log(f"SCALING BENCHMARK: {num_workers} Concurrent Workers (100 MCTS Sims)")
    log(f"Device: {torch.cuda.get_device_name(0)} | Target Duration: {duration_sec}s ({duration_sec/60:.1f}m)")
    log(f"Base Checkpoint: {base_checkpoint}")
    log("=" * 65)

    os.makedirs("./checkpoint", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    monitor = ResourceMonitor(interval=1.0)
    monitor.start()

    batch_size = 64
    global_buffer = create_global_buffer(batch_size=batch_size)
    trainer = Trainer()

    agent = MuZeroAgent(
        agent_name=f"MuZero_{num_workers}w",
        global_buffer=global_buffer,
        training=True,
        simulations=config.NUM_SIMULATIONS,
    )
    if os.path.isfile(base_checkpoint):
        agent.load_weights_from_state_dict(torch.load(base_checkpoint, map_location="cuda" if torch.cuda.is_available() else "cpu"))
        log(f"[Setup] Loaded checkpoint {base_checkpoint}")

    collection_configs = [
        (agent, 2),
        (RandomAgent("Random"), 2),
        (CultistAgent(), 2),
        (DivineAgent(), 1),
        (WarlordAgent(), 1),
    ]
    agent_mgr, _ = create_custom_agent_setup(collection_configs)
    env_mgr = _MultiProcessEnvManager(num_workers=num_workers)

    run_ts = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"./logs/scale_{num_workers}w_{run_ts}"
    writer = SummaryWriter(log_dir)

    training_step = 0
    games_completed = 0
    loss_history = []
    action_times = []

    start_time = time.time()
    last_report = start_time

    try:
        while time.time() - start_time < duration_sec:
            # Run batch of games (2 parallel games per cycle for rapid experience streaming)
            games_to_run = min(num_workers, 2)
            t_game = time.perf_counter()
            results = await env_mgr.run_fixed_games(agent_mgr, games_to_run)
            dt_game = time.perf_counter() - t_game
            games_completed += len(results)

            for times in agent_mgr.last_action_times.values():
                if times > 0:
                    action_times.append(times)

            # Train on gathered experience
            train_steps_this_cycle = 0
            max_steps_to_drain = num_workers * 8
            while global_buffer.available_gameplay_batch() and train_steps_this_cycle < max_steps_to_drain:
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

            now = time.time()
            if now - last_report >= 30:
                elapsed = now - start_time
                rem = duration_sec - elapsed
                recent_loss = np.mean(loss_history[-10:]) if loss_history else 0.0
                buf_size = global_buffer.get_gameplay_buffer_size()
                avg_ms = (np.mean(action_times[-100:]) * 1000) if action_times else 0.0
                log(f"[{time.strftime('%H:%M:%S')}] Elapsed: {elapsed/60:.1f}m | Rem: {rem/60:.1f}m | Games: {games_completed} ({games_completed/(elapsed/60):.1f} g/m) | Steps: {training_step} | Loss: {recent_loss:.1f} | Act Latency: {avg_ms:.1f}ms | Buffer: {buf_size}")
                last_report = now

        monitor.stop()
        res_stats = monitor.stats()

        log("\n" + "=" * 65)
        log(f"BENCHMARK COMPLETED FOR {num_workers} WORKERS (Duration: {duration_sec/60:.1f}m)")
        log("=" * 65)
        log(f"  Games Completed       : {games_completed} ({games_completed / (duration_sec/60):.2f} games/min)")
        log(f"  Gradient Steps        : {training_step} ({training_step / (duration_sec/60):.2f} steps/min)")
        log(f"  Final Average Loss    : {np.mean(loss_history[-20:]):.2f}" if loss_history else "N/A")
        log(f"  Action Latency (Avg)  : {np.mean(action_times)*1000:.1f} ms" if action_times else "N/A")
        log(f"  CPU Utilization (Avg) : {res_stats['cpu_avg']:.1f}% (Peak: {res_stats['cpu_peak']:.1f}%) across 28 cores")
        log(f"  GPU Compute Util (Avg): {res_stats['gpu_util_avg']:.1f}% (Peak: {res_stats['gpu_util_peak']:.1f}%)")
        log(f"  GPU VRAM (Peak)       : {res_stats['gpu_vram_peak']:.1f} MB of 16,303 MB")
        log(f"  GPU Power Draw (Avg)  : {res_stats['gpu_power_avg']:.1f} W (Peak: {res_stats['gpu_power_peak']:.1f} W)")
        log("=" * 65)

        # Tournament Evaluation
        log(f"\n[Tournament] Running 2-game tournament with {num_workers}-worker trained weights (100 MCTS sims)...")
        agent.set_training(False)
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

        placements = {}
        for er in eval_results:
            for pid, place in er.placements.items():
                ag = er.agent_mapping.get(pid)
                ag_name = getattr(ag, 'agent_name', type(ag).__name__)
                placements.setdefault(ag_name, []).append(place)

        eval_mgr.shutdown()
        eval_env_mgr.stop()

        for name, places in sorted(placements.items(), key=lambda x: np.mean(x[1])):
            log(f"  {name:20s}: Mean Placement = {np.mean(places):.2f} (Placements: {places})")

        return {
            "workers": num_workers,
            "games": games_completed,
            "games_per_min": games_completed / (duration_sec / 60),
            "steps": training_step,
            "steps_per_min": training_step / (duration_sec / 60),
            "latency_ms": np.mean(action_times) * 1000 if action_times else 0.0,
            "cpu_avg": res_stats["cpu_avg"],
            "gpu_util_avg": res_stats["gpu_util_avg"],
            "gpu_power_avg": res_stats["gpu_power_avg"],
            "placement": float(np.mean(placements.get("MuZeroAgent", [8.0]))),
        }

    finally:
        monitor.stop()
        agent_mgr.shutdown()
        env_mgr.stop()
        writer.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel env workers")
    parser.add_argument("--duration", type=int, default=300, help="Duration in seconds (default: 300)")
    args = parser.parse_args()
    asyncio.run(run_benchmark(args.workers, args.duration))

if __name__ == "__main__":
    main()
