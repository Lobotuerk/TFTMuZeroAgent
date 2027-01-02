"""
Enhanced TFT MuZero Agent Training Script

Main entry point for training and evaluating TFT AI agents using
the TrainingOrchestrator with the explicit RL lifecycle:

    Collect -> Train -> Sync -> Evaluate
"""

import asyncio
import argparse
import random
import sys
import time
from typing import Optional

import config
from training_orchestrator import (
    TrainingOrchestrator,
    TrainingConfig,
)

from Models.MuZero_torch_agent import MuZeroNetwork as TFTNetwork
from Models.inference_server import UDSInferenceServer


def _build_config(args) -> TrainingConfig:
    cfg = TrainingConfig()
    cfg.concurrent_games = getattr(args, "concurrent_games", config.CONCURRENT_GAMES)
    cfg.collect_games_per_batch = getattr(args, "collect_games", config.COLLECT_GAMES_PER_BATCH)
    cfg.evaluation_games = getattr(args, "eval_games", config.EVALUATION_GAMES)
    cfg.evaluation_concurrent = getattr(args, "eval_concurrent", config.EVALUATION_CONCURRENT_GAMES)
    cfg.max_batch_size = getattr(args, "batch_size", config.BATCH_SIZE)
    cfg.starting_train_step = getattr(args, "starting_episode", 0)
    cfg.run_name = getattr(args, "run_name", "")
    return cfg


async def train_server_mode(args):
    """GPU-bound Training Server process with HTTP API."""
    import base64
    import os
    import pickle
    import psutil
    import shutil
    from datetime import datetime as dt
    import torch
    from aiohttp import web

    print("=== Training Server Mode (HTTP API) ===")
    cfg = _build_config(args)
    orch = TrainingOrchestrator(cfg)

    from Models.global_buffer import create_global_buffer
    from Models.MuZero_torch_agent import MuZeroAgent
    from Models.MuZero_torch_trainer import Trainer as MuZeroTrainer

    orch.promotion_count = 0
    orch.global_buffer = create_global_buffer(cfg.max_batch_size)

    orch.current_model = MuZeroAgent(
        action_size=3,
        action_limits=config.ACTION_DIM,
        obs_size=config.OBSERVATION_SIZE,
        simulations=config.NUM_SIMULATIONS,
        global_buffer=orch.global_buffer,
        config_obj=cfg,
    )
    orch.trainer = MuZeroTrainer()

    from concurrent.futures import ThreadPoolExecutor
    orch._train_executor = ThreadPoolExecutor(max_workers=1)
    orch.summary_writer = orch._build_logger()

    os.makedirs("./checkpoint", exist_ok=True)

    if args.starting_episode > 0:
        step_path = f"./checkpoint/current_{args.starting_episode}"
        if os.path.isfile(step_path):
            orch.current_model.model.load_state_dict(torch.load(step_path))
            orch.training_step = args.starting_episode
            print(f"Resumed from checkpoint step {orch.training_step}")
    else:
        import glob
        checkpoints = glob.glob("./checkpoint/current_*")
        if checkpoints and os.path.isfile("./checkpoint/latest_model.pth"):
            steps = []
            for ckpt in checkpoints:
                try:
                    steps.append(int(ckpt.split("current_")[-1]))
                except ValueError:
                    pass
            if steps:
                latest_step = max(steps)
                step_path = f"./checkpoint/current_{latest_step}"
                try:
                    orch.current_model.model.load_state_dict(torch.load(step_path))
                    orch.training_step = latest_step
                    print(f"Auto-detected and resumed from checkpoint step {orch.training_step}")
                except Exception as e:
                    print(f"Failed to load latest checkpoint {step_path}: {e}. Falling back to default latest_model.pth.")
                    try:
                        orch.current_model.model.load_state_dict(torch.load("./checkpoint/latest_model.pth"))
                        print("Found existing latest_model.pth checkpoint, loaded to training server.")
                    except Exception:
                        pass
        elif os.path.isfile("./checkpoint/latest_model.pth"):
            try:
                orch.current_model.model.load_state_dict(torch.load("./checkpoint/latest_model.pth"))
                print("Found existing latest_model.pth checkpoint, loaded to training server.")
            except Exception:
                pass

    original_save_current = orch.save_current_checkpoint
    def custom_save_current():
        original_save_current()
        try:
            torch.save(orch.current_model.model.state_dict(), "./checkpoint/latest_model.pth")
            print(f"[Server] Synced latest weights to latest_model.pth at step {orch.training_step} (Gameplay Buffer Size: {len(orch.global_buffer.gameplay_buffer)})")
        except Exception as e:
            print(f"Error syncing latest_model.pth: {e}")
    orch.save_current_checkpoint = custom_save_current

    torch.save(orch.current_model.model.state_dict(), "./checkpoint/latest_model.pth")
    if not os.path.isfile("./checkpoint/best_model.pth"):
        torch.save(orch.current_model.model.state_dict(), "./checkpoint/best_model.pth")

    # Create best_model agent for inference server
    orch.best_model = MuZeroAgent(
        action_size=3,
        action_limits=config.ACTION_DIM,
        obs_size=config.OBSERVATION_SIZE,
        simulations=config.NUM_SIMULATIONS,
        global_buffer=orch.global_buffer,
        config_obj=cfg,
    )
    if os.path.isfile("./checkpoint/best_model.pth"):
        orch.best_model.model.load_state_dict(torch.load("./checkpoint/best_model.pth"))
        print("Loaded best_model.pth to inference server best model.")

    # Start UDS inference server
    inference_models = {
        "latest": orch.current_model.model,
        "best": orch.best_model.model,
    }
    inference_server = UDSInferenceServer("/tmp/tft_muzero_inference.sock", inference_models)
    server_task = asyncio.create_task(inference_server.start())
    print("UDS Inference server started on /tmp/tft_muzero_inference.sock")

    async def handle_experience(request):
        experience_type = request.headers.get("X-Experience-Type", "")
        if experience_type not in ("gameplay", "combat"):
            return web.Response(status=400, text="Invalid or missing X-Experience-Type header")

        mem = psutil.virtual_memory()
        threshold = getattr(config, "MEMORY_THRESHOLD", 85.0)
        critical_threshold = getattr(config, "CRITICAL_MEMORY_THRESHOLD", 95.0)

        if mem.percent > critical_threshold:
            print(f"[Server] Critical memory threshold exceeded ({mem.percent}% > {critical_threshold}%). Triggering backpressure (503).")
            return web.Response(status=503, reason="Service Unavailable (Critical Memory)", text="Critical memory usage too high")

        skip_memory_buffer = False
        if mem.percent > threshold:
            orch.global_buffer.drain_memory_to_disk()
            skip_memory_buffer = True
            print(f"[Server] Memory threshold exceeded ({mem.percent}% > {threshold}%). Spill-to-disk active (bypassing in-memory buffer).")

        body = await request.read()
        try:
            data = pickle.loads(body)
        except Exception:
            return web.Response(status=400, text="Invalid pickle data")
        if experience_type == "gameplay":
            orch.global_buffer.add_gameplay_experience(data, skip_memory_buffer=skip_memory_buffer)
        else:
            for sample in data:
                orch.global_buffer.store_combat(sample)
        return web.Response(status=200)

    async def handle_weights(request):
        name = request.match_info["name"]
        if name not in ("best", "latest"):
            return web.Response(status=404, text="Invalid weight name")
        path = f"./checkpoint/{name}_model.pth"
        if not os.path.isfile(path):
            return web.Response(status=404, text=f"Weights file not found: {path}")
        if_modified_since = request.headers.get("If-Modified-Since")
        if if_modified_since:
            try:
                since = dt.fromisoformat(if_modified_since)
                mtime = dt.fromtimestamp(os.path.getmtime(path))
                if mtime <= since:
                    return web.Response(status=304)
            except (ValueError, OSError):
                pass
        with open(path, "rb") as f:
            data = f.read()
        last_modified = dt.fromtimestamp(os.path.getmtime(path)).isoformat()
        encoded_weights = base64.b64encode(data).decode('utf-8')
        body = {
            "step": orch.training_step,
            "weights": encoded_weights,
            "promotion_count": getattr(orch, "promotion_count", 0),
        }
        return web.json_response(body, headers={"Last-Modified": last_modified})

    async def handle_promote_best(request):
        try:
            orch.global_buffer.clear_all_gameplay_data()
            orch.promotion_count += 1
            print(f"[Server] Model promoted. Cleared gameplay data. promotion_count={orch.promotion_count}")
            shutil.copy("./checkpoint/latest_model.pth", "./checkpoint/best_model.pth")
            return web.Response(status=200)
        except Exception:
            return web.Response(status=500, text="Failed to promote best model")

    async def handle_health(request):
        return web.json_response({
            "status": "ok",
            "step": orch.training_step,
            "gameplay_buffer_size": len(orch.global_buffer.gameplay_buffer),
            "combat_buffer_size": orch.global_buffer.combat_buffer.size,
        })

    app = web.Application(client_max_size=0)
    app.router.add_get("/api/v1/health", handle_health)
    app.router.add_post("/api/v1/experience", handle_experience)
    app.router.add_get("/api/v1/weights/{name}", handle_weights)
    app.router.add_post("/api/v1/weights/promote_best", handle_promote_best)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, config.SERVER_HOST, config.SERVER_PORT)
    await site.start()
    print(f"HTTP API server listening on {config.SERVER_HOST}:{config.SERVER_PORT}")

    orch.training_active = True
    try:
        while orch.training_active:
            trained = False
            while orch.training_active and orch.has_batch_ready() and orch.training_step < args.max_steps:
                trained_this_step = await orch._train_step()
                if trained_this_step:
                    trained = True
                    await asyncio.sleep(0.001)
                else:
                    break
            if not trained:
                await asyncio.sleep(1.0)
    except KeyboardInterrupt:
        print("\nTraining server stopped.")
    finally:
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
        await runner.cleanup()
        orch._train_executor.shutdown(wait=False)
    return True


async def worker_mode(args):
    """CPU-bound Game Collection or Evaluation Worker process (HTTP client)."""
    import base64
    import os
    import pickle
    import io
    import torch
    import sys
    import aiohttp

    worker_id = getattr(args, "worker_id", 0)
    worker_role = getattr(args, "worker_role", "collector")
    server_url = f"http://{config.WORKERS_HOST}:{config.SERVER_PORT}"

    log_file_path = f"log_n_{worker_id}.txt"
    log_file = open(log_file_path, "w", buffering=1)
    sys.stdout = log_file
    sys.stderr = log_file

    print(f"=== Worker Process {worker_id} Mode: {worker_role} (Server: {server_url}) ===")

    cfg = _build_config(args)

    orch = TrainingOrchestrator(cfg)

    is_collector = (worker_role == "collector")
    is_evaluator = (worker_role == "evaluator")
    if is_collector:
        orch._build_logger = lambda: None

    # Use remote inference for all worker roles
    uds_path = "/tmp/tft_muzero_inference.sock"

    from Models.global_buffer import WorkerGlobalBuffer
    orch.global_buffer = WorkerGlobalBuffer()

    if is_collector:
        # Replace local model with remote inference
        from Models.MuZero_torch_agent import MuZeroAgent as RemoteAgent
        orch._training_agents = []
        collection_agent = RemoteAgent(
            action_size=3,
            action_limits=config.ACTION_DIM,
            obs_size=config.OBSERVATION_SIZE,
            simulations=config.NUM_SIMULATIONS,
            global_buffer=orch.global_buffer,
            config_obj=cfg,
            use_remote_inference=True,
            uds_path=uds_path,
            model_version="latest",
        )
        orch._training_agents = [collection_agent]
        orch.current_model = collection_agent

        from Models.agent_manager import create_custom_agent_setup
        from Models.Common_agents import RandomAgent, CultistAgent, DivineAgent, WarlordAgent
        agent_configs = [
            (collection_agent, 2),
            (RandomAgent("Random"), 2),
            (CultistAgent(), 2),
            (DivineAgent(), 1),
            (WarlordAgent(), 1),
        ]
        orch.agent_manager, _ = create_custom_agent_setup(
            agent_configs,
            max_batch_size=cfg.max_batch_size,
            batch_timeout_ms=5.0,
            gpu_memory_fraction=0.8,
            metrics_collector=orch.metrics_collector,
        )
        orch.env_manager = orch._create_env_manager(
            cfg.concurrent_games,
            profiling=orch.profiling,
            metrics_collector=orch.metrics_collector,
        )
        orch.benchmark = None

    elif is_evaluator:
        # Create two remote agents: one for latest, one for best
        from Models.MuZero_torch_agent import MuZeroAgent as RemoteAgent
        orch.best_model = RemoteAgent(
            action_size=3,
            action_limits=config.ACTION_DIM,
            obs_size=config.OBSERVATION_SIZE,
            simulations=config.NUM_SIMULATIONS,
            global_buffer=orch.global_buffer,
            config_obj=cfg,
            use_remote_inference=True,
            uds_path=uds_path,
            model_version="best",
        )
        orch.current_model = RemoteAgent(
            action_size=3,
            action_limits=config.ACTION_DIM,
            obs_size=config.OBSERVATION_SIZE,
            simulations=config.NUM_SIMULATIONS,
            global_buffer=orch.global_buffer,
            config_obj=cfg,
            use_remote_inference=True,
            uds_path=uds_path,
            model_version="latest",
        )

    timeout = aiohttp.ClientTimeout(total=30, connect=10)

    try:
        async with aiohttp.ClientSession() as session:

            async def _request_with_retry(method, url, max_retries=3, **kwargs):
                for attempt in range(max_retries):
                    try:
                        return await session.request(method, url, timeout=timeout, **kwargs)
                    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                        print(f"[Worker {worker_id}] Request failed (attempt {attempt+1}/{max_retries}): {e}")
                        if attempt < max_retries - 1:
                            delay = (2 ** attempt) * (0.5 + random.random() * 0.5)
                            await asyncio.sleep(delay)
                        else:
                            raise
            if worker_role == "collector":
                print(f"[Worker {worker_id}] Starting collection loop with remote inference...")
                while True:
                    print(f"[Worker {worker_id}] Starting a batch of {cfg.concurrent_games} game(s)...")
                    await orch.env_manager.run_fixed_games(orch.agent_manager, cfg.concurrent_games)

                    samples = list(orch.global_buffer.gameplay_buffer)
                    if samples:
                        data = pickle.dumps(samples)
                        while True:
                            resp = await _request_with_retry(
                                "POST", f"{server_url}/api/v1/experience",
                                data=data,
                                headers={"Content-Type": "application/octet-stream",
                                         "X-Experience-Type": "gameplay"}
                            )
                            async with resp:
                                if resp.status == 200:
                                    print(f"[Worker {worker_id}] Sent {len(samples)} gameplay steps")
                                    orch.global_buffer.clear_gameplay_buffer()
                                    break
                                elif resp.status == 503:
                                    print(f"[Worker {worker_id}] Server reported high memory (503). Retrying in 10s...")
                                    await asyncio.sleep(10.0)
                                else:
                                    body = await resp.text()
                                    print(f"[Worker {worker_id}] Failed to send gameplay steps (status {resp.status}): {body[:200]}")
                                    break

                    combat_buffer = orch.global_buffer.combat_buffer
                    if combat_buffer.size > 0:
                        combat_samples = combat_buffer.get_all()
                        data = pickle.dumps(combat_samples)
                        while True:
                            resp = await _request_with_retry(
                                "POST", f"{server_url}/api/v1/experience",
                                data=data,
                                headers={"Content-Type": "application/octet-stream",
                                         "X-Experience-Type": "combat"}
                            )
                            async with resp:
                                if resp.status == 200:
                                    print(f"[Worker {worker_id}] Sent {len(combat_samples)} combat steps")
                                    combat_buffer.remove_front(len(combat_samples))
                                    break
                                elif resp.status == 503:
                                    print(f"[Worker {worker_id}] Server reported high memory (503). Retrying in 10s...")
                                    await asyncio.sleep(10.0)
                                else:
                                    body = await resp.text()
                                    print(f"[Worker {worker_id}] Failed to send combat steps (status {resp.status}): {body[:200]}")
                                    break

                    import gc
                    gc.collect()
                    await asyncio.sleep(1.0)

            elif worker_role == "evaluator":
                print(f"[Worker {worker_id}] Starting evaluator loop with remote inference...")
                eval_step = 0

                while True:
                    print(f"[Worker {worker_id}] Running evaluation with remote inference...")
                    results = await orch.evaluate(step=eval_step)
                    current_mean = results["current_placement"]
                    best_mean = results["best_placement"]

                    if current_mean < best_mean:
                        print(f"[Evaluator] Model improved! Placement: {current_mean:.2f} vs {best_mean:.2f}")
                        prom_resp = await _request_with_retry("POST", f"{server_url}/api/v1/weights/promote_best")
                        async with prom_resp:
                            if prom_resp.status == 200:
                                print("[Evaluator] Promoted latest to best on server")
                            else:
                                body = await prom_resp.text()
                                print(f"[Evaluator] Failed to promote best (status {prom_resp.status}): {body[:200]}")
                    else:
                        print(f"[Evaluator] No improvement. Placement: {current_mean:.2f} vs {best_mean:.2f}")

                    import gc
                    gc.collect()
                    await asyncio.sleep(5.0)

    except KeyboardInterrupt:
        print(f"\nWorker {worker_id} stopped.")
    finally:
        orch.cleanup()
    return True


async def local_mode(args):
    """Direct high-performance GPU training mode (zero IPC / socket serialization overhead)."""
    import datetime
    import os
    import json
    import torch
    import numpy as np
    from torch.utils.tensorboard import SummaryWriter
    from Models.global_buffer import create_global_buffer
    from Models.MuZero_torch_agent import MuZeroAgent
    from Models.MuZero_torch_trainer import Trainer
    from Models.Common_agents import (
        RandomAgent, CultistAgent, DivineAgent, WarlordAgent,
        NinjaAssassinAgent, ElderwoodBrawlerAgent, VanguardMysticAgent, DuelistExileAgent,
        get_random_meta_archetype_agents
    )
    from Models.agent_manager import create_custom_agent_setup
    from training_orchestrator import _GameWorker

    print("=== Local High-Performance Training Mode (Direct GPU) ===")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
    cfg = _build_config(args)
    orch = TrainingOrchestrator(cfg)

    os.makedirs("./checkpoint", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    batch_size = cfg.max_batch_size
    orch.global_buffer = create_global_buffer(batch_size=batch_size)
    orch.trainer = Trainer()

    orch.current_model = MuZeroAgent(
        agent_name="MuZero_Learner",
        global_buffer=orch.global_buffer,
        training=True,
    )

    checkpoint_path = getattr(args, "checkpoint", None) or "./checkpoint/latest_model.pth"
    candidate_checkpoints = [checkpoint_path]
    import glob, re
    milestones = sorted(glob.glob("./checkpoint/current_*"), key=lambda x: int(re.search(r'current_(\d+)', x).group(1)) if re.search(r'current_(\d+)', x) else 0, reverse=True)
    candidate_checkpoints.extend(milestones)
    candidate_checkpoints.append("./checkpoint/model_1hour_trained.pth")

    for cp in candidate_checkpoints:
        if os.path.isfile(cp):
            try:
                state_dict = torch.load(cp, map_location="cuda" if torch.cuda.is_available() else "cpu")
                orch.current_model.load_weights_from_state_dict(state_dict)
                print(f"[Local] Loaded weights from {cp}")
                break
            except Exception as e:
                print(f"[Local] Checkpoint {cp} corrupted or unreadable ({e}), attempting fallback...")

    # Restore training step counter from metadata or historical checkpoints/replays
    meta_file = "./checkpoint/training_metadata.json"
    detected_step = 0
    if os.path.isfile(meta_file):
        try:
            with open(meta_file, "r") as f:
                saved_meta = json.load(f)
            detected_step = saved_meta.get("training_step", 0)
            games_completed = saved_meta.get("games_completed", 0)
        except Exception:
            pass

    if detected_step == 0 and getattr(args, "starting_episode", 0) == 0:
        import re, glob
        for f in glob.glob("./replays/tournament_step_*.json") + glob.glob("./checkpoint/league/champ_step_*.pth") + glob.glob("./checkpoint/current_*"):
            m = re.search(r'(?:step_|current_)(\d+)', f)
            if m:
                detected_step = max(detected_step, int(m.group(1)))

    if getattr(args, "starting_episode", 0) > 0:
        orch.training_step = args.starting_episode
    elif detected_step > 0:
        orch.training_step = detected_step
        print(f"[Local] Auto-resumed training step counter at step {orch.training_step:,}")

    # Initialize League Checkpoint Pool for Prioritized Fictitious Self-Play (PFSP)
    os.makedirs("./checkpoint/league", exist_ok=True)
    import glob

    league_agent_1 = MuZeroAgent(
        agent_name="League_Champion_1",
        global_buffer=orch.global_buffer,
        training=False,
        simulations=10,  # SOTA Fast Sparring Budget (10 sims)
    )
    league_agent_2 = MuZeroAgent(
        agent_name="League_Champion_2",
        global_buffer=orch.global_buffer,
        training=False,
        simulations=10,  # SOTA Fast Sparring Budget (10 sims)
    )

    _LEAGUE_WEIGHTS_CACHE = {}

    def _load_league_weights_cached(path: str):
        if path not in _LEAGUE_WEIGHTS_CACHE:
            try:
                _LEAGUE_WEIGHTS_CACHE[path] = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                return None
        return _LEAGUE_WEIGHTS_CACHE[path]

    def _refresh_league_opponents():
        ckpts = glob.glob("./checkpoint/league/*.pth")
        if ckpts:
            c1 = random.choice(ckpts)
            c2 = random.choice(ckpts)
            w1 = _load_league_weights_cached(c1)
            w2 = _load_league_weights_cached(c2)
            if w1 is not None:
                league_agent_1.load_weights_from_state_dict(w1)
                league_agent_1._current_ckpt = c1
            if w2 is not None:
                league_agent_2.load_weights_from_state_dict(w2)
                league_agent_2._current_ckpt = c2
            print(f"[League] Active opponents: {os.path.basename(c1)} & {os.path.basename(c2)}")

    _refresh_league_opponents()

    # Sample 6 diverse Set 4 meta-archetype heuristic opponents (eliminating random bots)
    archetype_bots = get_random_meta_archetype_agents(6)
    print(f"[Meta Lobby] Sampled Archetypes: {[b.agent_type for b in archetype_bots]}")

    collection_configs = [
        (orch.current_model, 1),       # 1 Active learning agent
        (league_agent_1, 1),           # Historical tournament champion
        (archetype_bots[0], 1),        # Meta archetype 1
        (archetype_bots[1], 1),        # Meta archetype 2
        (archetype_bots[2], 1),        # Meta archetype 3
        (archetype_bots[3], 1),        # Meta archetype 4
        (archetype_bots[4], 1),        # Meta archetype 5
        (archetype_bots[5], 1),        # Meta archetype 6
    ]
    orch.agent_manager, _ = create_custom_agent_setup(collection_configs, global_buffer=orch.global_buffer)
    num_workers = cfg.concurrent_games if cfg.concurrent_games > 0 else 4
    orch.env_manager = orch._create_env_manager(num_workers)

    run_ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = f"./logs/{cfg.run_name}{run_ts}" if cfg.run_name else f"./logs/local_{run_ts}"
    orch.summary_writer = SummaryWriter(log_dir)
    print(f"[Local] TensorBoard logging active: {log_dir}")

    duration = getattr(args, "duration", 0)
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    ema_model = AveragedModel(orch.current_model.model, multi_avg_fn=get_ema_multi_avg_fn(0.995))
    smooth_eval_placement = None

    eval_interval = getattr(args, "eval_interval", 3600)
    # games_completed was restored from training_metadata.json; track session games for accurate rate calculation
    session_games_completed = 0
    loss_history = []
    action_latencies = []

    start_time = time.time()
    last_report_time = start_time
    last_eval_time = start_time

    def _save_latest():
        tmp_ckpt = "./checkpoint/latest_model.pth.tmp"
        torch.save(ema_model.module.state_dict(), tmp_ckpt)
        os.replace(tmp_ckpt, "./checkpoint/latest_model.pth")
        try:
            meta = {
                "training_step": orch.training_step,
                "games_completed": games_completed,
                "timestamp": datetime.datetime.now().isoformat(),
            }
            tmp_meta = "./checkpoint/training_metadata.json.tmp"
            with open(tmp_meta, "w") as f:
                json.dump(meta, f, indent=2)
            os.replace(tmp_meta, "./checkpoint/training_metadata.json")
        except Exception:
            pass

    print(f"[Local] Starting continuous streaming collection & training loop (per-game lobby reshuffling)...", flush=True)

    async def _on_game_done(result):
        nonlocal games_completed, session_games_completed
        games_completed += 1
        session_games_completed += 1

    def _create_lobby(game_id: str):
        _refresh_league_opponents()
        orch.agent_manager.create_fresh_game_lobby(
            game_id=game_id,
            learner=orch.current_model,
            league_agents=[league_agent_1],
            learner_count=1,
        )

    collector_task = asyncio.create_task(
        orch.env_manager.run_continuously(orch.agent_manager, on_game_done=_on_game_done, lobby_factory=_create_lobby)
    )

    try:
        orch.training_active = True
        while orch.training_active and orch.training_step < args.max_steps:
            if duration > 0 and time.time() - start_time >= duration:
                print(f"\n[Local] Reached target duration of {duration}s. Wrapping up...")
                break

            for t in orch.agent_manager.last_action_times.values():
                if t > 0:
                    action_latencies.append(t)
            if len(action_latencies) > 200:
                action_latencies = action_latencies[-100:]

            trained_any = False
            train_steps_this_cycle = 0
            max_drain = num_workers * 10
            while orch.global_buffer.available_gameplay_batch() and train_steps_this_cycle < max_drain:
                batch = orch.global_buffer.read_gameplay_batch()
                if batch is None:
                    break

                loss = orch.trainer.train_network(
                    batch,
                    combats=[],
                    agent=orch.current_model.model,
                    train_step=orch.training_step,
                    summary_writer=orch.summary_writer,
                )
                orch.training_step += 1
                train_steps_this_cycle += 1
                trained_any = True
                ema_model.update_parameters(orch.current_model.model)
                loss_val = loss.item() if hasattr(loss, 'item') else float(loss)
                loss_history.append(loss_val)
                if len(loss_history) > 200:
                    loss_history = loss_history[-100:]

                if orch.training_step % cfg.sync_steps == 0:
                    _save_latest()

                if orch.training_step % 1000 == 0:
                    orch.save_current_checkpoint(max_keep=5)
                    print(f"[Local] Saved milestone checkpoint step {orch.training_step}")

            now = time.time()
            if now - last_report_time >= 15:
                if orch.summary_writer is not None:
                    orch.summary_writer.flush()
                elapsed = now - start_time
                recent_loss = float(np.mean(loss_history[-20:])) if loss_history else 0.0
                buf_size = orch.global_buffer.get_gameplay_buffer_size()
                avg_act_ms = float(np.mean(action_latencies[-100:]) * 1000) if action_latencies else 0.0
                g_rate = session_games_completed / (elapsed / 60) if elapsed > 0 else 0.0
                print(f"[{time.strftime('%H:%M:%S')}] Elapsed: {elapsed/60:.1f}m | Games: {games_completed} (+{session_games_completed}, {g_rate:.1f} g/m) | Steps: {orch.training_step} | Loss: {recent_loss:.2f} | Act: {avg_act_ms:.1f}ms | Buffer: {buf_size}", flush=True)
                last_report_time = now

            if not trained_any:
                await asyncio.sleep(0.1)

            if eval_interval > 0 and now - last_eval_time >= eval_interval:
                last_eval_time = now
                print(f"\n[Local] Running milestone evaluation tournament at step {orch.training_step} (SWA/EMA Model)...", flush=True)
                eval_learner = MuZeroAgent(
                    agent_name="MuZero_Learner",
                    global_buffer=None,
                    training=False,
                    simulations=config.EVALUATION_SIMULATIONS,
                )
                eval_learner.set_model(ema_model.module)

                eval_archetypes = get_random_meta_archetype_agents(5)
                eval_configs = [
                    (eval_learner, 1),
                    (league_agent_1, 1),
                    (league_agent_2, 1),
                    (eval_archetypes[0], 1),
                    (eval_archetypes[1], 1),
                    (eval_archetypes[2], 1),
                    (eval_archetypes[3], 1),
                    (eval_archetypes[4], 1),
                ]
                eval_mgr, _ = create_custom_agent_setup(eval_configs)
                os.makedirs("./replays", exist_ok=True)
                eval_traj_path = f"./replays/tournament_step_{orch.training_step}.json"

                # Run 8 tournament games in parallel on multi-core CPU to slash RNG sample variance
                num_eval_games = getattr(config, 'EVALUATION_CONCURRENT_GAMES', 8)
                eval_workers = [_GameWorker(worker_id=90 + i) for i in range(num_eval_games)]
                eval_tasks = [
                    w.run_game(
                        eval_mgr,
                        return_placements=True,
                        record_trajectory_path=(eval_traj_path if i == 0 else None)
                    )
                    for i, w in enumerate(eval_workers)
                ]

                # Background heartbeat so user sees real-time tournament round progress
                eval_done = False
                async def _tournament_heartbeat():
                    t0 = time.time()
                    while not eval_done:
                        await asyncio.sleep(15.0)
                        if eval_done:
                            break
                        elapsed_s = time.time() - t0
                        active_cnt = sum(1 for w in eval_workers if getattr(w, "is_running", True))
                        round_strs = [f"G{i}:R{getattr(w, 'current_round', '?')}" for i, w in enumerate(eval_workers)]
                        print(f"  [Tournament Progress {elapsed_s:.0f}s] Active games: {active_cnt}/{num_eval_games} | {', '.join(round_strs)}", flush=True)

                heartbeat_task = asyncio.create_task(_tournament_heartbeat())
                try:
                    eval_results = await asyncio.gather(*eval_tasks)
                finally:
                    eval_done = True
                    heartbeat_task.cancel()
                    try:
                        await heartbeat_task
                    except asyncio.CancelledError:
                        pass

                muzero_placements = []
                for er in eval_results:
                    for pid, place in er.placements.items():
                        if er.agent_mapping.get(pid) is eval_learner:
                            muzero_placements.append(place)

                if muzero_placements:
                    mean_place = float(np.mean(muzero_placements))
                    if smooth_eval_placement is None:
                        smooth_eval_placement = mean_place
                    else:
                        smooth_eval_placement = 0.75 * smooth_eval_placement + 0.25 * mean_place
                    orch.summary_writer.add_scalar("evaluation/placement", mean_place, orch.training_step)
                    orch.summary_writer.add_scalar("evaluation/placement_ema", smooth_eval_placement, orch.training_step)
                    orch.summary_writer.flush()
                    print(f"  >>> Step {orch.training_step} Tournament Placements ({len(muzero_placements)} Games): {muzero_placements} | Mean: #{mean_place:.2f} (Smoothed EMA: #{smooth_eval_placement:.2f}) of 8", flush=True)

                    rank_str = f"rank{mean_place:.1f}".replace(".", "_")
                    final_traj_path = f"./replays/tournament_step_{orch.training_step}_{rank_str}.json"
                    if os.path.isfile(eval_traj_path):
                        os.rename(eval_traj_path, final_traj_path)
                        print(f"[Replay] Saved tournament match replay to: {final_traj_path}", flush=True)

                    # Promote to league pool if mean placement across all games is in top-half (<= 3.75)
                    if mean_place <= 3.75 or smooth_eval_placement <= 3.75:
                        champ_path = f"./checkpoint/league/champ_step_{orch.training_step}_{rank_str}.pth"
                        torch.save(ema_model.module.state_dict(), champ_path)
                        print(f"[League] Promoted new consistent champion to league pool: {champ_path} (Mean Rank: #{mean_place:.2f})", flush=True)
                        orch._prune_checkpoints("./checkpoint/league", "champ_*.pth", max_keep=8)

                    # Dynamic League Pruning: Audit competing historical champions and delete underperformers (> 4.50)
                    for lagent in [league_agent_1, league_agent_2]:
                        l_places = []
                        for er in eval_results:
                            for pid, place in er.placements.items():
                                if er.agent_mapping.get(pid) is lagent:
                                    l_places.append(place)
                        if l_places:
                            l_mean = float(np.mean(l_places))
                            ckpt_p = getattr(lagent, "_current_ckpt", None)
                            if ckpt_p:
                                print(f"  [League Audit] Opponent {os.path.basename(ckpt_p)} Tournament Mean Rank: #{l_mean:.2f}", flush=True)
                                if l_mean > 4.50 and os.path.isfile(ckpt_p):
                                    remaining = glob.glob("./checkpoint/league/*.pth")
                                    if len(remaining) > 2:
                                        try:
                                            os.remove(ckpt_p)
                                            _LEAGUE_WEIGHTS_CACHE.pop(ckpt_p, None)
                                            print(f"  [League Pruned] DELETED weak champion {os.path.basename(ckpt_p)} (Mean Rank: #{l_mean:.2f} > 4.50)", flush=True)
                                        except Exception as e:
                                            print(f"  [League Pruned] Error removing {ckpt_p}: {e}", flush=True)

                eval_mgr.shutdown()
                orch.current_model.set_training(True)
                _refresh_league_opponents()

    except KeyboardInterrupt:
        print("\n[Local] Training interrupted by user.")
    finally:
        collector_task.cancel()
        try:
            await collector_task
        except asyncio.CancelledError:
            pass
        _save_latest()
        print(f"[Local] Synced final weights & metadata (step {orch.training_step:,}) to ./checkpoint/latest_model.pth")
        orch.agent_manager.shutdown()
        orch.env_manager.stop()
        orch.summary_writer.close()

    return True


async def async_main():
    """Main async entry point."""
    parser = argparse.ArgumentParser(
        description="TFT MuZero Agent – TrainingOrchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--starting_episode", "-se", type=int, default=0,
                        help="Episode / step to resume from")
    parser.add_argument("--run_name", "-rn", type=str, default="",
                        help="Run name for logging")

    parser.add_argument("--mode", "-m",
                        choices=["local", "train_server", "worker"],
                        default="local",
                        help="Execution mode (default: local for direct GPU training)")

    parser.add_argument("--duration", "-d", type=int, default=0,
                        help="Target duration in seconds (local mode; 0 = infinite / max_steps)")
    parser.add_argument("--eval_interval", type=int, default=3600,
                        help="Seconds between evaluation tournaments (local mode; default: 3600)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint to load / resume from")

    parser.add_argument("--worker_id", type=int, default=0,
                        help="ID of this collection worker (worker mode)")
    parser.add_argument("--worker_role", choices=["collector", "evaluator"], default="collector",
                        help="Role of this worker process (worker mode)")

    parser.add_argument("--concurrent_games", "-cg", type=int,
                        default=config.CONCURRENT_GAMES)
    parser.add_argument("--collect_games", type=int, default=config.COLLECT_GAMES_PER_BATCH)
    parser.add_argument("--max_steps", "-ms", type=int, default=1_000_000)
    parser.add_argument("--eval_games", "-eg", type=int,
                        default=config.EVALUATION_GAMES)
    parser.add_argument("--eval_concurrent", "-ec", type=int,
                        default=config.EVALUATION_CONCURRENT_GAMES)
    parser.add_argument("--batch_size", "-bs", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    print("=" * 60)
    print("TFT MuZero Agent – TrainingOrchestrator")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    if args.mode == "worker":
        print(f"Worker Role: {args.worker_role}  |  Worker ID: {args.worker_id}")

    success = False
    try:
        if args.mode == "local":
            success = await local_mode(args)
        elif args.mode == "train_server":
            success = await train_server_mode(args)
        elif args.mode == "worker":
            success = await worker_mode(args)
        else:
            print(f"Unknown mode: {args.mode}")
    except KeyboardInterrupt:
        print("\nInterrupted")
        success = True
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    if success:
        print("\n" + "=" * 60)
        print("Completed successfully!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("Failed!")
        print("=" * 60)
        sys.exit(1)


def main():
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        print(f"Critical error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()