#!/usr/bin/env python3
"""
30-Minute Distributed Training Run Coordinator for TFT MuZero Agent
"""

import os
import sys
import time
import subprocess
import signal
import urllib.request
import json

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT_DIR)

PYTHON_EXEC = "/home/lobo/miniconda3/envs/TFT/bin/python"
RUN_TFT = os.path.join(ROOT_DIR, "run_tft.sh")

DURATION_SECONDS = 30 * 60  # 30 minutes

processes = []

def log(msg):
    print(msg, flush=True)

def cleanup():
    print("\n[Coordinator] Shutting down training cluster...")
    for p in processes:
        try:
            p.send_signal(signal.SIGTERM)
        except Exception:
            pass
    time.sleep(2)
    for p in processes:
        try:
            p.kill()
        except Exception:
            pass
    subprocess.run(["pkill", "-9", "-f", "main.py"], stderr=subprocess.DEVNULL)
    print("[Coordinator] All processes terminated.")

def spawn(cmd, logfile_path):
    env = os.environ.copy()
    env["PYTHON_GIL"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    f = open(logfile_path, "w", buffering=1)
    p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT_DIR)
    processes.append(p)
    return p

def main():
    try:
        # Clean stale sockets / data
        if os.path.exists("/tmp/tft_muzero_inference.sock"):
            try:
                os.unlink("/tmp/tft_muzero_inference.sock")
            except Exception:
                pass
        os.makedirs("./checkpoint", exist_ok=True)
        os.makedirs("./data/gameplay", exist_ok=True)
        os.makedirs("./data/combats", exist_ok=True)

        log("=" * 60)
        log("TFT MuZero Agent: Launching 30-Minute Training Run")
        log(f"Hardware: GPU accelerated (RTX 5070 Ti) + CPU simulation")
        log(f"Target Duration: {DURATION_SECONDS} seconds ({DURATION_SECONDS / 60:.1f} minutes)")
        log("=" * 60)

        # 1. Spawn Training Server
        log("[Coordinator] Launching GPU Training Server...")
        server_cmd = [RUN_TFT, PYTHON_EXEC, "main.py", "--mode", "train_server"]
        spawn(server_cmd, "log_server.txt")

        # Wait for server to come online
        server_ready = False
        for _ in range(45):
            time.sleep(1)
            if os.path.exists("/tmp/tft_muzero_inference.sock"):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8081/api/v1/health", timeout=2) as resp:
                        if resp.status == 200:
                            server_ready = True
                            break
                except Exception:
                    pass

        if not server_ready:
            log("[Coordinator] Error: Training server failed to come online!")
            cleanup()
            sys.exit(1)

        log("[Coordinator] GPU Training Server is online! Spawning workers...")

        # 2. Spawn Evaluator Worker (Worker 0)
        eval_cmd = [RUN_TFT, PYTHON_EXEC, "main.py", "--mode", "worker", "--worker_id", "0", "--worker_role", "evaluator", "--eval_games", "4", "--eval_concurrent", "2"]
        spawn(eval_cmd, "log_worker_0.txt")
        time.sleep(2)

        # 3. Spawn 2 Collection Workers (Workers 1 and 2)
        for wid in [1, 2]:
            col_cmd = [RUN_TFT, PYTHON_EXEC, "main.py", "--mode", "worker", "--worker_id", str(wid), "--worker_role", "collector", "--concurrent_games", "2"]
            spawn(col_cmd, f"log_worker_{wid}.txt")
            log(f"[Coordinator] Spawned Collection Worker {wid}")
            time.sleep(1)

        log("[Coordinator] Cluster fully online! Running for 30 minutes...")
        start_time = time.time()
        last_report = start_time

        while time.time() - start_time < DURATION_SECONDS:
            time.sleep(10)
            now = time.time()
            if now - last_report >= 60:
                last_report = now
                elapsed = now - start_time
                remaining = DURATION_SECONDS - elapsed

                # Query server status
                current_step = 0
                buf_size = 0
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8081/api/v1/health", timeout=2) as resp:
                        if resp.status == 200:
                            data = json.loads(resp.read().decode("utf-8"))
                            current_step = data.get("step", 0)
                            buf_size = data.get("gameplay_buffer_size", 0)
                except Exception:
                    pass

                # Check buffer files
                pkl_count = len([f for f in os.listdir("./data/gameplay") if f.endswith(".pkl")]) if os.path.exists("./data/gameplay") else 0

                log(f"[{time.strftime('%H:%M:%S')}] Elapsed: {elapsed/60:.1f}m | Remaining: {remaining/60:.1f}m | Training Step: {current_step} | Memory Buffer: {buf_size} | Disk Batches: {pkl_count}")

        log("\n" + "=" * 60)
        log("[Coordinator] 30-minute training run complete!")
        log("=" * 60)

    except KeyboardInterrupt:
        log("\n[Coordinator] Interrupted by user.")
    finally:
        cleanup()

if __name__ == "__main__":
    main()
