#!/usr/bin/env python3
"""TFT Simulator Decision Visualizer & Arena Server

Lightweight pure-Python HTTP server providing REST API endpoints
for trajectory replays and human-vs-agent interactive play.
Zero external pip dependencies; runs natively on Python 3.13 / 3.13t.
"""

import os
import sys
import json
import glob
from typing import Any, Dict, List, Optional
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Ensure root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ui.engine import ReplaySession, LiveGameSession, serialize_game_snapshot
from TFTSet4Gym.tft_set4_gym.tft_simulator import parallel_env

# Global sessions cache
_REPLAY_CACHE = {}
_LIVE_SESSION = None


def get_replay_session(filepath: str) -> ReplaySession:
    global _REPLAY_CACHE
    if filepath not in _REPLAY_CACHE:
        _REPLAY_CACHE[filepath] = ReplaySession(filepath)
    return _REPLAY_CACHE[filepath]


def get_live_session() -> LiveGameSession:
    global _LIVE_SESSION
    if _LIVE_SESSION is None:
        _LIVE_SESSION = LiveGameSession()
    return _LIVE_SESSION


class TFTRestHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filepath: str, content_type: str):
        if not os.path.isfile(filepath):
            self.send_error(404, "File Not Found")
            return
        with open(filepath, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html_path = os.path.join(ROOT_DIR, "ui", "index.html")
            self._send_file(html_path, "text/html; charset=utf-8")

        elif path == "/api/replays":
            replay_dir = os.path.join(ROOT_DIR, "replays")
            os.makedirs(replay_dir, exist_ok=True)
            files = sorted(glob.glob(os.path.join(replay_dir, "*.json")), reverse=True)
            replays = []
            for f in files:
                fname = os.path.basename(f)
                size = os.path.getsize(f)
                mtime = os.path.getmtime(f)
                replays.append({
                    "filename": fname,
                    "filepath": f,
                    "size_kb": round(size / 1024, 1),
                    "modified": mtime,
                })
            self._send_json({"replays": replays})

        elif path == "/api/replay/step":
            filepath = query.get("file", [""])[0]
            step_str = query.get("step", ["0"])[0]

            if not filepath or not os.path.isfile(filepath):
                # Fall back to first available replay in ./replays/
                replay_dir = os.path.join(ROOT_DIR, "replays")
                available = sorted(glob.glob(os.path.join(replay_dir, "*.json")))
                if available:
                    filepath = available[0]
                else:
                    self._send_json({"error": "No replay files found in ./replays/"}, status=404)
                    return

            step_idx = int(step_str) if step_str.isdigit() else 0
            session = get_replay_session(filepath)
            snapshot = session.get_snapshot(step_idx)
            summary = session.get_summary()

            self._send_json({
                "summary": summary,
                "snapshot": snapshot,
            })

        elif path == "/api/live/state":
            session = get_live_session()
            snapshot = session.get_snapshot()
            self._send_json({"snapshot": snapshot})

        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/live/reset":
            session = get_live_session()
            snapshot = session.reset()
            self._send_json({"snapshot": snapshot})

        elif path == "/api/live/action":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
                action = payload.get("action", [0, 0, 0])
            except Exception:
                action = [0, 0, 0]

            session = get_live_session()
            snapshot = session.step_human_action(action)
            self._send_json({"snapshot": snapshot})

        else:
            self.send_error(404, "Not Found")

    def log_message(self, format, *args):
        # Silence HTTP access logs for clean terminal
        pass


def run_server(port: int = 8000):
    server_address = ("0.0.0.0", port)
    httpd = ThreadingHTTPServer(server_address, TFTRestHandler)
    print(f"============================================================")
    print(f"TFT Decision & Replay UI Server running at:")
    print(f"  Local:    http://localhost:{port}")
    print(f"  Network:  http://0.0.0.0:{port}")
    print(f"============================================================", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server...")
        httpd.shutdown()


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8000
    run_server(p)
