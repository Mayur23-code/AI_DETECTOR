#!/usr/bin/env python3
"""
AI Detector Dashboard Server
─────────────────────────────
Zero-dependency backend (stdlib only) that:
  • Serves dashboard.html
  • Runs pipeline phases by executing real Python scripts
  • Streams script output as Server-Sent Events (SSE)
  • Serves real output files (JSONs, PNGs, CSVs)
  • Reports phase completion status by checking output files

Usage:
    python3 dashboard_server.py          # starts on port 5050
    python3 dashboard_server.py --port 8080
"""

import os
import sys
import json
import subprocess
import threading
import time
import argparse
import mimetypes
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

# ─────────────────────────────────────────────────────────────
# Phase definitions: command to run + files that prove completion
# ─────────────────────────────────────────────────────────────
PHASE_CONFIG = {
    1: {
        "name": "Data Preprocessing",
        "cmd": [PYTHON, "preprocess.py"],
        "outputs": ["data/processed/stats.json"],
        "data_files": {"stats": "data/processed/stats.json"},
    },
    2: {
        "name": "BERT Classifier Training",
        "cmd": [PYTHON, "train.py"],
        "outputs": ["outputs/best_model/config.json"],
        "data_files": {
            "test_metrics": "outputs/test_metrics.json",
            "training_curves": "outputs/training_curves.png",
            "confusion_matrix": "outputs/confusion_matrix.png",
        },
    },
    3: {
        "name": "WGAN-GP Training",
        "cmd": [PYTHON, "wgan_gp.py"],
        "outputs": ["outputs/wgan_gp/generator.pt"],
        "data_files": {
            "training_history": "outputs/wgan_gp/training_history.json",
            "loss_plot": "outputs/wgan_gp/wgan_gp_losses.png",
        },
    },
    4: {
        "name": "Adversarial Generation",
        "cmd": [PYTHON, "generate_adversarial.py"],
        "outputs": ["outputs/adversarial_samples.csv"],
        "data_files": {
            "adversarial_stats": "outputs/adversarial_stats.json",
        },
    },
    5: {
        "name": "ASR Evaluation (Before)",
        "cmd": [PYTHON, "evaluate_asr.py"],
        "outputs": ["outputs/asr_before_retraining.json"],
        "data_files": {
            "asr_before": "outputs/asr_before_retraining.json",
        },
    },
    6: {
        "name": "Adversarial Retraining",
        "cmd": [PYTHON, "-c",
                "import sys; sys.path.insert(0,'.'); from retrain_adversarial import retrain_bert; retrain_bert()"],
        "outputs": ["outputs/retrained_model/config.json"],
        "data_files": {},
    },
    7: {
        "name": "Final Comparison",
        "cmd": [PYTHON, "-c",
                "import sys; sys.path.insert(0,'.'); from retrain_adversarial import compare_asr; compare_asr()"],
        "outputs": ["outputs/final_comparison.json"],
        "data_files": {
            "final_comparison": "outputs/final_comparison.json",
            "comparison_chart": "outputs/comparison_chart.png",
        },
    },
}

# ─────────────────────────────────────────────────────────────
# Global state: track running processes
# ─────────────────────────────────────────────────────────────
running_phases = {}  # phase_id -> {"thread": Thread, "process": Popen, "done": bool, "success": bool, "log": [str]}


def phase_is_complete(phase_id):
    """Check if all required output files for a phase exist."""
    cfg = PHASE_CONFIG.get(phase_id, {})
    return all(
        os.path.exists(os.path.join(BASE_DIR, f))
        for f in cfg.get("outputs", [])
    )


def run_phase_subprocess(phase_id):
    """Run a phase script in a subprocess, capturing output line by line."""
    cfg = PHASE_CONFIG[phase_id]
    state = running_phases[phase_id]
    state["log"] = [f"[DASHBOARD] Starting Phase {phase_id}: {cfg['name']}"]
    state["log"].append(f"[DASHBOARD] Command: {' '.join(cfg['cmd'])}")
    state["log"].append(f"[DASHBOARD] Working directory: {BASE_DIR}")
    state["log"].append("")

    try:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        process = subprocess.Popen(
            cfg["cmd"],
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        state["process"] = process

        for line in process.stdout:
            state["log"].append(line.rstrip("\n\r"))

        process.wait()
        state["success"] = process.returncode == 0
        if state["success"]:
            state["log"].append("")
            state["log"].append(f"[DASHBOARD] ✅ Phase {phase_id} completed successfully (exit code 0)")
        else:
            state["log"].append("")
            state["log"].append(f"[DASHBOARD] ❌ Phase {phase_id} failed (exit code {process.returncode})")

    except Exception as e:
        state["log"].append(f"[DASHBOARD] ❌ Error: {str(e)}")
        state["success"] = False

    state["done"] = True


# ─────────────────────────────────────────────────────────────
# HTTP Handler
# ─────────────────────────────────────────────────────────────
class DashboardHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        """Suppress default access logs for cleaner output."""
        pass

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, filepath, content_type=None):
        if not os.path.exists(filepath):
            self._send_json({"error": "File not found"}, 404)
            return
        if content_type is None:
            content_type, _ = mimetypes.guess_type(filepath)
            content_type = content_type or "application/octet-stream"
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", len(data))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _send_sse(self, phase_id):
        """Stream logs as Server-Sent Events until phase completes."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        state = running_phases.get(phase_id)
        if not state:
            self.wfile.write(b"data: {\"type\":\"error\",\"msg\":\"Phase not running\"}\n\n")
            self.wfile.flush()
            return

        sent = 0
        while True:
            log = state["log"]
            while sent < len(log):
                line = log[sent]
                msg = json.dumps({"type": "log", "line": line})
                try:
                    self.wfile.write(f"data: {msg}\n\n".encode())
                    self.wfile.flush()
                except BrokenPipeError:
                    return
                sent += 1

            if state["done"]:
                msg = json.dumps({"type": "done", "success": state["success"]})
                try:
                    self.wfile.write(f"data: {msg}\n\n".encode())
                    self.wfile.flush()
                except BrokenPipeError:
                    pass
                return

            time.sleep(0.2)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        # ── Serve dashboard.html ──
        if path == "/" or path == "/dashboard.html":
            self._send_file(os.path.join(BASE_DIR, "dashboard.html"), "text/html")
            return

        # ── API: Phase status ──
        if path == "/api/status":
            status = {}
            for pid in PHASE_CONFIG:
                is_running = pid in running_phases and not running_phases[pid]["done"]
                status[str(pid)] = {
                    "complete": phase_is_complete(pid),
                    "running": is_running,
                }
            # Also list which data files exist
            data_files = {}
            for pid, cfg in PHASE_CONFIG.items():
                for key, fpath in cfg.get("data_files", {}).items():
                    full = os.path.join(BASE_DIR, fpath)
                    data_files[key] = os.path.exists(full)
            status["data_files"] = data_files
            self._send_json(status)
            return

        # ── API: Run a phase ──
        if path.startswith("/api/run/"):
            try:
                phase_id = int(path.split("/")[-1])
            except ValueError:
                self._send_json({"error": "Invalid phase ID"}, 400)
                return

            if phase_id not in PHASE_CONFIG:
                self._send_json({"error": "Phase not found"}, 404)
                return

            # Check if already running
            if phase_id in running_phases and not running_phases[phase_id]["done"]:
                # Stream existing logs
                self._send_sse(phase_id)
                return

            # Start the phase
            state = {"thread": None, "process": None, "done": False, "success": False, "log": []}
            running_phases[phase_id] = state
            t = threading.Thread(target=run_phase_subprocess, args=(phase_id,), daemon=True)
            state["thread"] = t
            t.start()

            # Stream logs via SSE
            self._send_sse(phase_id)
            return

        # ── API: Stop a running phase ──
        if path.startswith("/api/stop/"):
            try:
                phase_id = int(path.split("/")[-1])
            except ValueError:
                self._send_json({"error": "Invalid phase ID"}, 400)
                return
            state = running_phases.get(phase_id)
            if state and not state["done"] and state["process"]:
                state["process"].terminate()
                state["done"] = True
                state["success"] = False
                state["log"].append("[DASHBOARD] ⚠ Phase terminated by user")
                self._send_json({"stopped": True})
            else:
                self._send_json({"stopped": False})
            return

        # ── API: Get data file content (JSON) ──
        if path.startswith("/api/data/"):
            data_key = path.split("/api/data/")[1]
            # Search all phases for this data key
            for cfg in PHASE_CONFIG.values():
                if data_key in cfg.get("data_files", {}):
                    fpath = os.path.join(BASE_DIR, cfg["data_files"][data_key])
                    if os.path.exists(fpath):
                        if fpath.endswith(".json"):
                            with open(fpath) as f:
                                self._send_json(json.load(f))
                        else:
                            self._send_file(fpath)
                    else:
                        self._send_json({"error": "File not found", "path": cfg["data_files"][data_key]}, 404)
                    return
            self._send_json({"error": f"Unknown data key: {data_key}"}, 404)
            return

        # ── API: Get phase logs (if already run, not SSE) ──
        if path.startswith("/api/logs/"):
            try:
                phase_id = int(path.split("/")[-1])
            except ValueError:
                self._send_json({"error": "Invalid phase ID"}, 400)
                return
            state = running_phases.get(phase_id)
            if state:
                self._send_json({
                    "done": state["done"],
                    "success": state["success"],
                    "log": state["log"],
                })
            else:
                self._send_json({"done": False, "log": []})
            return

        # ── Serve static files (outputs/, data/) ──
        if path.startswith("/outputs/") or path.startswith("/data/"):
            safe_path = path.lstrip("/")
            full_path = os.path.join(BASE_DIR, safe_path)
            # Prevent directory traversal
            if os.path.commonpath([BASE_DIR, os.path.abspath(full_path)]) == BASE_DIR:
                self._send_file(full_path)
            else:
                self._send_json({"error": "Forbidden"}, 403)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path

        # ── API: Mark phase as complete (user says files exist) ──
        if path.startswith("/api/mark-complete/"):
            try:
                phase_id = int(path.split("/")[-1])
            except ValueError:
                self._send_json({"error": "Invalid phase ID"}, 400)
                return
            if phase_is_complete(phase_id):
                self._send_json({"marked": True, "already_complete": True})
            else:
                missing = [f for f in PHASE_CONFIG[phase_id]["outputs"]
                           if not os.path.exists(os.path.join(BASE_DIR, f))]
                self._send_json({"marked": False, "missing_files": missing})
            return

        # ── API: Stop ──
        if path.startswith("/api/stop/"):
            self.do_GET()
            return

        self._send_json({"error": "Not found"}, 404)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="AI Detector Dashboard Server")
    parser.add_argument("--port", type=int, default=5050, help="Port to run on (default: 5050)")
    args = parser.parse_args()

    server = HTTPServer(("localhost", args.port), DashboardHandler)
    server.allow_reuse_address = True

    print()
    print("━" * 54)
    print("  🧠 AI Detector — Pipeline Dashboard")
    print(f"  🌐 Open: http://localhost:{args.port}")
    print()
    print("  Phases auto-detected from output files:")
    for pid, cfg in PHASE_CONFIG.items():
        done = "✅" if phase_is_complete(pid) else "⬜"
        print(f"    {done} Phase {pid}: {cfg['name']}")
    print()
    print("  Press Ctrl+C to stop")
    print("━" * 54)
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Dashboard stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
