"""One-command launcher for SalesSphere (initialization + FastAPI + Streamlit)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

from setup_project import initialize_project


PROJECT_ROOT = Path(__file__).resolve().parent


def ensure_initialized() -> None:
    db_path = PROJECT_ROOT / os.getenv("DB_PATH", "data/salessphere.db")
    artifacts_dir = PROJECT_ROOT / os.getenv("ARTIFACTS_DIR", "artifacts")
    data_dir = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    model_bundle = artifacts_dir / "forecast_models.joblib"
    metrics_file = artifacts_dir / "model_metrics.json"

    if not db_path.exists() or not model_bundle.exists() or not metrics_file.exists():
        print("[SalesSphere] Initializing dataset, SQLite database, and ML models...")
        initialize_project(data_dir=data_dir, artifacts_dir=artifacts_dir, db_path=db_path)
    else:
        print("[SalesSphere] Existing database and model artifacts detected; skipping retraining.")


def wait_for_api(health_url: str, timeout_sec: int = 30) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    os.chdir(PROJECT_ROOT)
    ensure_initialized()

    api_host = os.getenv("API_HOST", "127.0.0.1")
    api_port = os.getenv("API_PORT", "8000")
    ui_port = os.getenv("UI_PORT", "8501")
    api_url = f"http://{api_host}:{api_port}"
    ui_url = f"http://localhost:{ui_port}"

    env = os.environ.copy()
    env["API_BASE_URL"] = api_url

    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "api:app",
        "--host",
        api_host,
        "--port",
        api_port,
    ]
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        ui_port,
        "--server.headless",
        "true",
    ]

    print(f"[SalesSphere] Starting FastAPI backend on {api_url} ...")
    api_proc = subprocess.Popen(api_cmd, cwd=str(PROJECT_ROOT), env=env)

    if not wait_for_api(f"{api_url}/health", timeout_sec=30):
        print("[SalesSphere] FastAPI failed to become healthy within 30 seconds.")
        api_proc.terminate()
        return 1

    print(f"[SalesSphere] Starting Streamlit dashboard on {ui_url} ...")
    ui_proc = subprocess.Popen(ui_cmd, cwd=str(PROJECT_ROOT), env=env)

    print("\n" + "=" * 60)
    print("SalesSphere is running!")
    print(f"  Dashboard (Streamlit) : {ui_url}")
    print(f"  Swagger API Docs      : {api_url}/docs")
    print(f"  Health Endpoint       : {api_url}/health")
    print("Press Ctrl+C to stop both services cleanly.")
    print("=" * 60 + "\n")

    if os.getenv("SALESSPHERE_NO_BROWSER", "").lower() not in {"1", "true", "yes"}:
        try:
            time.sleep(1.5)
            webbrowser.open(ui_url)
        except Exception:
            pass

    def _shutdown(*_args) -> None:
        print("\n[SalesSphere] Shutting down services...")
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (ui_proc, api_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    try:
        while True:
            if api_proc.poll() is not None or ui_proc.poll() is not None:
                break
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
