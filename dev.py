#!/usr/bin/env python3
"""
DeepHire 2.0 — Local Development Runner (MongoDB version)
Starts all services without Docker for quick development.

Requirements:
  pip install fastapi uvicorn motor beanie groq 
              python-jose passlib[bcrypt] httpx pydantic[email] deepface 
              mediapipe openai-whisper opencv-python-headless numpy

External: MongoDB running, GROQ_API_KEY set in .env
"""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent

# Load .env
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, _, val = line.partition('=')
            os.environ.setdefault(key.strip(), val.strip())

# Validate GROQ_API_KEY
if not os.environ.get("GROQ_API_KEY") or "YOUR_GROQ" in os.environ.get("GROQ_API_KEY", ""):
    print("❌ ERROR: GROQ_API_KEY not set in .env file")
    print("   Get your free key at: https://console.groq.com/")
    print("   Edit .env and add: GROQ_API_KEY=gsk_your_key_here")
    sys.exit(1)

print("""
==============================================================
          DeepHire 2.0 — Local Development Server            
                                                             
  Services:                                                  
  - Interview Platform   -> http://localhost:8000             
  - Answer Evaluator     -> http://localhost:5000             
  - AI Services          -> http://localhost:6000             
  - Frontend             -> Open frontend/index.html          
==============================================================
""".encode('ascii', errors='replace').decode('ascii'))

# Common environment
common_env = {
    **os.environ,
    "PYTHONPATH": str(ROOT / "backend"),
    "MONGODB_URI": os.environ.get("MONGODB_URI", "mongodb://localhost:27017"),
    "GROQ_API_KEY": os.environ["GROQ_API_KEY"],
    "SECRET_KEY": os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production-abc123"),
    "JWT_SECRET_KEY": os.environ.get("JWT_SECRET_KEY", "dev-jwt-secret-change-in-production-xyz789"),
    "EVALUATOR_URL": "http://localhost:5000",
    "AI_SERVICES_URL": "http://localhost:6000",
    "WHISPER_DEVICE": os.environ.get("WHISPER_DEVICE", "cpu"),
}

# Python interpreter
python = sys.executable

processes = []

def start_service(name, module, port, cwd, extra_env=None):
    env = {**common_env, **(extra_env or {})}
    proc = subprocess.Popen(
        [python, "-m", "uvicorn", module, "--host", "0.0.0.0", "--port", str(port),
         "--reload", "--log-level", "info"],
        cwd=cwd,
        env=env,
    )
    processes.append((name, proc))
    print(f"Started {name} on :{port} (PID {proc.pid})")
    return proc


try:
    # Start all three services
    start_service(
        "Interview Platform",
        "main:app",
        8000,
        str(ROOT / "backend" / "interview_platform"),
    )

    import time
    time.sleep(2)

    start_service(
        "Answer Evaluator",
        "main:app",
        5000,
        str(ROOT / "backend" / "answer_evaluator"),
    )

    time.sleep(1)

    start_service(
        "AI Services",
        "main:app",
        6000,
        str(ROOT / "backend" / "ai_services"),
    )

    print("\n[SUCCESS] All services started!")
    print("[INFO] Open frontend/index.html in your browser to get started\n")
    print("Press Ctrl+C to stop all services\n")

    # Wait for all
    for name, proc in processes:
        proc.wait()

except KeyboardInterrupt:
    print("\n[STOP] Stopping all services...")
    for name, proc in processes:
        proc.terminate()
        print(f"   Stopped {name}")
    print("[DONE] Done")
