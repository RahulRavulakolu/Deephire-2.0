# DeepHire 2.0 — AI-Powered Technical Interview Platform

> **Real-time AI evaluation across 6 concurrent pipelines. All free APIs.**

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-brightgreen)](https://fastapi.tiangolo.com/)
[![LLaMA 3.3](https://img.shields.io/badge/LLaMA-3.3--70B-purple)](https://groq.com/)
[![Groq](https://img.shields.io/badge/Groq-Free%20Tier-blue)](https://console.groq.com/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## 🏗️ Architecture

DeepHire 2.0 runs **5 microservices** orchestrating **6 AI pipelines** in a 15-minute interview session:

```
Browser Client
    │
    ├── HTTP/WS ──→ Interview Platform (:8000)  [Auth, Sessions, Questions]
    │                   └── Groq/LLaMA-3.3 → Question Generation
    │
    ├── WS Binary ─→ AI Services (:6000)        [Video/Audio Processing]
    │                   ├── DeepFace → Emotion Analysis
    │                   ├── MediaPipe → Eye/Gaze Tracking  
    │                   └── Whisper → Speech Transcription
    │
    ├── POST ──────→ Answer Evaluator (:5000)   [LLM Technical Scoring]
    │                   └── Groq/LLaMA-3.3-70B → Score JSON
    │
    ├── MongoDB (:27017)                         [Persistent Storage + Session State]
```

### 5-Phase Workflow
| Phase | Steps | Description |
|-------|-------|-------------|
| 1 Initiation | Auth → Prefs → Session → Questions | JWT auth, preference setup, LLaMA question generation |
| 2 Capture | WebRTC → Frames → Audio → Upload | 5fps frames, 2s audio chunks via binary WebSocket |
| 3 AI Processing | Emotion → Gaze → Transcription → Metrics | DeepFace + MediaPipe + Whisper running in parallel |
| 4 Evaluation | LLM Score → Aggregate → Broadcast → Persist | LLaMA scoring, 3s WS updates to dashboard |
| 5 Output | Summary → Report → Metrics → Export | Final AI report, PDF/JSON/CSV export |

---

## 🚀 Quick Start

### Option A: Local Development (No Docker)

```bash
# 1. Clone and enter directory
cd "DEEPHIRE 2.0"

# 2. Copy environment config
cp .env.example .env
# Edit .env — add your GROQ_API_KEY (free at https://console.groq.com)

# 3. Install Python dependencies
pip install fastapi uvicorn motor beanie groq python-jose passlib httpx pydantic
pip install deepface mediapipe openai-whisper opencv-python-headless numpy torch

# 4. Make sure MongoDB is running
# MongoDB: Running on localhost:27017

# 5. Verify setup
python setup_check.py

# 6. Start all services
python dev.py

# 7. Open frontend
# Navigate to: frontend/index.html in your browser
```

### Option B: Docker Compose (Recommended for Production)

```bash
# 1. Copy and configure environment
cp .env.example .env
# Edit .env — set GROQ_API_KEY and strong MONGODB_PASSWORD, SECRET_KEY, JWT_SECRET_KEY

# 2. Build and start all services
docker-compose up -d

# 3. Initialize database (first run only)
# MongoDB collections are natively initialized and seeded upon the first launch!

# 4. Verify health
curl http://localhost:8000/health
curl http://localhost:5000/health
curl http://localhost:6000/health

# 5. Access the platform
# Main App:   http://localhost
# API Docs:   http://localhost:8000/docs
# Grafana:    http://localhost:3000 (admin / deephire123)
```

---

## 🔑 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | **YES** | Free key from [console.groq.com](https://console.groq.com) |
| `SECRET_KEY` | **YES** | Flask session secret (32+ random chars) |
| `JWT_SECRET_KEY` | **YES** | JWT signing secret (separate from SECRET_KEY) |
| `MONGODB_PASSWORD` | **YES** | MongoDB password |
| `WHISPER_DEVICE` | No | `cpu` (default) or `cuda` for GPU |
| `PERPLEXITY_API_KEY` | No | Fallback LLM (free tier available) |

---

## 📡 API Reference

### Interview Platform (port 8000)
| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `POST` | `/auth/register` | None | Create account |
| `POST` | `/auth/login` | None | Login → JWT |
| `POST` | `/auth/refresh` | None | Refresh JWT |
| `POST` | `/submit-interview-preferences` | JWT | Create session |
| `GET`  | `/interview?session_id=` | JWT | Get session + question |
| `POST` | `/api/save-answer` | JWT | Submit answer → triggers LLM eval |
| `POST` | `/api/end-interview` | JWT | End session → generate report |
| `GET`  | `/results?session_id=` | JWT | Fetch full results |
| `WS`   | `/chatbot?session_id=&token=` | JWT | Real-time Q&A + score updates |

### Answer Evaluator (port 5000)
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/evaluate` | LLM evaluation of answer |
| `GET`  | `/results/{session_id}` | All evaluations for session |
| `GET`  | `/download/{id}/{fmt}` | Export report (json\|csv) |
| `GET`  | `/metrics` | Prometheus metrics |

### AI Services (port 6000)
| Method | Endpoint | Description |
|--------|----------|-------------|
| `WS`   | `/stream/{session_id}` | Binary video/audio stream |
| `POST` | `/process/frame` | HTTP frame analysis (base64) |
| `POST` | `/process/audio` | HTTP audio analysis (base64) |
| `GET`  | `/metrics` | Prometheus metrics |

---

## 🧠 AI Pipeline Details

### Emotion Analysis (DeepFace)
```python
# Confidence composite formula:
confidence = happy × 0.40 + neutral × 0.30 − fear × 0.80
stress = fear × 0.60 + angry × 0.30
```

### Eye Tracking (MediaPipe FaceMesh)
```python
# Iris landmark indices
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Gaze calculation
gaze_ratio = (iris_cx - eye_min_x) / (eye_max_x - eye_min_x)
on_camera  = 0.38 < gaze_ratio < 0.62  # center zone
gaze_pct   = sum(history[-30:]) / 30 × 100  # 6s rolling avg
```

### LLM Scoring (LLaMA-3.3-70B via Groq — FREE)
```python
# Score weights — MUST NOT be modified
composite = (technical_accuracy × 0.40) 
          + (depth             × 0.30)
          + (practical_examples × 0.20)
          + (communication     × 0.10)

# Model config
model = "llama-3.3-70b-versatile"
temperature = 0.2   # deterministic scoring
response_format = {"type": "json_object"}  # always required
```

### Speech Metrics (Whisper + NLP)
```python
wpm = (word_count / duration) × 60
clarity = 100 − pace_penalty × 30 − filler_ratio × 200
# Filler words: um, uh, like, you know, i mean, basically, literally...
```

---

## 🗄️ Database Schema

```
users          → interview_sessions → answers → evaluations
companies      →┘                              ↑
domains        →┘               emotion_timeline
difficulty_levels →┘
```

---

## 📊 Performance Targets

| Pipeline Step | Target | Current | Degradation Strategy |
|--------------|--------|---------|---------------------|
| DeepFace/frame | <250ms | ~180ms | Skip every 2nd frame if CPU >85% |
| MediaPipe gaze | <50ms | ~35ms | Use rolling avg if detection fails |
| Whisper 2s chunk | <1.5s | ~800ms | Switch to `tiny.en` if GPU <2GB |
| Groq LLM eval | <3s | ~1.8s | Retry once, then Perplexity fallback |
| WS broadcast | Exactly 3s | 3s | Never skip — use cached snapshot |
| DB write | <100ms | ~50ms | Queue writes, batch flush |

---

## 📁 Project Structure

```
DEEPHIRE 2.0/
├── .env.example                 # Environment template
├── docker-compose.yml           # Full stack orchestration
├── dev.py                       # Local development runner
├── setup_check.py               # Pre-flight verification
│
├── backend/
│   ├── common/
│   │   └── models.py            # MongoDB Beanie models
│   ├── interview_platform/
│   │   ├── main.py              # Auth, sessions, WS, Groq Q-gen
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   ├── answer_evaluator/
│   │   ├── main.py              # LLaMA scoring, report export
│   │   ├── requirements.txt
│   │   └── Dockerfile
│   └── ai_services/
│       ├── main.py              # DeepFace + MediaPipe + Whisper
│       ├── requirements.txt
│       └── Dockerfile
│
├── frontend/
│   ├── index.html               # Landing page
│   ├── auth.html                # Login / Register
│   ├── setup.html               # Interview preferences
│   ├── interview.html           # Live interview dashboard
│   ├── results.html             # Results and AI report
│   ├── styles.css               # Complete design system
│   └── app.js                   # Shared JS utilities
│
├── nginx/
│   └── nginx.conf               # Reverse proxy config
│
└── scripts/
    └── prometheus.yml           # Prometheus scrape config
```

---

## 🔧 Troubleshooting

**Q: `GROQ_API_KEY` error on startup**  
A: Get your free key at [console.groq.com](https://console.groq.com). No credit card required. Add to `.env`.

**Q: DeepFace error "No face detected"**  
A: Normal — handled gracefully. System returns last known emotion state.

**Q: Whisper takes too long**  
A: Set `WHISPER_DEVICE=cuda` if you have an NVIDIA GPU. On CPU, ~800ms for 2s chunks is expected.

**Q: WebSocket connection drops**  
A: Session is preserved in MongoDB. Client auto-reconnects within 60s.

**Q: MongoDB connection refused**  
A: Ensure MongoDB is running and `MONGODB_URI` in `.env` is correct.

---

## 📄 License

MIT — Free to use, modify, and deploy. Attribution appreciated.

---

*DeepHire 2.0 — 5 Phases · 20 Steps · 6 AI Services · Real-time parallel pipelines*
