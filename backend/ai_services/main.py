"""
DeepHire 2.0 — AI Services (Port 6000)
Parallel video/audio/gaze processing pipeline
- DeepFace for emotion analysis
- MediaPipe FaceMesh for eye tracking
- OpenAI Whisper (local) for speech transcription
- NLP post-processing for speech metrics
"""
import asyncio
import base64
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from collections import deque
from typing import Optional
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import (
    Counter, Histogram, Gauge,
    generate_latest, CONTENT_TYPE_LATEST
)
from pydantic import BaseModel
# ─── Configuration ────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai_services")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
EVALUATOR_URL = os.getenv("EVALUATOR_URL", "http://localhost:5000")

from common.models import SessionState, init_db

# ─── Lazy model loading ───────────────────────────────────────────────────────
_whisper_model = None
_mediapipe_face_mesh = None
_models_loaded = False

FILLER_WORDS = {
    "um", "uh", "like", "basically", "literally", "actually", "you know",
    "i mean", "right", "so", "well", "kind of", "sort of", "hmm", "ah"
}

# ─── Prometheus Metrics ───────────────────────────────────────────────────────
frames_processed = Counter("deephire_frames_processed_total", "Total video frames processed")
audio_chunks_processed = Counter("deephire_audio_chunks_processed_total", "Total audio chunks processed")
emotion_latency = Histogram("deephire_emotion_latency_seconds", "DeepFace emotion analysis latency")
gaze_latency = Histogram("deephire_gaze_latency_seconds", "MediaPipe gaze tracking latency")
whisper_latency = Histogram("deephire_whisper_latency_seconds", "Whisper transcription latency")
active_sessions_gauge = Gauge("deephire_active_sessions", "Number of active AI processing sessions")

# ─── Per-session state ────────────────────────────────────────────────────────
session_states: dict[str, dict] = {}



def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        logger.info(f"Loading Whisper base.en on {WHISPER_DEVICE}...")
        _whisper_model = whisper.load_model("base.en", device=WHISPER_DEVICE)
        logger.info("✅ Whisper model loaded")
    return _whisper_model


def get_mediapipe():
    global _mediapipe_face_mesh
    if _mediapipe_face_mesh is None:
        import mediapipe as mp
        _mediapipe_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        logger.info("✅ MediaPipe FaceMesh loaded")
    return _mediapipe_face_mesh

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load models in background
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, get_whisper_model)
    loop.run_in_executor(None, get_mediapipe)

    await init_db(MONGODB_URI)

    logger.info("✅ AI Services started")
    yield
    logger.info("🛑 AI Services stopped")


app = FastAPI(
    title="DeepHire 2.0 — AI Services",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Emotion Analysis (DeepFace) ──────────────────────────────────────────────
async def analyze_emotion(frame_bytes: bytes, session_id: str) -> dict:
    """Analyze emotion from JPEG frame using DeepFace."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_analyze_emotion, frame_bytes, session_id)


def _sync_analyze_emotion(frame_bytes: bytes, session_id: str) -> dict:
    """Synchronous DeepFace analysis (CPU-bound, runs in thread pool)."""
    try:
        from deepface import DeepFace
        import cv2

        # Decode JPEG
        nparr = np.frombuffer(frame_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return _last_known_emotion(session_id)

        t0 = time.time()
        result = DeepFace.analyze(
            img_path=img,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        latency = time.time() - t0
        emotion_latency.observe(latency)

        if isinstance(result, list):
            result = result[0]

        emotions = result.get("emotion", {})
        dominant = result.get("dominant_emotion", "neutral")

        happy = emotions.get("happy", 0)
        neutral = emotions.get("neutral", 0)
        fear = emotions.get("fear", 0)
        angry = emotions.get("angry", 0)
        surprise = emotions.get("surprise", 0)

        confidence = max(0, min(100, happy * 0.4 + neutral * 0.3 - fear * 0.8 + surprise * 0.1))
        stress = max(0, min(100, fear * 0.6 + angry * 0.3))

        frames_processed.inc()

        state = {
            "confidence": round(confidence, 2),
            "stress": round(stress, 2),
            "dominant": dominant,
            "ts": int(time.time() * 1000),
        }

        # Cache last known state
        if session_id in session_states:
            session_states[session_id]["last_emotion"] = state

        return state

    except Exception as e:
        logger.warning(f"DeepFace error: {e}")
        return _last_known_emotion(session_id)


def _last_known_emotion(session_id: str) -> dict:
    """Return last known emotion state on detection failure."""
    if session_id in session_states and "last_emotion" in session_states[session_id]:
        return session_states[session_id]["last_emotion"]
    return {"confidence": None, "stress": None, "dominant": None, "ts": int(time.time() * 1000)}


# ─── Eye Tracking (MediaPipe FaceMesh) ────────────────────────────────────────
# MediaPipe iris landmark indices
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE_SOCKET = [362, 382, 381, 380, 374, 373, 390, 249, 263]

async def analyze_gaze(frame_bytes: bytes, session_id: str) -> dict:
    """Track eye gaze direction using MediaPipe FaceMesh."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_analyze_gaze, frame_bytes, session_id)


def _sync_analyze_gaze(frame_bytes: bytes, session_id: str) -> dict:
    """Synchronous gaze analysis."""
    try:
        import cv2

        nparr = np.frombuffer(frame_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return _last_known_gaze(session_id)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_mesh = get_mediapipe()

        t0 = time.time()
        result = face_mesh.process(rgb)
        gaze_latency.observe(time.time() - t0)

        if not result.multi_face_landmarks:
            return _last_known_gaze(session_id)

        landmarks = result.multi_face_landmarks[0].landmark
        h, w = img.shape[:2]

        # Get iris center (average of iris landmarks)
        iris_points = LEFT_IRIS + RIGHT_IRIS
        iris_xs = [landmarks[i].x * w for i in iris_points if i < len(landmarks)]
        if not iris_xs:
            return _last_known_gaze(session_id)

        iris_cx = sum(iris_xs) / len(iris_xs)

        # Get eye socket bounds
        socket_xs = [landmarks[i].x * w for i in LEFT_EYE_SOCKET if i < len(landmarks)]
        if not socket_xs:
            return _last_known_gaze(session_id)

        eye_min_x = min(socket_xs)
        eye_max_x = max(socket_xs)

        if eye_max_x == eye_min_x:
            return _last_known_gaze(session_id)

        gaze_ratio = (iris_cx - eye_min_x) / (eye_max_x - eye_min_x)
        gaze_ratio = max(0.0, min(1.0, gaze_ratio))

        # On-camera zone: 0.38 – 0.62
        on_camera = 0.38 < gaze_ratio < 0.62

        # 30-frame rolling average (6s @ 5fps)
        if session_id not in session_states:
            session_states[session_id] = {}
        if "gaze_history" not in session_states[session_id]:
            session_states[session_id]["gaze_history"] = deque(maxlen=30)

        session_states[session_id]["gaze_history"].append(1 if on_camera else 0)
        history = session_states[session_id]["gaze_history"]
        gaze_pct = sum(history) / len(history) * 100

        state = {
            "on_camera": on_camera,
            "gaze_ratio": round(gaze_ratio, 3),
            "gaze_pct": round(gaze_pct, 2),
        }
        session_states[session_id]["last_gaze"] = state
        return state

    except Exception as e:
        logger.warning(f"MediaPipe gaze error: {e}")
        return _last_known_gaze(session_id)


def _last_known_gaze(session_id: str) -> dict:
    if session_id in session_states and "last_gaze" in session_states[session_id]:
        return session_states[session_id]["last_gaze"]
    return {"on_camera": None, "gaze_ratio": None, "gaze_pct": None}


# ─── Speech Transcription (Whisper) ──────────────────────────────────────────
async def transcribe_audio(audio_bytes: bytes) -> dict:
    """Transcribe PCM audio using Whisper base.en."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _sync_transcribe, audio_bytes)


def _sync_transcribe(audio_bytes: bytes) -> dict:
    """Synchronous Whisper transcription."""
    try:
        import whisper

        # Convert raw PCM float32 to numpy array
        audio_array = np.frombuffer(audio_bytes, dtype=np.float32)

        if audio_array.size == 0:
            return {"text": "", "wpm": 0, "fillers": 0, "clarity": 80.0, "duration": 0}

        # Whisper expects 16kHz mono float32
        t0 = time.time()
        model = get_whisper_model()
        result = model.transcribe(
            audio_array,
            language="en",
            word_timestamps=True,
            fp16=(WHISPER_DEVICE == "cuda"),
        )
        latency = time.time() - t0
        whisper_latency.observe(latency)

        text = result.get("text", "").strip()
        words = text.split() if text else []

        # Duration from word timestamps
        segments = result.get("segments", [])
        duration = segments[-1]["end"] if segments else 2.0
        duration = max(duration, 0.1)

        # Speech Metrics
        wpm = int(len(words) / duration * 60) if words else 0

        # Filler word detection (unigrams + bigrams)
        text_lower = text.lower()
        filler_count = 0
        for filler in FILLER_WORDS:
            filler_count += text_lower.count(filler)

        # Clarity score formula
        pace_penalty = abs(wpm - 140) / 100 * 30 if wpm > 0 else 30
        filler_ratio = filler_count / max(len(words), 1)
        clarity = max(0, min(100, 100 - pace_penalty - filler_ratio * 200))

        audio_chunks_processed.inc()

        return {
            "text": text,
            "wpm": max(0, min(wpm, 300)),
            "fillers": filler_count,
            "clarity": round(clarity, 2),
            "duration": round(duration, 2),
        }

    except Exception as e:
        logger.warning(f"Whisper error: {e}")
        return {"text": "", "wpm": 0, "fillers": 0, "clarity": 80.0, "duration": 0}


async def update_score_store(session_id: str, updates: dict):
    """Thread-safe update of MongoDB score_store."""
    try:
        state = await SessionState.find_one(SessionState.session_id == session_id)
        if state:
            if not getattr(state, "score_store", None):
                state.score_store = {}
            if "text" in updates and updates["text"]:
                pending = state.score_store.get("pending_text", "")
                if pending is None:
                    pending = ""
                state.score_store["pending_text"] = (str(pending) + " " + str(updates["text"])).strip()
            
            # Avoid overwriting with None if we already have data
            for k, v in updates.items():
                if v is not None or k not in state.score_store:
                    state.score_store[k] = v
                    
            # Force Beanie to acknowledge the update
            state.score_store = state.score_store.copy()
            await state.save()
    except Exception as e:
        logger.error(f"Score store update error: {e}")


# ─── WebSocket — Binary Stream Processing ─────────────────────────────────────
@app.websocket("/stream/{session_id}")
async def stream_processor(websocket: WebSocket, session_id: str):
    """
    Receives binary frames and audio chunks from the browser.
    Runs emotion, gaze, and transcription in parallel.
    """
    await websocket.accept()
    active_sessions_gauge.inc()

    if session_id not in session_states:
        session_states[session_id] = {"gaze_history": deque(maxlen=30)}

    logger.info(f"🎥 AI stream started for session {session_id}")

    # Queues for parallel processing
    frame_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    audio_queue: asyncio.Queue = asyncio.Queue(maxsize=5)

    # Start parallel processing tasks
    video_task = asyncio.create_task(process_video_pipeline(frame_queue, session_id))
    audio_task = asyncio.create_task(process_audio_pipeline(audio_queue, session_id))

    try:
        while True:
            # Receive binary message
            data = await websocket.receive()

            if "bytes" in data and data["bytes"]:
                raw = data["bytes"]

                # Parse header: first 128 bytes as JSON metadata
                try:
                    header_end = raw.index(b'\x00')
                    header = json.loads(raw[:header_end].decode("utf-8"))
                    payload = raw[header_end + 1:]
                except (ValueError, json.JSONDecodeError):
                    # Simple binary without header — treat as frame
                    header = {"type": "frame"}
                    payload = raw

                msg_type = header.get("type", "frame")

                if msg_type == "frame":
                    try:
                        frame_queue.put_nowait(payload)
                    except asyncio.QueueFull:
                        pass  # Drop frame if queue full

                elif msg_type == "audio":
                    try:
                        audio_queue.put_nowait(payload)
                    except asyncio.QueueFull:
                        pass  # Drop chunk if queue full

            elif "text" in data:
                msg = json.loads(data["text"])
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                elif msg.get("type") == "end":
                    break

    except WebSocketDisconnect:
        logger.info(f"AI stream disconnected for session {session_id}")
    except Exception as e:
        logger.error(f"AI stream error: {e}")
    finally:
        video_task.cancel()
        audio_task.cancel()
        active_sessions_gauge.dec()
        if session_id in session_states:
            del session_states[session_id]


async def process_video_pipeline(queue: asyncio.Queue, session_id: str):
    """
    Continuous video processing loop.
    Each frame: emotion analysis + gaze tracking in parallel.
    """
    while True:
        try:
            frame_bytes = await asyncio.wait_for(queue.get(), timeout=1.0)

            # Run emotion and gaze in parallel
            emotion_task = asyncio.create_task(analyze_emotion(frame_bytes, session_id))
            gaze_task = asyncio.create_task(analyze_gaze(frame_bytes, session_id))

            emotion_data, gaze_data = await asyncio.gather(emotion_task, gaze_task)

            # Merge into score_store
            await update_score_store(session_id, {**emotion_data, **gaze_data})

        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Video pipeline error: {e}")


async def process_audio_pipeline(queue: asyncio.Queue, session_id: str):
    """
    Continuous audio transcription loop.
    Each chunk: Whisper transcription + NLP metrics.
    """
    while True:
        try:
            audio_bytes = await asyncio.wait_for(queue.get(), timeout=2.0)

            speech_data = await transcribe_audio(audio_bytes)

            if speech_data["text"]:
                await update_score_store(session_id, {
                    "text": speech_data["text"],
                    "wpm": speech_data["wpm"],
                    "fillers": speech_data["fillers"],
                    "clarity": speech_data["clarity"],
                })

        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Audio pipeline error: {e}")


# ─── HTTP Endpoints for Frame/Audio submission (fallback for non-WS clients) ──
class FrameRequest(BaseModel):
    session_id: str
    frame_b64: str  # Base64-encoded JPEG


class AudioRequest(BaseModel):
    session_id: str
    audio_b64: str  # Base64-encoded float32 PCM


@app.post("/process/frame")
async def process_frame_http(req: FrameRequest):
    """HTTP fallback for frame processing."""
    frame_bytes = base64.b64decode(req.frame_b64)
    emotion_task = asyncio.create_task(analyze_emotion(frame_bytes, req.session_id))
    gaze_task = asyncio.create_task(analyze_gaze(frame_bytes, req.session_id))
    emotion_data, gaze_data = await asyncio.gather(emotion_task, gaze_task)
    result = {**emotion_data, **gaze_data}
    await update_score_store(req.session_id, result)
    return result


@app.post("/process/audio")
async def process_audio_http(req: AudioRequest):
    """HTTP fallback for audio processing."""
    audio_bytes = base64.b64decode(req.audio_b64)
    result = await transcribe_audio(audio_bytes)
    if result["text"]:
        await update_score_store(req.session_id, {
            "text": result["text"],
            "wpm": result["wpm"],
            "fillers": result["fillers"],
            "clarity": result["clarity"],
        })
    return result


# ─── Health & Metrics ─────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "ai-services",
        "version": "2.0.0",
        "whisper_device": WHISPER_DEVICE,
        "active_sessions": len(session_states),
    }


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
