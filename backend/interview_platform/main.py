"""
DeepHire 2.0 — Interview Platform Service (Port 8000)
Main orchestration service: auth, session management, question delivery, WebSocket
"""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import httpx
from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, HTTPException,
    Depends, BackgroundTasks, Request
)
from fastapi.middleware.cors import CORSMiddleware
from groq import AsyncGroq
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr

from common.models import (
    User, InterviewSession, Answer, Company,
    Domain, DifficultyLevel, Evaluation, SessionState, init_db
)

# ─── Configuration ────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("interview_platform")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-jwt-secret-change-in-production")
EVALUATOR_URL = os.getenv("EVALUATOR_URL", "http://localhost:5000")
AI_SERVICES_URL = os.getenv("AI_SERVICES_URL", "http://localhost:6000")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_SECONDS = 3600  # 1 hour
REFRESH_TOKEN_EXPIRE_SECONDS = 604800  # 7 days
SESSION_DURATION = 900  # 15 minutes

# ─── Global state ─────────────────────────────────────────────────────────────
groq_client: Optional[AsyncGroq] = None
active_ws_connections: dict[str, list[WebSocket]] = {}  # session_id -> [ws connections]

# ─── Auth helpers ─────────────────────────────────────────────────────────────
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_access_token(data: dict) -> str:
    import time
    payload = {**data, "exp": int(time.time()) + ACCESS_TOKEN_EXPIRE_SECONDS, "type": "access"}
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=ALGORITHM)


def create_refresh_token(data: dict) -> str:
    import time
    payload = {**data, "exp": int(time.time()) + REFRESH_TOKEN_EXPIRE_SECONDS, "type": "refresh"}
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(request: Request) -> dict:
    auth = request.headers.get("Authorization", "")
    token = auth.replace("Bearer ", "") if auth.startswith("Bearer ") else ""
    if not token:
        # Try cookie
        token = request.cookies.get("access_token", "")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


async def get_or_create_state(session_id: str) -> SessionState:
    state = await SessionState.find_one(SessionState.session_id == session_id)
    if not state:
        state = SessionState(session_id=session_id)
        await state.insert()
    return state


# ─── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global groq_client
    groq_client = AsyncGroq(api_key=GROQ_API_KEY)
    
    # Initialize MongoDB via Beanie
    await init_db(MONGODB_URI)
    
    logger.info("✅ Interview Platform started")
    yield
    logger.info("🛑 Interview Platform stopped")


# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DeepHire 2.0 — Interview Platform",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────
class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    name: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class PreferencesRequest(BaseModel):
    company: str
    domain: str
    difficulty: str
    mode: str = "video"


class SaveAnswerRequest(BaseModel):
    session_id: str
    question_text: str
    answer_text: str
    question_index: int = 0


class EndInterviewRequest(BaseModel):
    session_id: str


# ─── Auth Routes ─────────────────────────────────────────────────────────────
@app.post("/auth/register", status_code=201)
async def register(req: RegisterRequest):
    existing_user = await User.find_one(User.email == req.email)
    if existing_user:
        raise HTTPException(status_code=409, detail="Email already registered")

    user = User(
        email=req.email,
        password_hash=hash_password(req.password),
        name=req.name,
        role="candidate",
    )
    await user.insert()

    access_token = create_access_token({"sub": str(user.id), "email": user.email, "name": user.name})
    refresh_token = create_refresh_token({"sub": str(user.id)})

    # Store refresh token in SessionState
    state = await get_or_create_state(str(user.id))
    state.refresh_token = refresh_token
    await state.save()

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user": {"id": str(user.id), "email": user.email, "name": user.name}
    }


@app.post("/auth/login")
async def login(req: LoginRequest):
    user = await User.find_one(User.email == req.email)
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account deactivated")

    access_token = create_access_token({"sub": str(user.id), "email": user.email, "name": user.name})
    refresh_token = create_refresh_token({"sub": str(user.id)})

    state = await get_or_create_state(str(user.id))
    state.refresh_token = refresh_token
    await state.save()

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user": {"id": str(user.id), "email": user.email, "name": user.name}
    }


@app.post("/auth/refresh")
async def refresh_token_endpoint(request: Request):
    body = await request.json()
    token = body.get("refresh_token", "")
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("type") != "refresh":
            raise HTTPException(status_code=401, detail="Invalid token type")
        user_id = payload["sub"]
        
        state = await SessionState.find_one(SessionState.session_id == user_id)
        if not state or state.refresh_token != token:
            raise HTTPException(status_code=401, detail="Token revoked")
            
        new_access = create_access_token({"sub": user_id})
        return {"access_token": new_access, "token_type": "bearer"}
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid refresh token")


# ─── Session Routes ───────────────────────────────────────────────────────────
@app.post("/submit-interview-preferences")
async def submit_preferences(
    req: PreferencesRequest,
    user: dict = Depends(get_current_user)
):
    session = InterviewSession(
        user_id=user["sub"],
        company_name=req.company,
        domain_name=req.domain,
        difficulty_level=req.difficulty,
        mode=req.mode,
        status="pending",
    )
    await session.insert()

    session_id = str(session.id)

    state = await get_or_create_state(session_id)
    state.score_store = {
        "confidence": None, "stress": None, "dominant": None,
        "on_camera": None, "gaze_ratio": None, "gaze_pct": None,
        "text": "", "wpm": 0, "fillers": 0, "clarity": 80.0,
        "technical_accuracy": 0, "depth": 0, "practical_examples": 0,
        "communication": 0, "composite": 0.0,
        "strengths": [], "improvements": [], "follow_up": "",
        "elapsed": 0, "session_id": session_id,
        "ts": int(datetime.now(timezone.utc).timestamp() * 1000)
    }
    state.prefs = {"company": req.company, "domain": req.domain, "difficulty": req.difficulty, "mode": req.mode}
    state.q_index = 0
    await state.save()

    # Generate questions asynchronously
    asyncio.create_task(generate_questions(session_id, req.company, req.domain, req.difficulty))

    return {"session_id": session_id, "status": "initialized", "duration_seconds": SESSION_DURATION}


async def generate_questions(session_id: str, company: str, domain: str, difficulty: str):
    """Generate 8-10 adaptive questions using LLaMA-3.3 via Groq."""
    try:
        prompt = f"""You are a senior {domain} interviewer at {company}. 
Generate exactly 8 technical interview questions for a {difficulty} level candidate.
Return ONLY valid JSON with this exact structure:
{{
  "questions": [
    {{"id": 1, "text": "question text here", "expected_key_points": ["point1", "point2"]}},
    ...
  ]
}}
Domain: {domain} | Company: {company} | Difficulty: {difficulty}
Questions should be challenging, technical, and specific to {company}'s engineering culture."""

        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.7,
            max_tokens=2048,
        )

        content = response.choices[0].message.content
        data = json.loads(content)
        questions = data.get("questions", [])

        state = await get_or_create_state(session_id)
        state.questions = questions
        await state.save()

        # Notify connected WebSocket clients
        if session_id in active_ws_connections:
            first_q = questions[0] if questions else {"text": "Tell me about yourself.", "id": 1}
            payload = json.dumps({
                "type": "question",
                "question": first_q["text"],
                "question_index": 0,
                "total_questions": len(questions),
            })
            for ws in active_ws_connections[session_id]:
                try:
                    await ws.send_text(payload)
                except Exception:
                    pass

        logger.info(f"✅ Generated {len(questions)} questions for session {session_id}")
    except Exception as e:
        logger.error(f"❌ Question generation failed: {e}")
        # Fallback questions
        fallback = [
            {"id": 1, "text": f"Tell me about your experience with {domain}.", "expected_key_points": []},
            {"id": 2, "text": "Describe a challenging technical problem you've solved.", "expected_key_points": []},
            {"id": 3, "text": "How do you approach system design?", "expected_key_points": []},
            {"id": 4, "text": "What are your thoughts on code quality and testing?", "expected_key_points": []},
            {"id": 5, "text": "Explain a time you optimized a slow system.", "expected_key_points": []},
        ]
        state = await get_or_create_state(session_id)
        state.questions = fallback
        await state.save()


@app.get("/interview")
async def get_interview(session_id: str, user: dict = Depends(get_current_user)):
    state = await SessionState.find_one(SessionState.session_id == session_id)
    questions = state.questions if state and state.questions else []
    prefs = state.prefs if state and state.prefs else {}
    q_index = state.q_index if state else 0

    current_question = questions[q_index] if questions and q_index < len(questions) else None

    return {
        "session_id": session_id,
        "preferences": prefs,
        "current_question": current_question,
        "question_index": q_index,
        "total_questions": len(questions),
        "duration_seconds": SESSION_DURATION,
    }


@app.post("/api/save-answer")
async def save_answer(
    req: SaveAnswerRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
):
    # Save answer to DB
    answer = Answer(
        session_id=req.session_id,
        question_text=req.question_text,
        answer_text=req.answer_text,
        submitted_at=datetime.now(timezone.utc),
    )
    await answer.insert()

    # Advance question index
    state = await SessionState.find_one(SessionState.session_id == req.session_id)
    q_index = 0
    questions = []
    if state:
        state.q_index += 1
        await state.save()
        q_index = state.q_index
        questions = state.questions or []

    # Trigger async LLM evaluation
    background_tasks.add_task(trigger_evaluation, req.session_id, str(answer.id), req.question_text, req.answer_text)

    # Get next question
    next_question = questions[q_index] if q_index < len(questions) else None

    return {
        "answer_id": str(answer.id),
        "status": "saved",
        "next_question": next_question,
        "question_index": q_index,
        "total_questions": len(questions),
    }


async def trigger_evaluation(session_id: str, answer_id: str, question: str, answer: str):
    """Trigger LLM evaluation via Answer Evaluator service."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{EVALUATOR_URL}/evaluate", json={
                "session_id": session_id,
                "answer_id": answer_id,
                "question": question,
                "answer": answer,
            })
            if resp.status_code == 200:
                scores = resp.json()
                # Update score_store in state
                state = await SessionState.find_one(SessionState.session_id == session_id)
                if state:
                    if not state.score_store:
                        state.score_store = {}
                    state.score_store.update({
                        "technical_accuracy": scores.get("technical_accuracy", 0),
                        "depth": scores.get("depth", 0),
                        "practical_examples": scores.get("practical_examples", 0),
                        "communication": scores.get("communication", 0),
                        "composite": scores.get("composite", 0.0),
                        "strengths": scores.get("strengths", []),
                        "improvements": scores.get("improvements", []),
                        "follow_up": scores.get("follow_up", ""),
                    })
                    await state.save()
    except Exception as e:
        logger.error(f"Evaluation trigger failed: {e}")


@app.post("/api/end-interview")
async def end_interview(
    req: EndInterviewRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
):
    session_id = req.session_id

    # Update session status
    session = await InterviewSession.get(session_id)
    if session:
        session.status = "completed"
        session.end_time = datetime.now(timezone.utc)
        await session.save()

    # Trigger final report generation
    background_tasks.add_task(generate_final_report, session_id)

    # Notify WebSocket clients
    if session_id in active_ws_connections:
        payload = json.dumps({"type": "session_ended", "status": "completed"})
        for ws in active_ws_connections[session_id]:
            try:
                await ws.send_text(payload)
            except Exception:
                pass

    return {"status": "ended", "session_id": session_id}


async def generate_final_report(session_id: str):
    """Generate comprehensive final AI report."""
    try:
        # Fetch all answers + evaluations for this session
        answers = await Answer.find(Answer.session_id == session_id).to_list()

        state = await SessionState.find_one(SessionState.session_id == session_id)
        aggregate = state.score_store if state and state.score_store else {}

        qa_history = "\n".join([
            f"Q: {a.question_text}\nA: {a.answer_text or '(no answer)'}"
            for a in answers
        ])

        conf = aggregate.get('confidence')
        gaze = aggregate.get('gaze_pct')
        conf_text = f"{conf}/100" if conf is not None else "N/A (Camera Disabled)"
        gaze_text = f"{gaze}/100" if gaze is not None else "N/A (Camera Disabled)"

        prompt = f"""You are an expert technical interviewer and career coach.
Analyze this complete interview session and generate a comprehensive evaluation report.

SESSION DATA:
{qa_history}

AGGREGATE SCORES:
- Technical Accuracy: {aggregate.get('technical_accuracy', 0)}/100
- Depth: {aggregate.get('depth', 0)}/100
- Communication: {aggregate.get('communication', 0)}/100
- Confidence: {conf_text}
- Eye Contact: {gaze_text}

(Note: If behavioral scores show N/A because the camera was disabled, do NOT penalize the candidate for them, and explicitly omit any mention of confidence or eye contact from the summary and strengths/improvements.)

Return ONLY valid JSON:
{{
  "overall_score": <0-100>,
  "grade": "<A/B/C/D/F>",
  "hire_recommendation": "<Strong Yes/Yes/Maybe/No>",
  "strengths": ["strength1", "strength2", "strength3"],
  "improvements": ["area1", "area2", "area3"],
  "skill_gaps": ["gap1", "gap2"],
  "study_resources": [
    {{"topic": "topic name", "resource": "resource name/URL", "priority": "High/Medium/Low"}}
  ],
  "summary": "2-3 paragraph narrative summary of the candidate's performance",
  "next_steps": ["step1", "step2", "step3"]
}}"""

        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=1024,
        )

        report_data = json.loads(response.choices[0].message.content)

        # Compute composite
        evals = await Evaluation.find(Evaluation.session_id == session_id).to_list()
        composites = [e.composite for e in evals if e.composite]
        avg_composite = sum(composites) / len(composites) if composites else 0

        # Update session with final composite
        session = await InterviewSession.get(session_id)
        if session:
            session.composite_score = avg_composite
            await session.save()

        # Store final report in latest evaluation
        if evals:
            latest_eval = evals[-1]
            latest_eval.final_report = json.dumps(report_data)
            await latest_eval.save()

        # Cache final report in state
        if state:
            state.report = report_data
            await state.save()

        logger.info(f"✅ Final report generated for session {session_id}")
    except Exception as e:
        logger.error(f"❌ Final report generation failed: {e}")


@app.get("/results")
async def get_results(session_id: str, user: dict = Depends(get_current_user)):
    state = await SessionState.find_one(SessionState.session_id == session_id)
    score_store = state.score_store if state and state.score_store else {}
    report = state.report if state else None

    # Get session details
    session = await InterviewSession.get(session_id)

    # Get all answers
    answers = await Answer.find(Answer.session_id == session_id).to_list()

    # Get evaluations
    evals = await Evaluation.find(Evaluation.session_id == session_id).to_list()

    return {
        "session_id": session_id,
        "status": session.status if session else "unknown",
        "composite_score": session.composite_score if session else 0,
        "score_store": score_store,
        "final_report": report,
        "answers": [
            {
                "question": a.question_text,
                "answer": a.answer_text,
                "wpm": a.wpm,
                "clarity": a.clarity,
            }
            for a in answers
        ],
        "evaluations": [
            {
                "technical_accuracy": e.technical_accuracy,
                "depth": e.depth,
                "communication": e.communication,
                "composite": e.composite,
                "strengths": e.strengths,
                "improvements": e.improvements,
            }
            for e in evals
        ],
    }


# ─── WebSocket — Real-time Chat + Score Broadcast ─────────────────────────────
@app.websocket("/chatbot")
async def chatbot_ws(websocket: WebSocket, session_id: str, token: str = ""):
    await websocket.accept()

    # Authenticate
    try:
        jwt.decode(token, JWT_SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        await websocket.send_text(json.dumps({"type": "error", "message": "Unauthorized"}))
        await websocket.close(code=4001)
        return

    # Register connection
    if session_id not in active_ws_connections:
        active_ws_connections[session_id] = []
    active_ws_connections[session_id].append(websocket)

    # Update session status to active
    session = await InterviewSession.get(session_id)
    if session:
        session.status = "active"
        session.start_time = datetime.now(timezone.utc)
        await session.save()

    # Send first question if available
    state = await SessionState.find_one(SessionState.session_id == session_id)
    if state and state.questions:
        await websocket.send_text(json.dumps({
            "type": "question",
            "question": state.questions[0]["text"],
            "question_index": 0,
            "total_questions": len(state.questions),
        }))
    else:
        await websocket.send_text(json.dumps({
            "type": "status",
            "message": "Generating questions, please wait...",
        }))

    # Start broadcast loop for this session
    broadcast_task = asyncio.create_task(broadcast_scores(websocket, session_id))

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("type") == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))

            elif msg.get("type") == "next_question":
                st = await SessionState.find_one(SessionState.session_id == session_id)
                q_index = st.q_index if st else 0
                questions = st.questions if st and st.questions else []

                if q_index < len(questions):
                    await websocket.send_text(json.dumps({
                        "type": "question",
                        "question": questions[q_index]["text"],
                        "question_index": q_index,
                        "total_questions": len(questions),
                    }))
                else:
                    await websocket.send_text(json.dumps({
                        "type": "interview_complete",
                        "message": "All questions answered. Interview ending..."
                    }))

    except WebSocketDisconnect:
        logger.info(f"Client disconnected from session {session_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        broadcast_task.cancel()
        if session_id in active_ws_connections:
            try:
                active_ws_connections[session_id].remove(websocket)
            except ValueError:
                pass
            if not active_ws_connections[session_id]:
                del active_ws_connections[session_id]


async def broadcast_scores(websocket: WebSocket, session_id: str):
    """Broadcast score updates every 3 seconds."""
    import time
    start_time = time.time()
    while True:
        try:
            await asyncio.sleep(3)
            state = await SessionState.find_one(SessionState.session_id == session_id)
            if not state or not getattr(state, "score_store", None):
                continue
            store = state.score_store
            elapsed = int(time.time() - start_time)
            store["elapsed"] = elapsed

            if elapsed >= SESSION_DURATION:
                await websocket.send_text(json.dumps({
                    "type": "timeout",
                    "message": "Session time limit reached",
                }))
                break

            pending = store.get("pending_text", "")
            if pending:
                store["pending_text"] = ""
                state.score_store = store.copy()
                await state.save()

            def clean_val(v):
                if v is None: return None
                if isinstance(v, float) and (v != v or v == float('inf') or v == float('-inf')): return None
                return v

            payload = {
                "type": "score_update",
                "ts": int(time.time() * 1000),
                "confidence": clean_val(store.get("confidence")),
                "stress": clean_val(store.get("stress")),
                "eye_contact": clean_val(store.get("gaze_pct")),
                "wpm": clean_val(store.get("wpm", 0)),
                "fillers": clean_val(store.get("fillers", 0)),
                "technical": clean_val(store.get("composite", 0)),
                "text": pending or "",
                "elapsed_s": elapsed,
            }
            await websocket.send_text(json.dumps(payload))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Broadcast error: {e}")
            break


# ─── Health & Metrics ─────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "service": "interview-platform", "version": "2.0.0"}


@app.get("/api/companies")
async def get_companies():
    companies = await Company.find_all().to_list()
    return [{"id": str(c.id), "name": c.name} for c in companies]


@app.get("/api/domains")
async def get_domains():
    domains = await Domain.find_all().to_list()
    return [{"id": str(d.id), "name": d.name} for d in domains]


@app.get("/api/difficulties")
async def get_difficulties():
    difficulties = await DifficultyLevel.find_all().to_list()
    return [{"id": str(d.id), "level": d.level} for d in difficulties]
