"""
DeepHire 2.0 — Answer Evaluator Service (Port 5000)
LLM-based technical scoring via Groq / LLaMA-3.3-70B using MongoDB/Beanie
"""
import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from groq import AsyncGroq
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY", "")

# LLM Scoring Weights — MUST NOT be modified
WEIGHTS = {
    "technical_accuracy": 0.40,
    "depth": 0.30,
    "practical_examples": 0.20,
    "communication": 0.10,
}

EVAL_SCHEMA = """
{
  "technical_accuracy": <0-100>,
  "depth": <0-100>,
  "practical_examples": <0-100>,
  "communication": <0-100>,
  "composite": <weighted average 0-100>,
  "strengths": ["strength1", "strength2", "strength3"],
  "improvements": ["area1", "area2", "area3"],
  "follow_up": "next suggested question"
}
"""

# ─── Prometheus Metrics ───────────────────────────────────────────────────────
eval_counter = Counter("deephire_evaluations_total", "Total evaluations performed")
eval_latency = Histogram("deephire_eval_latency_seconds", "LLM evaluation latency")
score_gauge = Gauge("deephire_score_composite_gauge", "Latest composite score", ["session_id"])
groq_errors = Counter("deephire_groq_errors_total", "Groq API errors")


from common.models import Evaluation, SessionState, init_db

# ─── Configuration ────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("answer_evaluator")

# ─── Global state ─────────────────────────────────────────────────────────────
groq_client: Optional[AsyncGroq] = None
_groq_retry_count: dict[str, int] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global groq_client
    groq_client = AsyncGroq(api_key=GROQ_API_KEY)
    
    # Initialize MongoDB via Beanie
    await init_db(MONGODB_URI)
    
    logger.info("✅ Answer Evaluator started")
    yield
    logger.info("🛑 Answer Evaluator stopped")


app = FastAPI(
    title="DeepHire 2.0 — Answer Evaluator",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Schemas ──────────────────────────────────────────────────────────────────
class EvaluateRequest(BaseModel):
    session_id: str
    answer_id: str
    question: str
    answer: str
    history: list = []  # Last 3 Q&A pairs


class FinalReportRequest(BaseModel):
    session_id: str


# ─── LLM Evaluation ───────────────────────────────────────────────────────────
async def call_groq_evaluate(question: str, answer: str, history: list, retries: int = 0) -> dict:
    """Call Groq API with LLaMA-3.3-70B for technical evaluation."""
    history_text = "\n".join([
        f"Q: {h.get('question', '')}\nA: {h.get('answer', '')}"
        for h in history[-3:]
    ]) if history else "No prior context."

    prompt = f"""You are a senior technical interviewer. Evaluate the candidate's answer strictly.
Return ONLY valid JSON matching this exact schema: {EVAL_SCHEMA}

QUESTION: {question}

ANSWER: {answer}

PRIOR CONTEXT:
{history_text}

Scoring weights (your composite MUST follow these): accuracy=40%, depth=30%, examples=20%, comm=10%
Be strict but fair. Give honest scores reflecting actual quality."""

    try:
        with eval_latency.time():
            response = await groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=512,
            )

        content = response.choices[0].message.content
        data = json.loads(content)

        # Validate and compute composite
        ta = max(0, min(100, int(data.get("technical_accuracy", 0))))
        dp = max(0, min(100, int(data.get("depth", 0))))
        pe = max(0, min(100, int(data.get("practical_examples", 0))))
        cm = max(0, min(100, int(data.get("communication", 0))))
        composite = (ta * 0.40) + (dp * 0.30) + (pe * 0.20) + (cm * 0.10)

        eval_counter.inc()
        return {
            "technical_accuracy": ta,
            "depth": dp,
            "practical_examples": pe,
            "communication": cm,
            "composite": round(composite, 2),
            "strengths": data.get("strengths", [])[:3],
            "improvements": data.get("improvements", [])[:3],
            "follow_up": str(data.get("follow_up", "")),
        }

    except json.JSONDecodeError as e:
        logger.warning(f"JSON decode error, retrying parse: {e}")
        # Strip markdown fences if present
        content = content.strip().removeprefix("```json").removesuffix("```").strip()
        try:
            data = json.loads(content)
            return data
        except Exception:
            if retries < 2:
                await asyncio.sleep(2)
                return await call_groq_evaluate(question, answer, history, retries + 1)
            groq_errors.inc()
            return _fallback_scores()

    except Exception as e:
        groq_errors.inc()
        logger.error(f"Groq evaluation error: {e}")
        if retries < 2:
            await asyncio.sleep(2)
            return await call_groq_evaluate(question, answer, history, retries + 1)

        # Try Perplexity fallback if available
        if PERPLEXITY_API_KEY and retries == 2:
            return await call_perplexity_evaluate(question, answer)

        return _fallback_scores()


async def call_perplexity_evaluate(question: str, answer: str) -> dict:
    """Fallback: Perplexity API for evaluation."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.perplexity.ai/chat/completions",
                headers={"Authorization": f"Bearer {PERPLEXITY_API_KEY}"},
                json={
                    "model": "llama-3.1-sonar-small-128k-online",
                    "messages": [{"role": "user", "content": f"Evaluate this interview answer. Return JSON: technical_accuracy, depth, practical_examples, communication (all 0-100), composite, strengths list, improvements list.\nQ: {question}\nA: {answer}"}],
                    "temperature": 0.2,
                }
            )
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
    except Exception:
        return _fallback_scores()


def _fallback_scores() -> dict:
    """Return neutral scores as fallback."""
    return {
        "technical_accuracy": 50,
        "depth": 50,
        "practical_examples": 50,
        "communication": 50,
        "composite": 50.0,
        "strengths": ["Answer provided", "Engaged with question"],
        "improvements": ["Add more technical depth", "Include concrete examples"],
        "follow_up": "Can you elaborate on your approach?",
    }


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.post("/evaluate")
async def evaluate(req: EvaluateRequest, background_tasks: BackgroundTasks):
    """Evaluate an answer using LLaMA-3.3-70B via Groq."""
    if not req.answer or len(req.answer.strip()) < 5:
        return _fallback_scores()

    scores = await call_groq_evaluate(req.question, req.answer, req.history)

    # Persist to DB in background
    background_tasks.add_task(persist_evaluation, req.session_id, req.answer_id, scores)

    # Update Redis score_store
    background_tasks.add_task(update_score_store, req.session_id, scores)

    score_gauge.labels(session_id=req.session_id).set(scores["composite"])

    return scores


async def persist_evaluation(session_id: str, answer_id: str, scores: dict):
    """Save evaluation scores to MongoDB."""
    try:
        evaluation = Evaluation(
            answer_id=answer_id,
            session_id=session_id,
            technical_accuracy=scores["technical_accuracy"],
            depth=scores["depth"],
            practical_examples=scores["practical_examples"],
            communication=scores["communication"],
            composite=scores["composite"],
            strengths=scores.get("strengths", []),
            improvements=scores.get("improvements", []),
            follow_up=scores.get("follow_up", ""),
        )
        await evaluation.insert()
        logger.info(f"✅ Evaluation persisted for answer {answer_id}")
    except Exception as e:
        logger.error(f"❌ Failed to persist evaluation: {e}")
        # Buffer to MongoDB for retry
        state = await SessionState.find_one(SessionState.session_id == session_id)
        if state:
            if not state.pending_writes:
                state.pending_writes = []
            state.pending_writes.append({"answer_id": answer_id, "scores": scores})
            await state.save()


async def update_score_store(session_id: str, scores: dict):
    """Update the shared score_store in MongoDB."""
    try:
        state = await SessionState.find_one(SessionState.session_id == session_id)
        if state:
            if not state.score_store:
                state.score_store = {}
            state.score_store.update({k: scores[k] for k in scores if k in state.score_store or k in [
                "technical_accuracy", "depth", "practical_examples",
                "communication", "composite", "strengths", "improvements", "follow_up"
            ]})
            await state.save()
    except Exception as e:
        logger.error(f"Score store update failed: {e}")


@app.get("/results/{session_id}")
async def get_session_results(session_id: str):
    """Get all evaluation results for a session."""
    try:
        evals = await Evaluation.find(Evaluation.session_id == session_id).to_list()

        return {
            "session_id": session_id,
            "evaluations": [
                {
                    "id": str(e.id),
                    "technical_accuracy": e.technical_accuracy,
                    "depth": e.depth,
                    "practical_examples": e.practical_examples,
                    "communication": e.communication,
                    "composite": e.composite,
                    "strengths": e.strengths,
                    "improvements": e.improvements,
                    "follow_up": e.follow_up,
                }
                for e in evals
            ],
            "average_composite": sum(e.composite for e in evals if e.composite) / max(len(evals), 1)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/download/{session_id}/{fmt}")
async def download_report(session_id: str, fmt: str):
    """Export session report in various formats."""
    if fmt not in ("json", "csv"):
        raise HTTPException(status_code=400, detail="Supported formats: json, csv")

    try:
        evals = await Evaluation.find(Evaluation.session_id == session_id).to_list()

        if fmt == "json":
            data = {
                "session_id": session_id,
                "exported_at": str(__import__("datetime").datetime.utcnow()),
                "evaluations": [
                    {
                        "technical_accuracy": e.technical_accuracy,
                        "depth": e.depth,
                        "communication": e.communication,
                        "composite": e.composite,
                    }
                    for e in evals
                ]
            }
            from fastapi.responses import JSONResponse
            return JSONResponse(content=data, headers={
                "Content-Disposition": f"attachment; filename=report_{session_id}.json"
            })

        elif fmt == "csv":
            import csv
            import io
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["technical_accuracy", "depth", "practical_examples", "communication", "composite"])
            for e in evals:
                writer.writerow([e.technical_accuracy, e.depth, e.practical_examples, e.communication, e.composite])

            from fastapi.responses import StreamingResponse
            output.seek(0)
            return StreamingResponse(
                iter([output.getvalue()]),
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename=scores_{session_id}.csv"}
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok", "service": "answer-evaluator", "version": "2.0.0", "model": "llama-3.3-70b-versatile"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
