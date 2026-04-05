"""
DeepHire 2.0 — Common Database Models (MongoDB via Beanie)
Shared across all three microservices.
"""
import uuid
from datetime import datetime, timezone
from typing import Optional, List

from beanie import Document, Indexed
from pydantic import Field


class Company(Document):
    name: Indexed(str, unique=True)
    industry: Optional[str] = None
    headquarters: Optional[str] = None


class Domain(Document):
    name: Indexed(str, unique=True)


class DifficultyLevel(Document):
    level: Indexed(str, unique=True)


class Question(Document):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), alias="_id")
    company_name: Optional[str] = None
    domain_name: Optional[str] = None
    difficulty_level: Optional[str] = None
    text: str
    expected_key_points: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class User(Document):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), alias="_id")
    email: Indexed(str, unique=True)
    password_hash: str
    name: str
    role: str = "candidate"
    is_active: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InterviewSession(Document):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), alias="_id")
    user_id: str
    company_name: Optional[str] = None
    domain_name: Optional[str] = None
    difficulty_level: Optional[str] = None
    mode: str = "video"
    status: str = "pending"
    start_time: Optional[datetime] = Field(default_factory=lambda: datetime.now(timezone.utc))
    end_time: Optional[datetime] = None
    composite_score: Optional[float] = None
    total_questions: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Answer(Document):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), alias="_id")
    session_id: str
    question_id: Optional[str] = None
    question_text: str
    answer_text: Optional[str] = None
    started_at: Optional[datetime] = Field(default_factory=lambda: datetime.now(timezone.utc))
    submitted_at: Optional[datetime] = None
    wpm: Optional[int] = None
    fillers: int = 0
    clarity: Optional[float] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Evaluation(Document):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), alias="_id")
    answer_id: str
    session_id: str
    technical_accuracy: Optional[int] = None
    depth: Optional[int] = None
    practical_examples: Optional[int] = None
    communication: Optional[int] = None
    composite: Optional[float] = None
    strengths: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)
    follow_up: Optional[str] = None
    final_report: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EmotionTimeline(Document):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), alias="_id")
    session_id: str
    ts_ms: int
    confidence: Optional[float] = None
    stress: Optional[float] = None
    dominant: Optional[str] = None
    gaze_pct: Optional[float] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SessionState(Document):
    session_id: Indexed(str, unique=True)
    refresh_token: Optional[str] = None
    questions: Optional[List[dict]] = None
    q_index: int = 0
    prefs: Optional[dict] = None
    score_store: Optional[dict] = Field(default_factory=dict)
    report: Optional[dict] = None
    pending_writes: Optional[List[dict]] = Field(default_factory=list)


async def init_db(mongodb_uri: str, db_name: str = "deephire"):
    """Initialize Beanie ODM and MongoDB connection."""
    import motor.motor_asyncio
    from beanie import init_beanie
    
    client = motor.motor_asyncio.AsyncIOMotorClient(mongodb_uri)
    db = client[db_name]
    
    await init_beanie(database=db, document_models=[
        Company, Domain, DifficultyLevel, Question, User,
        InterviewSession, Answer, Evaluation, EmotionTimeline, SessionState
    ])
    
    # Optional DB Seeding
    if await Company.count() == 0:
        await Company.insert_many([Company(name=n) for n in ["Google","Meta","Amazon","Microsoft","Apple","Netflix","OpenAI","Stripe","Airbnb","Uber","Startup"]])
    
    if await Domain.count() == 0:
        await Domain.insert_many([Domain(name=n) for n in ["Full Stack","Backend","Frontend","Machine Learning","DevOps","Mobile","Data Engineering","System Design"]])
        
    if await DifficultyLevel.count() == 0:
        await DifficultyLevel.insert_many([DifficultyLevel(level=n) for n in ["Easy","Medium","Hard"]])
