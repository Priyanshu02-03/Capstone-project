from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session
from dotenv import load_dotenv
from typing import List, Optional, Any, Dict
import os

from app.db.database import get_db, engine, Base
from app.bias_stripper import BiasStripper
from app.adzuna_client import AdzunaClient
from app.rag_pipeline import RAGPipeline
from app.agents import MultiAgentSystem
from app.llm_client import LLMClient
from app.text_to_sql import TextToSQL
from app.schemas import EvaluationResponse, JobMatch, AgentMessage
from app.function_calling import FunctionCallingAgent

load_dotenv()
Base.metadata.create_all(bind=engine)

# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Career Navigator",
    description="AI-powered career platform: RAG + LangGraph agents + Groq LLM + Text-to-SQL",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

# ── Singletons — created once at startup, shared across all requests ─────────
bias_stripper    = BiasStripper()
adzuna_client    = AdzunaClient()
rag_pipeline     = RAGPipeline()
llm_client       = LLMClient()
text_to_sql_engine = TextToSQL()

@app.on_event("startup")
async def startup_event():
    print("[START] Smart Career Navigator starting...")
    rag_pipeline.setup()
    print("[OK] Ready")

# ── Request / Response models ────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str
    context: Optional[str] = None

class ChatResponse(BaseModel):
    question: str
    answer: str

class SQLQueryRequest(BaseModel):
    question: str

class SQLQueryResponse(BaseModel):
    question: str
    generated_sql: str
    results: List[Dict[str, Any]]
    row_count: int
    error: Optional[str] = None

class SQLInsightRequest(BaseModel):
    question: str

class SQLInsightResponse(BaseModel):
    question: str
    insight: str

class JobSearchRequest(BaseModel):
    skills: List[str]
    location: Optional[str] = "remote"

class ResumeFeedbackRequest(BaseModel):
    resume_text: str
    job_description: Optional[str] = ""

class ResumeFeedbackResponse(BaseModel):
    feedback: str

# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"message": "Smart Career Navigator API v2", "docs": "/docs"}


@app.post("/evaluate-resume", response_model=EvaluationResponse)
async def evaluate_resume(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Full pipeline:
    1. BiasStripper  — reads PDF, removes PII, extracts skills
    2. AdzunaClient  — searches live jobs (cached in PostgreSQL + FAISS)
    3. MultiAgentSystem — 3-agent LangGraph debate (Analyst, Advocate, Manager)
    4. LLMClient     — Groq generates final hiring verdict
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    try:
        resume_data      = bias_stripper.process_resume(await file.read(), file.filename)
        candidate_skills = resume_data["extracted_skills"]
        pii_removed      = resume_data["pii_removed"]

        result = MultiAgentSystem(adzuna_client, rag_pipeline, db).run(candidate_skills)

        return EvaluationResponse(
            candidate_skills=candidate_skills,
            job_matches=[
                JobMatch(
                    job_id=j["job_id"], title=j["title"],
                    company_name=j["company_name"], location=j["location"],
                    salary_min=j.get("salary_min"), salary_max=j.get("salary_max"),
                    required_skills=j.get("required_skills", []),
                ) for j in result["job_matches"]
            ],
            agent_debate=[
                AgentMessage(agent=m["agent"], message=m["message"])
                for m in result["conversation_history"]
            ],
            final_verdict=result["final_verdict"],
            pii_removed=pii_removed,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Processing error: {e}")


@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_rag(body: ChatRequest):
    """RAG: retrieve context from FAISS, answer with Groq LLM."""
    try:
        answer = (llm_client.answer_with_context(body.question, body.context)
                  if body.context else rag_pipeline.search(body.question))
        return ChatResponse(question=body.question, answer=answer)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/sql/query", response_model=SQLQueryResponse)
async def sql_query(body: SQLQueryRequest):
    """Text-to-SQL: natural language -> SQL -> execute -> return rows."""
    try:
        return SQLQueryResponse(**text_to_sql_engine.query(body.question))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/sql/insights", response_model=SQLInsightResponse)
async def sql_insights(body: SQLInsightRequest):
    """Text-to-SQL + LLM interpretation of results."""
    try:
        return SQLInsightResponse(
            question=body.question,
            insight=text_to_sql_engine.get_job_insights(body.question)
        )
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/jobs/search")
async def search_jobs(body: JobSearchRequest, db: Session = Depends(get_db)):
    """Search Adzuna jobs by skills (PostgreSQL + FAISS cache)."""
    try:
        jobs = adzuna_client.search_jobs(body.skills, db, body.location)
        return {"skills": body.skills, "jobs_found": len(jobs), "jobs": jobs[:20]}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/resume/feedback", response_model=ResumeFeedbackResponse)
async def resume_feedback(body: ResumeFeedbackRequest):
    """Groq LLM feedback: strengths, gaps, ATS tips, score out of 10."""
    if not body.resume_text.strip():
        raise HTTPException(400, "resume_text cannot be empty.")
    try:
        return ResumeFeedbackResponse(
            feedback=llm_client.generate_resume_feedback(body.resume_text, body.job_description or "")
        )
    except Exception as e:
        raise HTTPException(500, str(e))


class FunctionCallRequest(BaseModel):
    message: str

@app.post("/api/function-call")
async def function_call(body: FunctionCallRequest, db: Session = Depends(get_db)):
    """LLM decides which tool to call (search_jobs, analyze_resume, get_career_advice, query_database)."""
    if not body.message.strip():
        raise HTTPException(400, "message cannot be empty.")
    try:
        agent = FunctionCallingAgent(adzuna_client, rag_pipeline, text_to_sql_engine, llm_client, db)
        return agent.chat(body.message)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "rag_enabled": rag_pipeline.embedder is not None,
        "llm_ready": llm_client is not None,
        "text_to_sql_ready": text_to_sql_engine is not None,
    }
