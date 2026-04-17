from pydantic import BaseModel
from typing import List, Dict, Optional

class JobMatch(BaseModel):
    job_id: str
    title: str
    company_name: str
    location: str
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    required_skills: List[str] = []
    match_score: Optional[float] = None

class AgentMessage(BaseModel):
    agent: str
    message: str

class EvaluationResponse(BaseModel):
    candidate_skills: List[str]
    job_matches: List[JobMatch]
    agent_debate: List[AgentMessage]
    final_verdict: str
    pii_removed: List[str]
