from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv
import os

from app.llm_client import LLMClient

load_dotenv()

# ── State shared across all agent nodes ─────────────────────────────────────
class AgentState(TypedDict):
    candidate_skills:    List[str]
    job_matches:         List[Dict[str, Any]]
    conversation_history: List[Dict[str, str]]
    final_verdict:       str
    round_count:         int

# ── Multi-agent system ───────────────────────────────────────────────────────
class MultiAgentSystem:
    def __init__(self, adzuna_client, rag_pipeline, db_session):
        self.adzuna      = adzuna_client
        self.rag         = rag_pipeline
        self.db          = db_session
        self.llm         = LLMClient()
        self.max_rounds  = int(os.getenv("MAX_AGENT_ROUNDS", "1"))
        self.workflow    = self._build_workflow()

    def _chat(self, system: str, user: str) -> str:
        return self.llm.chat([
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ], max_tokens=300)

    # ── Node 1: API Analyst — fetches live job data ──────────────────────────
    def _api_analyst(self, state: AgentState) -> dict:
        jobs = self.adzuna.search_jobs(state["candidate_skills"], self.db)[:5]
        titles = [j["title"] for j in jobs]
        message = (f"Found {len(jobs)} relevant jobs: {', '.join(titles[:3])}"
                   if jobs else "No jobs found on Adzuna for these skills.")
        return {
            "job_matches":          jobs,
            "conversation_history": state["conversation_history"] + [
                {"agent": "API Analyst", "message": message}
            ],
            "round_count": state["round_count"] + 1,
        }

    # ── Node 2: Candidate Advocate — argues for the candidate ───────────────
    def _candidate_advocate(self, state: AgentState) -> dict:
        skills_str = ", ".join(state["candidate_skills"])
        jobs_str   = ", ".join(j["title"] for j in state["job_matches"][:3])
        message = self._chat(
            "You are an enthusiastic career coach advocating for the candidate. Be positive and concise (2-3 sentences).",
            f"Skills: {skills_str}\nMatched jobs: {jobs_str}\nMake the case for hiring this candidate.",
        )
        return {
            "conversation_history": state["conversation_history"] + [
                {"agent": "Candidate Advocate", "message": message}
            ]
        }

    # ── Node 3: Hiring Manager — raises realistic concerns ──────────────────
    def _hiring_manager(self, state: AgentState) -> dict:
        context = "\n".join(self.rag.search_raw(", ".join(state["candidate_skills"][:3])))
        advocate_msg = next(
            (m["message"] for m in reversed(state["conversation_history"])
             if m["agent"] == "Candidate Advocate"), ""
        )
        message = self._chat(
            "You are a critical hiring manager. Raise concerns about skill gaps. Be concise (2-3 sentences).",
            f"Advocate said: {advocate_msg}\nRAG context: {context[:300]}\nWhat are your concerns?",
        )
        return {
            "conversation_history": state["conversation_history"] + [
                {"agent": "Hiring Manager", "message": message}
            ]
        }

    # ── Node 4: Verdict — summarises the debate ──────────────────────────────
    def _verdict_node(self, state: AgentState) -> dict:
        verdict = self.llm.generate_final_verdict(
            state["candidate_skills"],
            state["job_matches"],
            state["conversation_history"],
        )
        return {"final_verdict": verdict}

    # ── Routing — end after max_rounds debate cycles ─────────────────────────
    def _should_continue(self, state: AgentState) -> str:
        return "end" if state["round_count"] >= self.max_rounds else "continue"

    # ── Build the LangGraph workflow ─────────────────────────────────────────
    def _build_workflow(self):
        graph = StateGraph(AgentState)
        graph.add_node("api_analyst",       self._api_analyst)
        graph.add_node("candidate_advocate", self._candidate_advocate)
        graph.add_node("hiring_manager",    self._hiring_manager)
        graph.add_node("verdict_node",      self._verdict_node)

        graph.set_entry_point("api_analyst")
        graph.add_edge("api_analyst",        "candidate_advocate")
        graph.add_conditional_edges(
            "candidate_advocate",
            self._should_continue,
            {"continue": "hiring_manager", "end": "verdict_node"},
        )
        graph.add_edge("hiring_manager",   "candidate_advocate")
        graph.add_edge("verdict_node",     END)
        return graph.compile()

    def run(self, candidate_skills: List[str]) -> AgentState:
        return self.workflow.invoke(AgentState(
            candidate_skills=candidate_skills,
            job_matches=[],
            conversation_history=[],
            final_verdict="",
            round_count=0,
        ))
