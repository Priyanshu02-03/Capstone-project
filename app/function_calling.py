"""
Function Calling — LLM decides which tool to use and calls it automatically.

Tools available to the LLM:
  1. search_jobs(keywords, location)  — Adzuna live job search
  2. analyze_resume(resume_text)      — extract skills from resume text
  3. get_career_advice(question)      — RAG-grounded career tips
  4. query_database(question)         — Text-to-SQL on jobs database
"""

import json
import logging
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
logger = logging.getLogger(__name__)

# ── Tool definitions sent to Groq ─────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search for live job listings by skill keywords and location using the Adzuna API.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {"type": "string", "description": "Skills or job title to search for, e.g. 'Python developer'"},
                    "location": {"type": "string", "description": "Job location, e.g. 'London' or 'remote'"},
                },
                "required": ["keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_resume",
            "description": "Extract technical skills and key information from resume text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "resume_text": {"type": "string", "description": "The full text of the resume to analyse"},
                },
                "required": ["resume_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_career_advice",
            "description": "Get career advice, interview tips, or job market information using the RAG knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The career question to answer"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Query the cached jobs PostgreSQL database using natural language to get statistics and insights.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Natural language question about job data"},
                },
                "required": ["question"],
            },
        },
    },
]


class FunctionCallingAgent:
    def __init__(self, adzuna_client, rag_pipeline, text_to_sql_engine, llm_client, db_session):
        self.adzuna      = adzuna_client
        self.rag         = rag_pipeline
        self.sql_engine  = text_to_sql_engine
        self.llm         = llm_client
        self.db          = db_session
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model       = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    def _run_tool(self, tool_name: str, tool_args: dict) -> str:
        """Execute the tool the LLM chose and return a string result."""
        try:
            if tool_name == "search_jobs":
                keywords = tool_args.get("keywords", "")
                location = tool_args.get("location", "remote")
                skills   = [k.strip() for k in keywords.split(",")]
                jobs     = self.adzuna.search_jobs(skills, self.db, location)[:5]
                if not jobs:
                    return "No jobs found for those keywords."
                lines = [f"- {j['title']} at {j['company_name']} ({j['location']})" for j in jobs]
                return f"Found {len(jobs)} jobs:\n" + "\n".join(lines)

            elif tool_name == "analyze_resume":
                text   = tool_args.get("resume_text", "")
                result = self.llm.extract_job_skills(text)
                return f"Extracted skills: {result}"

            elif tool_name == "get_career_advice":
                question = tool_args.get("question", "")
                return self.rag.search(question)

            elif tool_name == "query_database":
                question = tool_args.get("question", "")
                result   = self.sql_engine.query(question)
                rows     = result.get("results", [])
                sql      = result.get("generated_sql", "")
                if not rows:
                    return f"SQL: {sql}\nNo results found."
                return f"SQL: {sql}\nResults: {json.dumps(rows[:5], default=str)}"

            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            logger.error(f"Tool {tool_name} failed: {e}")
            return f"Tool {tool_name} encountered an error: {e}"

    def chat(self, user_message: str) -> dict:
        """
        Main entry point.
        Returns: { answer, tool_calls: [{name, args, result}] }
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a smart career assistant. You have access to tools for searching jobs, "
                    "analysing resumes, giving career advice, and querying job data. "
                    "Always use the most relevant tool to answer the user's question. "
                    "Be concise and helpful."
                ),
            },
            {"role": "user", "content": user_message},
        ]

        tool_calls_log = []

        # ── Round 1: LLM decides which tool(s) to call ────────────────────────
        response = self.groq_client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=1024,
        )

        msg = response.choices[0].message

        # ── If LLM wants to call tools, execute them ───────────────────────────
        if msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]})

            for tc in msg.tool_calls:
                args   = json.loads(tc.function.arguments)
                result = self._run_tool(tc.function.name, args)
                tool_calls_log.append({"name": tc.function.name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            # ── Round 2: LLM reads tool results and writes final answer ────────
            final = self.groq_client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=1024,
            )
            answer = final.choices[0].message.content
        else:
            # LLM answered directly (no tool needed)
            answer = msg.content

        return {"answer": answer, "tool_calls": tool_calls_log}
