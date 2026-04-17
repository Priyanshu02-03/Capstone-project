"""
text_to_sql.py
==============
Converts natural-language questions into PostgreSQL SELECT queries using
the Groq LLM, executes them safely against the local database, and returns
both the generated SQL and the result rows.

Only SELECT statements are allowed.
"""

import logging
import sqlalchemy
from typing import Any, Dict, List

from app.llm_client import LLMClient
from app.db.database import SessionLocal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Database schema description fed into the LLM prompt
# ---------------------------------------------------------------------------
DB_SCHEMA = """
Table: cached_jobs
Columns:
  - job_id        VARCHAR PRIMARY KEY  (unique job identifier from Adzuna)
  - title         VARCHAR              (job title, e.g. "Python Developer")
  - company_name  VARCHAR              (hiring company name)
  - location      VARCHAR              (city/country)
  - description   TEXT                 (full job description)
  - salary_min    FLOAT                (minimum salary in GBP, may be NULL)
  - salary_max    FLOAT                (maximum salary in GBP, may be NULL)
  - job_url       VARCHAR              (link to the original job posting)
  - required_skills TEXT               (comma-separated list of skills)
  - created_at    TIMESTAMP            (when the record was cached)

Example questions:
  "How many jobs are available in London?"
  "Show me Python jobs with salary over 50000"
  "What are the top 5 most recent job postings?"
  "Which companies are hiring for machine learning roles?"
"""

# Maximum rows returned per query to avoid flooding the UI
MAX_ROWS = 50


class TextToSQL:
    """Converts natural language → SQL → executes → returns results."""

    def __init__(self):
        self.llm = LLMClient()
        logger.info("TextToSQL engine ready")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(self, natural_language: str) -> Dict[str, Any]:
        """
        Parameters
        ----------
        natural_language : str
            A question such as "How many Python jobs are in London?"

        Returns
        -------
        dict with keys:
            question      – original question
            generated_sql – the SQL produced by the LLM
            results       – list of row dicts
            row_count     – number of rows returned
            error         – None on success, error message on failure
        """
        result: Dict[str, Any] = {
            "question": natural_language,
            "generated_sql": "",
            "results": [],
            "row_count": 0,
            "error": None,
        }

        try:
            # 1) Generate SQL via Groq
            sql = self.llm.text_to_sql(natural_language, DB_SCHEMA)
            sql = self._clean_sql(sql)
            result["generated_sql"] = sql

            # 2) Safety: only allow SELECT
            if not self._is_safe(sql):
                result["error"] = "Only SELECT queries are permitted."
                return result

            # 3) Execute
            rows = self._execute(sql)
            result["results"] = rows
            result["row_count"] = len(rows)

        except Exception as exc:
            logger.exception("TextToSQL.query failed")
            result["error"] = str(exc)

        return result

    def get_job_insights(self, question: str) -> str:
        """
        Run a Text-to-SQL query and then ask the LLM to interpret the results
        as a human-readable insight.
        """
        query_result = self.query(question)

        if query_result["error"]:
            return f"Could not answer that question: {query_result['error']}"

        if not query_result["results"]:
            return "No data found for that question."

        # Summarise results for the LLM (keep it short)
        rows_preview = query_result["results"][:10]
        preview_text = "\n".join(str(r) for r in rows_preview)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a data analyst specialising in job-market trends. "
                    "Summarise database query results in plain, friendly English."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"SQL used:\n{query_result['generated_sql']}\n\n"
                    f"Results ({query_result['row_count']} rows):\n{preview_text}\n\n"
                    "Provide a 2-3 sentence insight."
                ),
            },
        ]
        return self.llm.chat(messages, temperature=0.5, max_tokens=250)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_sql(raw: str) -> str:
        """Strip markdown fences and extra whitespace."""
        cleaned = raw.strip()
        # Remove ```sql ... ``` or ``` ... ```
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            lines = [l for l in lines if not l.strip().startswith("```")]
            cleaned = " ".join(lines)
        # Collapse whitespace
        cleaned = " ".join(cleaned.split())
        return cleaned

    @staticmethod
    def _is_safe(sql: str) -> bool:
        """Allow only SELECT statements; reject anything that mutates the DB."""
        upper = sql.upper().strip()
        if not upper.startswith("SELECT"):
            return False
        blocked = ("DROP", "DELETE", "INSERT", "UPDATE", "TRUNCATE", "ALTER", "CREATE")
        return not any(kw in upper for kw in blocked)

    @staticmethod
    def _execute(sql: str) -> List[Dict[str, Any]]:
        """Run the SQL and return a list of dicts, max MAX_ROWS rows."""
        db = SessionLocal()
        try:
            res = db.execute(sqlalchemy.text(sql))
            cols = list(res.keys())
            rows = []
            for i, row in enumerate(res.fetchall()):
                if i >= MAX_ROWS:
                    break
                rows.append(dict(zip(cols, row)))
            return rows
        finally:
            db.close()
