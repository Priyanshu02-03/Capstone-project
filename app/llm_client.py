from groq import Groq
from dotenv import load_dotenv
import os, logging

load_dotenv()
logger = logging.getLogger(__name__)

class LLMClient:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set in .env")
        self.client    = Groq(api_key=api_key)
        self.model     = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.temp      = float(os.getenv("LLM_TEMPERATURE", "0.7"))

    def chat(self, messages: list, temperature: float = None, max_tokens: int = 1024) -> str:
        """Core method — sends messages to Groq and returns the reply text."""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature if temperature is not None else self.temp,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.error(f"Groq API error: {e}")
            raise

    def generate_resume_feedback(self, resume_text: str, job_description: str = "") -> str:
        """Structured feedback on a resume (strengths, gaps, ATS tips, score/10)."""
        jd_section = f"\n\nTarget Job:\n{job_description}" if job_description else ""
        prompt = f"""Analyse this resume and give structured feedback.
Resume:
{resume_text}{jd_section}

Respond with these 5 sections:
1. STRENGTHS
2. GAPS & WEAKNESSES
3. ATS OPTIMIZATION TIPS
4. IMPROVEMENT SUGGESTIONS
5. OVERALL SCORE (X/10)"""
        return self.chat([{"role": "user", "content": prompt}], max_tokens=1500)

    def answer_with_context(self, question: str, context: str) -> str:
        """Answer a question using RAG-retrieved context chunks."""
        return self.chat([
            {"role": "system", "content": "Answer using only the provided context. Be concise."},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ])

    def generate_final_verdict(self, candidate_skills: list, jobs: list,
                               conversation_history: list) -> str:
        """Summarise the agent debate into a hiring verdict (<150 words)."""
        debate = "\n".join(f"{m['agent']}: {m['message']}" for m in conversation_history[-4:])
        return self.chat([
            {"role": "system", "content": "You are a senior hiring director. Be direct and concise."},
            {"role": "user", "content":
             f"Candidate skills: {', '.join(candidate_skills)}\n"
             f"Jobs found: {len(jobs)}\n\nAgent debate:\n{debate}\n\n"
             f"Give a final hiring verdict in under 150 words."},
        ], temperature=0.3, max_tokens=200)

    def extract_job_skills(self, job_description: str) -> str:
        """Return comma-separated skills extracted from a job description."""
        return self.chat([
            {"role": "user", "content":
             f"Extract the key technical skills from this job description as a comma-separated list.\n\n{job_description}"},
        ], max_tokens=200)

    def text_to_sql(self, question: str, schema: str) -> str:
        """Convert a natural-language question into a PostgreSQL SELECT statement."""
        return self.chat([
            {"role": "system", "content":
             "Convert natural language to PostgreSQL SQL. Return ONLY the SQL query, no markdown, no explanation."},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {question}"},
        ], temperature=0.1, max_tokens=300)
