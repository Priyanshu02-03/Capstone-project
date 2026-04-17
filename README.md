# Smart Career Navigator 🚀

AI-powered resume evaluation system using RAG, LangGraph multi-agent debate, and real-time job matching.

## Features

✅ **PII Removal** - Strips name, age, gender, email to prevent AI bias  
✅ **Job Matching** - Searches Adzuna API for real job listings  
✅ **RAG Pipeline** - Critiques resumes using Resume_Standards.pdf with citations  
✅ **3-Agent System** - API_Analyst, Candidate_Advocate, Hiring_Manager debate candidate fit  
✅ **pgvector Caching** - Stores job embeddings for semantic search  
✅ **100% Free** - Uses Groq (free LLM) + Adzuna (unlimited API)

## Architecture

```
Resume Upload → PII Stripping → Skill Extraction
                                     ↓
                    ┌────────────────────────────────┐
                    │   LangGraph Multi-Agent System │
                    ├────────────────────────────────┤
                    │ 1. API_Analyst (Job Search)    │
                    │ 2. Candidate_Advocate (Pro)    │
                    │ 3. Hiring_Manager (Con + RAG)  │
                    └────────────────────────────────┘
                                     ↓
        Final Verdict + Job Matches + Agent Debate Transcript
```

## Technology Stack

- **Backend:** FastAPI
- **Database:** PostgreSQL 16 + pgvector
- **LLM:** Groq (llama-3.3-70b-versatile)
- **Job API:** Adzuna (unlimited free tier)
- **RAG:** LlamaIndex + pgvector
- **Agents:** LangGraph
- **Deployment:** Docker Compose

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Groq API key (free from https://console.groq.com/keys)
- Adzuna credentials (free from https://developer.adzuna.com/signup)

### 1. Clone & Setup

```bash
cd smart-career-navigator
```

### 2. Add Resume Standards PDF

Place `Resume_Standards.pdf` in the `data/` folder:
```
data/
└── Resume_Standards.pdf  # Your resume best practices document
```

### 3. Run with Docker

```bash
docker-compose up --build
```

API will be available at: **http://localhost:8000**

## API Usage

### Evaluate Resume

```bash
curl -X POST http://localhost:8000/evaluate-resume \
  -F "file=@resume.pdf"
```

**Response:**
```json
{
  "candidate_skills": ["Python", "FastAPI", "Docker", "PostgreSQL"],
  "job_matches": [
    {
      "job_id": "12345",
      "title": "Senior Python Developer",
      "company_name": "TechCorp",
      "location": "San Francisco, CA",
      "salary_min": 120000,
      "salary_max": 180000,
      "required_skills": ["Python", "FastAPI", "AWS"]
    }
  ],
  "agent_debate": [
    {
      "agent": "API_Analyst",
      "message": "Found 5 matches. Top: 'Senior Python Developer' at TechCorp..."
    },
    {
      "agent": "Candidate_Advocate",
      "message": "STRONG FIT for this role. Candidate has matching skills..."
    },
    {
      "agent": "Hiring_Manager",
      "message": "Concerns: [Source: Resume_Standards.pdf, Page: 3] Resume should include quantifiable metrics..."
    }
  ],
  "final_verdict": "MODERATE FIT - Add quantifiable metrics to resume.",
  "pii_removed": ["email", "phone"]
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

## Local Development (Without Docker)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start PostgreSQL

```bash
docker run -d \
  -e POSTGRES_USER=career_nav \
  -e POSTGRES_PASSWORD=secure_password \
  -e POSTGRES_DB=career_navigator \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

### 3. Initialize Database

```bash
psql -h localhost -U career_nav -d career_navigator -f app/db/init_db.sql
```

### 4. Run FastAPI

```bash
uvicorn app.main:app --reload
```

## Environment Variables

Edit `.env`:

```bash
# LLM
GROQ_API_KEY=gsk_your_key_here

# Job Search
ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_app_key

# Database
DATABASE_URL=postgresql://career_nav:secure_password@postgres:5432/career_navigator
```

## Project Structure

```
smart-career-navigator/
├── app/
│   ├── main.py              # FastAPI app
│   ├── bias_stripper.py     # PII removal
│   ├── adzuna_client.py     # Job search API
│   ├── rag_pipeline.py      # LlamaIndex RAG
│   ├── agents.py            # LangGraph 3-agent system
│   ├── schemas.py           # Pydantic models
│   └── db/
│       ├── database.py      # SQLAlchemy setup
│       ├── models.py        # ORM models
│       └── init_db.sql      # Database schema
├── data/
│   └── Resume_Standards.pdf # RAG knowledge base
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

## The 7 Pillars

1. **Bias Mitigation** - Regex-based PII stripping before AI evaluation
2. **Text-to-API** - Groq LLM converts skills → Adzuna search queries
3. **RAG Pipeline** - LlamaIndex + pgvector with citation enforcement
4. **Multi-Agent System** - LangGraph orchestrates 3 agents with debate termination
5. **Tool Calling** - Agents autonomously invoke job search and RAG functions
6. **FastAPI** - Production-ready REST API with file upload handling
7. **Docker Deployment** - Full-stack containerization with PostgreSQL + pgvector

## Troubleshooting

**Issue:** RAG not working  
**Fix:** Ensure `Resume_Standards.pdf` exists in `data/` folder

**Issue:** No jobs found  
**Fix:** Check Adzuna API credentials in `.env`

**Issue:** Database connection error  
**Fix:** Wait for PostgreSQL healthcheck (10-15 seconds after `docker-compose up`)

## License

MIT

## Author

Built for Capstone Project - Integrating Gen AI Skills (Weeks 0-7)
