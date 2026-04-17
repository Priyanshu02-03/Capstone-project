-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Cached jobs from Adzuna API
CREATE TABLE cached_jobs (
    job_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    company_name TEXT,
    description TEXT,
    required_skills TEXT[],
    salary_min INTEGER,
    salary_max INTEGER,
    location TEXT,
    job_url TEXT,
    embedding vector(384),
    cached_at TIMESTAMP DEFAULT NOW()
);

-- Index for vector similarity search
CREATE INDEX ON cached_jobs USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
