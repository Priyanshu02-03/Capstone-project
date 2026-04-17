from sqlalchemy import Column, Text, Integer, TIMESTAMP, ARRAY
from sqlalchemy.sql import func
from app.db.database import Base

class CachedJob(Base):
    __tablename__ = "cached_jobs"
    
    job_id = Column(Text, primary_key=True)
    title = Column(Text, nullable=False)
    company_name = Column(Text)
    description = Column(Text)
    required_skills = Column(ARRAY(Text))
    salary_min = Column(Integer)
    salary_max = Column(Integer)
    location = Column(Text)
    job_url = Column(Text)
    cached_at = Column(TIMESTAMP, server_default=func.now())
    # Note: Embeddings now stored in ChromaDB instead of PostgreSQL
