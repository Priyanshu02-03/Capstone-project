import os
import requests
import logging
from typing import List, Dict
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer
from app.db.models import CachedJob
from app.db.vector_store import get_jobs_store

logger = logging.getLogger(__name__)

class AdzunaClient:
    """Adzuna API integration with FAISS for semantic search"""
    
    def __init__(self):
        self.app_id = os.getenv("ADZUNA_APP_ID")
        self.app_key = os.getenv("ADZUNA_APP_KEY")
        self.base_url = "https://api.adzuna.com/v1/api/jobs/us/search/1"
        
        # Load embedding model
        try:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Embedding model loaded")
        except Exception as e:
            logger.warning(f"Could not load embedding model: {e}")
            self.embedder = None
        
        # FAISS vector store
        self.vector_store = get_jobs_store()
    
    def search_jobs(self, skills: List[str], db: Session, location: str = "United States") -> List[Dict]:
        """Search jobs via Adzuna API and cache in PostgreSQL"""
        
        # Check cache first (jobs from last 7 days)
        cached = self._get_cached_jobs(skills, db)
        if len(cached) >= 3:
            return cached[:10]
        
        # Call Adzuna API
        query = " ".join(skills[:5])
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": 10,
            "what": query,
            "where": location
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=15)
            response.raise_for_status()
            jobs = response.json().get("results", [])
            
            # Cache jobs
            self._cache_jobs(jobs, db)
            
            return self._format_jobs(jobs)
        except Exception as e:
            print(f"Adzuna API error: {e}")
            return cached[:10]
    
    def _get_cached_jobs(self, skills: List[str], db: Session) -> List[Dict]:
        """Retrieve jobs from cache"""
        cutoff = datetime.now() - timedelta(days=7)
        cached = db.query(CachedJob).filter(CachedJob.cached_at > cutoff).limit(10).all()
        
        return [self._job_to_dict(job) for job in cached]
    
    def _get_embedding(self, text: str) -> List:
        """Generate embedding for a text string."""
        if self.embedder is None or not text:
            return [0.0] * 384
        try:
            return self.embedder.encode(text).tolist()
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return [0.0] * 384

    def _cache_jobs(self, jobs: List[Dict], db: Session):
        """Store jobs in PostgreSQL and embeddings in FAISS"""
        new_embeddings = []
        new_metadatas = []
        
        for job in jobs:
            job_id = str(job.get('id', ''))
            if not job_id:
                continue
            
            # Check if exists in PostgreSQL
            exists = db.query(CachedJob).filter(CachedJob.job_id == job_id).first()
            if exists:
                continue
            
            # Store in PostgreSQL
            desc = job.get('description', '')
            cached_job = CachedJob(
                job_id=job_id,
                title=job.get('title', ''),
                company_name=job.get('company', {}).get('display_name', ''),
                description=desc,
                required_skills=[],  # Will be extracted by LLM
                salary_min=job.get('salary_min'),
                salary_max=job.get('salary_max'),
                location=job.get('location', {}).get('display_name', ''),
                job_url=job.get('redirect_url', '')
            )
            db.add(cached_job)
            
            # Prepare for FAISS
            if desc:
                embedding = self._get_embedding(desc)
                new_embeddings.append(embedding)
                new_metadatas.append({
                    'job_id': job_id,
                    'title': job.get('title', ''),
                    'company_name': job.get('company', {}).get('display_name', ''),
                    'location': job.get('location', {}).get('display_name', ''),
                    'description': desc,
                    'salary_min': job.get('salary_min') or 0,
                    'salary_max': job.get('salary_max') or 0,
                    'job_url': job.get('redirect_url', ''),
                    'required_skills': []
                })
        
        db.commit()
        
        # Store embeddings in FAISS
        if new_embeddings:
            try:
                self.vector_store.add(new_embeddings, new_metadatas)
            except Exception as e:
                logger.error(f"FAISS storage error: {e}")
    
    def _format_jobs(self, jobs: List[Dict]) -> List[Dict]:
        """Format Adzuna response"""
        formatted = []
        for job in jobs:
            formatted.append({
                'job_id': str(job.get('id', '')),
                'title': job.get('title', ''),
                'company_name': job.get('company', {}).get('display_name', ''),
                'description': job.get('description', ''),
                'salary_min': job.get('salary_min'),
                'salary_max': job.get('salary_max'),
                'location': job.get('location', {}).get('display_name', ''),
                'job_url': job.get('redirect_url', ''),
                'required_skills': []
            })
        return formatted
    
    def _job_to_dict(self, job: CachedJob) -> Dict:
        """Convert ORM model to dict"""
        return {
            'job_id': job.job_id,
            'title': job.title,
            'company_name': job.company_name,
            'description': job.description,
            'salary_min': job.salary_min,
            'salary_max': job.salary_max,
            'location': job.location,
            'job_url': job.job_url,
            'required_skills': job.required_skills or []
        }
