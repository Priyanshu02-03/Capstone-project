import re
from typing import Dict, List

try:
    import fitz  # PyMuPDF
    _HAVE_FITZ = True
except ImportError:
    _HAVE_FITZ = False


class BiasStripper:
    """Remove PII from resumes and extract skills."""

    KEYWORDS = [
        # Languages
        'Python','JavaScript','TypeScript','Java','C','C++','C#','Go','Rust',
        'Ruby','PHP','Swift','Kotlin','Scala','R','MATLAB','Perl','Bash','Shell',
        'PowerShell','Groovy',
        # Web / Frameworks
        'FastAPI','Django','Flask','Spring Boot','Spring','Express','React',
        'Angular','Vue','Next.js','Node.js','HTML','CSS','Bootstrap','Tailwind',
        'REST API','REST','GraphQL','gRPC','Microservices','WebSocket','OAuth','JWT',
        # Data / ML / AI
        'Machine Learning','Deep Learning','NLP','LLM','RAG','TensorFlow','PyTorch',
        'Keras','Scikit-learn','Pandas','NumPy','Matplotlib','Seaborn','OpenCV',
        'Hugging Face','LangChain','LangGraph','Transformers','FAISS','Pinecone',
        'Data Science','Data Analysis','Data Engineering','ETL','Spark','Hadoop',
        'Kafka','Airflow','dbt','Power BI','Tableau',
        # Databases
        'PostgreSQL','MySQL','SQLite','SQL','MongoDB','Redis','Elasticsearch',
        'DynamoDB','Cassandra','Oracle','Firebase','Supabase','Neo4j',
        # Cloud / DevOps
        'AWS','Azure','GCP','Docker','Kubernetes','Terraform','Ansible',
        'Jenkins','GitHub Actions','CI/CD','Git','Linux','Nginx','Apache',
        'Serverless','Lambda',
        # General
        'Agile','Scrum','Jira','Figma','System Design','OOP','API','Unit Testing',
    ]

    def __init__(self):
        self.patterns = {
            'email':  r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
            'phone':  r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b',
            'age':    r'\b(?:age)[\s:]*(\d{1,2})\b',
            'gender': r'\b(?:gender|Male|Female|male|female)\b',
        }

    def parse_pdf(self, file_bytes: bytes) -> str:
        """Extract text: tries PyMuPDF first, falls back to pypdf."""
        if _HAVE_FITZ:
            try:
                pdf = fitz.open(stream=file_bytes, filetype="pdf")
                text = "".join(page.get_text() for page in pdf)
                pdf.close()
                if text.strip():
                    return text
            except Exception:
                pass
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(file_bytes))
        return " ".join(page.extract_text() or "" for page in reader.pages)

    def strip_pii(self, text: str) -> Dict:
        """Remove PII and return clean text + skills."""
        clean, removed = text, []
        for pii_type, pattern in self.patterns.items():
            if re.search(pattern, clean, re.IGNORECASE):
                clean = re.sub(pattern, f'[{pii_type.upper()} REDACTED]', clean, flags=re.IGNORECASE)
                removed.append(pii_type)
        return {
            'clean_text': clean.strip(),
            'extracted_skills': self._extract_skills(clean),
            'pii_removed': removed,
        }

    def _extract_skills(self, text: str) -> List[str]:
        t = text.lower()
        found = [kw for kw in self.KEYWORDS if kw.lower() in t]
        return list(dict.fromkeys(found))

    def process_resume(self, file_bytes: bytes, filename: str) -> Dict:
        if not filename.lower().endswith('.pdf'):
            raise ValueError("Only PDF files are supported.")
        raw_text = self.parse_pdf(file_bytes)
        result = self.strip_pii(raw_text)
        result['raw_text'] = raw_text
        if not result['extracted_skills']:
            result['extracted_skills'] = ['Software Development', 'Problem Solving']
        return result
