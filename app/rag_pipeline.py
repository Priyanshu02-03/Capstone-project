from sentence_transformers import SentenceTransformer
from app.db.vector_store import get_jobs_store
from app.llm_client import LLMClient
from pathlib import Path
from pypdf import PdfReader
import logging

logger = logging.getLogger(__name__)

class RAGPipeline:
    def __init__(self):
        self.embedder    = None
        self.vector_store = get_jobs_store()
        self.llm_client  = LLMClient()

    def setup(self, pdf_dir: str = "data/"):
        """Load PDFs, chunk them, embed with sentence-transformers, index in FAISS."""
        if self.embedder:
            logger.info("[RAG] Already initialised, skipping setup.")
            return
        logger.info("[RAG] Loading sentence-transformer...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        chunks = self._load_pdf_chunks(pdf_dir)
        if not chunks:
            logger.warning("[RAG] No PDFs found in %s — RAG context will be empty.", pdf_dir)
            return

        logger.info("[RAG] Indexing %d chunks...", len(chunks))
        embeddings = self.embedder.encode(chunks, convert_to_numpy=True)
        self.vector_store.add(embeddings, [{"text": c} for c in chunks])
        logger.info("[RAG] FAISS index ready.")

    def _load_pdf_chunks(self, pdf_dir: str, chunk_size: int = 400) -> list:
        """Read all PDFs in a folder and split into word-based chunks."""
        chunks = []
        for pdf_path in Path(pdf_dir).glob("*.pdf"):
            try:
                reader = PdfReader(str(pdf_path))
                full_text = " ".join(
                    page.extract_text() or "" for page in reader.pages
                )
                words = full_text.split()
                for i in range(0, len(words), chunk_size):
                    chunk = " ".join(words[i : i + chunk_size])
                    if chunk.strip():
                        chunks.append(chunk)
                logger.info("[RAG] Loaded %s", pdf_path.name)
            except Exception as e:
                logger.error("[RAG] Failed to read %s: %s", pdf_path.name, e)
        return chunks

    def search_raw(self, query: str, n_results: int = 3) -> list:
        """Return raw text chunks most similar to the query (used by agents)."""
        if not self.embedder:
            return []
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        hits  = self.vector_store.search(q_emb[0], n_results)
        return [h["metadata"]["text"] for h in hits if h.get("metadata", {}).get("text")]

    def search(self, query: str, n_results: int = 3) -> str:
        """RAG: retrieve context chunks, then ask Groq to answer the question."""
        chunks = self.search_raw(query, n_results)
        if not chunks:
            return "No relevant documents found. Please add PDFs to the data/ folder."
        return self.llm_client.answer_with_context(query, "\n\n".join(chunks))
