import os
import pickle
import logging
import numpy as np
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

VECTOR_STORE_PATH = "./faiss_store"
JOBS_INDEX_FILE = f"{VECTOR_STORE_PATH}/jobs.faiss"
JOBS_METADATA_FILE = f"{VECTOR_STORE_PATH}/jobs_metadata.pkl"
RESUME_INDEX_FILE = f"{VECTOR_STORE_PATH}/resume.faiss"
RESUME_METADATA_FILE = f"{VECTOR_STORE_PATH}/resume_metadata.pkl"

DIMENSION = 384  # all-MiniLM-L6-v2 output size


class FAISSVectorStore:
    """FAISS-based vector store — no C++ build tools required."""

    def __init__(self, index_file: str, metadata_file: str):
        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
        self.index_file = index_file
        self.metadata_file = metadata_file
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        self._load()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self):
        try:
            import faiss  # lazy import so the rest of the app still loads
            if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
                self.index = faiss.read_index(self.index_file)
                with open(self.metadata_file, "rb") as f:
                    self.metadata = pickle.load(f)
                logger.info(f"Loaded FAISS index ({self.index.ntotal} vectors) from {self.index_file}")
            else:
                self._create_new(faiss)
        except ImportError:
            logger.warning("faiss-cpu not installed — vector search disabled")
            self.index = None
        except Exception as e:
            logger.warning(f"Could not load FAISS index: {e}. Creating new one.")
            try:
                import faiss
                self._create_new(faiss)
            except Exception:
                self.index = None

    def _create_new(self, faiss):
        self.index = faiss.IndexFlatIP(DIMENSION)  # Inner-product (cosine after normalisation)
        self.metadata = []
        logger.info(f"Created new FAISS index at {self.index_file}")

    def _save(self):
        if self.index is None:
            return
        try:
            import faiss
            faiss.write_index(self.index, self.index_file)
            with open(self.metadata_file, "wb") as f:
                pickle.dump(self.metadata, f)
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, embeddings: List[List[float]], metadatas: List[Dict[str, Any]]):
        """Add vectors with associated metadata."""
        if self.index is None or len(embeddings) == 0:
            return

        vectors = np.array(embeddings, dtype=np.float32)
        vectors = self._normalize(vectors)
        self.index.add(vectors)
        self.metadata.extend(metadatas)
        self._save()
        logger.info(f"Added {len(embeddings)} vectors — total: {self.index.ntotal}")

    def search(self, query_embedding: List[float], n_results: int = 10) -> List[Dict[str, Any]]:
        """Return top-n most similar items."""
        if self.index is None or self.index.ntotal == 0:
            return []

        query = np.array([query_embedding], dtype=np.float32)
        query = self._normalize(query)

        k = min(n_results, self.index.ntotal)
        scores, indices = self.index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                item = self.metadata[idx].copy()
                item["score"] = float(score)
                results.append(item)
        return results

    def clear(self):
        """Wipe the index."""
        try:
            import faiss
            self._create_new(faiss)
            self._save()
        except Exception:
            pass


# ------------------------------------------------------------------
# Module-level singletons (shared across the app)
# ------------------------------------------------------------------

_jobs_store: FAISSVectorStore | None = None
_resume_store: FAISSVectorStore | None = None


def get_jobs_store() -> FAISSVectorStore:
    global _jobs_store
    if _jobs_store is None:
        _jobs_store = FAISSVectorStore(JOBS_INDEX_FILE, JOBS_METADATA_FILE)
    return _jobs_store


def get_resume_store() -> FAISSVectorStore:
    global _resume_store
    if _resume_store is None:
        _resume_store = FAISSVectorStore(RESUME_INDEX_FILE, RESUME_METADATA_FILE)
    return _resume_store
