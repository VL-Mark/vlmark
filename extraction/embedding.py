from typing import List, Optional

model_name = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingFallback:
    def __init__(self, model_name: str = model_name):
        self.model_name = model_name
        self.model = None

    def ensure_loaded(self) -> None:
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for the embedding fallback. "
                )

    def encode(self, texts: List[str]):
        self.ensure_loaded()
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def is_match(self, candidate: str, ground_truth: str, threshold: float) -> bool:
        import numpy as np
        embs = self.encode([candidate, ground_truth])
        a, b = embs[0], embs[1]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return False
        sim = float(np.dot(a, b) / denom)
        return sim >= threshold


fallback: Optional[EmbeddingFallback] = None


def get_fallback() -> EmbeddingFallback:
    global fallback
    if fallback is None:
        fallback = EmbeddingFallback()
    return fallback
