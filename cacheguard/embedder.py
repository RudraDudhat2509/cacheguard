import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Local sentence-transformers wrapper. CPU, no API key."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
