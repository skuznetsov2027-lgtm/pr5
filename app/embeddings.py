from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._is_e5 = "e5" in model_name.lower()

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        prepared = [f"passage: {t}" if self._is_e5 else t for t in texts]
        vectors = self._model.encode(
            prepared,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        prepared = f"query: {query}" if self._is_e5 else query
        vector = self._model.encode(
            [prepared],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.astype(np.float32)