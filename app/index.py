from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.documents import Chunk
from app.embeddings import EmbeddingModel


@dataclass
class SearchHit:
    chunk_id: str
    score: float
    title: str
    source: str
    text: str
    metadata: dict[str, Any]


def matches_filters(metadata: dict[str, Any], filters: dict[str, str | None]) -> bool:
    for key, expected in filters.items():
        if not expected:
            continue
        actual = str(metadata.get(key, "")).strip().lower()
        if actual != expected.strip().lower():
            return False
    return True


class VectorIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        model_name: str,
    ) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.model_name = model_name
        self._embedder: EmbeddingModel | None = None

    def _get_embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = EmbeddingModel(self.model_name)
        return self._embedder

    @classmethod
    def build(cls, chunks: list[Chunk], model_name: str) -> "VectorIndex":
        embedder = EmbeddingModel(model_name)
        # Додаємо заголовок та товар у контекст ембедінгу для кращого розрізнення схожих інструкцій
        texts_for_embedding = [
            f"{c.title} ({c.metadata.get('product', '')}): {c.text}" for c in chunks
        ]
        vectors = embedder.encode_documents(texts_for_embedding)
        instance = cls(chunks=chunks, vectors=vectors, model_name=model_name)
        instance._embedder = embedder
        return instance

    def save(self, index_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = index_path.with_suffix(".json")

        np.savez_compressed(index_path, vectors=self.vectors)
        payload = {
            "model_name": self.model_name,
            "chunks": [asdict(c) for c in self.chunks],
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_path: Path) -> "VectorIndex":
        meta_path = index_path.with_suffix(".json")
        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Файли індексу не знайдено ({index_path} / {meta_path})."
            )

        with np.load(index_path) as data:
            vectors = data["vectors"].astype(np.float32)

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in payload["chunks"]]
        return cls(
            chunks=chunks,
            vectors=vectors,
            model_name=payload["model_name"],
        )

    def get_filter_options(self) -> dict[str, list[str]]:
        fields = ("category", "product", "audience", "status")
        options: dict[str, set[str]] = {f: set() for f in fields}
        for chunk in self.chunks:
            for f in fields:
                val = chunk.metadata.get(f)
                if val:
                    options[f].add(str(val))
        return {k: sorted(v) for k, v in options.items()}

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
        filters: dict[str, str | None] | None = None,
    ) -> list[SearchHit]:
        if not query.strip() or not self.chunks:
            return []

        active_filters = filters or {}
        query_vec = self._get_embedder().encode_query(query)

        # Косинусна схожість для L2-нормалізованих векторів = скалярний добуток
        scores = self.vectors @ query_vec

        ranked_indices = np.argsort(scores)[::-1]
        results: list[SearchHit] = []

        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break

            chunk = self.chunks[int(idx)]
            if not matches_filters(chunk.metadata, active_filters):
                continue

            results.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    score=round(score, 4),
                    title=chunk.title,
                    source=chunk.source,
                    text=chunk.text,
                    metadata=chunk.metadata,
                )
            )
            if len(results) >= top_k:
                break

        return results