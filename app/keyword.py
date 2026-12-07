from __future__ import annotations

import math
import re
from collections import Counter

from app.documents import Chunk
from app.index import SearchHit, matches_filters

TOKEN_PATTERN = re.compile(r"[a-zA-Zа-яА-ЯіІїЇєЄґҐ0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_PATTERN.findall(text) if len(t) > 1]


class KeywordSearcher:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_freqs: Counter[str] = Counter()
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []

        for chunk in chunks:
            full_text = f"{chunk.title} {chunk.metadata.get('product', '')} {chunk.text}"
            tokens = tokenize(full_text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for token in tf.keys():
                self._doc_freqs[token] += 1

        self._num_docs = len(chunks)
        self._avg_dl = (
            sum(self._doc_lengths) / self._num_docs if self._num_docs > 0 else 0.0
        )

    def _idf(self, term: str) -> float:
        df = self._doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self._num_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, str | None] | None = None,
    ) -> list[SearchHit]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        active_filters = filters or {}
        scored_docs: list[tuple[float, int]] = []

        for idx, chunk in enumerate(self.chunks):
            if not matches_filters(chunk.metadata, active_filters):
                continue

            tf_map = self._doc_term_freqs[idx]
            dl = self._doc_lengths[idx]
            score = 0.0

            for term in query_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf(term)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / (self._avg_dl or 1.0)))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scored_docs.append((score, idx))

        scored_docs.sort(key=lambda x: x[0], reverse=True)

        results: list[SearchHit] = []
        for score, idx in scored_docs[:top_k]:
            chunk = self.chunks[idx]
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
        return results