from __future__ import annotations

from collections import Counter, defaultdict
import math

from cranfield_ir.indexer import InvertedIndex
from cranfield_ir.preprocessing import Preprocessor


class Retriever:
    """Rank documents with TF-IDF, BM25, or cosine similarity."""

    def __init__(self, index: InvertedIndex, preprocessor: Preprocessor | None = None) -> None:
        self.index = index
        self.preprocessor = preprocessor or Preprocessor()

    def rank(self, query: str, model: str = "bm25", top_k: int = 100) -> list[tuple[str, float]]:
        query_terms = self.preprocessor.process(query)
        if not query_terms:
            return []

        model = model.lower()
        if model == "tfidf":
            scores = self._tfidf(query_terms)
        elif model == "bm25":
            scores = self._bm25(query_terms)
        elif model == "cosine":
            scores = self._cosine(query_terms)
        else:
            raise ValueError(f"Unsupported retrieval model: {model}")

        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

    def _idf(self, term: str) -> float:
        df = self.index.document_frequency(term)
        return math.log((self.index.total_docs + 1) / (df + 1)) + 1

    def _candidate_documents(self, query_terms: list[str]) -> set[str]:
        candidates: set[str] = set()
        for term in query_terms:
            candidates.update(self.index.postings.get(term, {}))
        return candidates

    def _tfidf(self, query_terms: list[str]) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        query_counts = Counter(query_terms)

        for term, qtf in query_counts.items():
            idf = self._idf(term)
            for doc_id, tf in self.index.postings.get(term, {}).items():
                scores[doc_id] += (1 + math.log(tf)) * idf * qtf
        return scores

    def _bm25(
        self,
        query_terms: list[str],
        k1: float = 1.2,
        b: float = 0.75,
        k3: float = 500,
    ) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        query_counts = Counter(query_terms)
        average_length = self.index.average_doc_length or 1.0

        for term, qtf in query_counts.items():
            df = self.index.document_frequency(term)
            if df == 0:
                continue
            idf = math.log((self.index.total_docs - df + 0.5) / (df + 0.5) + 1)
            query_weight = ((k3 + 1) * qtf) / (k3 + qtf)

            for doc_id, tf in self.index.postings.get(term, {}).items():
                doc_len = self.index.doc_lengths[doc_id]
                denominator = tf + k1 * (1 - b + b * (doc_len / average_length))
                scores[doc_id] += idf * (((k1 + 1) * tf) / denominator) * query_weight
        return scores

    def _cosine(self, query_terms: list[str]) -> dict[str, float]:
        query_counts = Counter(query_terms)
        query_weights = {
            term: (1 + math.log(tf)) * self._idf(term)
            for term, tf in query_counts.items()
        }
        query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
        if query_norm == 0:
            return {}

        scores: dict[str, float] = defaultdict(float)
        doc_norms: dict[str, float] = {}

        for doc_id in self._candidate_documents(query_terms):
            doc_weights = {
                term: (1 + math.log(tf)) * self._idf(term)
                for term, tf in self.index.doc_vectors[doc_id].items()
            }
            doc_norms[doc_id] = math.sqrt(sum(weight * weight for weight in doc_weights.values()))
            for term, query_weight in query_weights.items():
                scores[doc_id] += query_weight * doc_weights.get(term, 0.0)

        return {
            doc_id: score / (query_norm * doc_norms[doc_id])
            for doc_id, score in scores.items()
            if doc_norms.get(doc_id, 0.0) > 0
        }
