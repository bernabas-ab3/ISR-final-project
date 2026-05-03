from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from cranfield_ir.preprocessing import Preprocessor


@dataclass
class InvertedIndex:
    """Pure-Python index data needed by TF-IDF, cosine, and BM25 retrieval."""

    postings: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(dict))
    doc_vectors: dict[str, Counter[str]] = field(default_factory=dict)
    doc_lengths: dict[str, int] = field(default_factory=dict)
    doc_titles: dict[str, str] = field(default_factory=dict)
    total_docs: int = 0
    average_doc_length: float = 0.0

    @property
    def vocabulary(self) -> set[str]:
        return set(self.postings)

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, {}))


class Indexer:
    """Build a dictionary-based inverted index from parsed Cranfield documents."""

    def __init__(self, preprocessor: Preprocessor | None = None) -> None:
        self.preprocessor = preprocessor or Preprocessor()

    def build(self, documents: list[dict[str, str]]) -> InvertedIndex:
        index = InvertedIndex()

        for document in documents:
            doc_id = document["doc_id"]
            searchable_text = f"{document.get('title', '')} {document.get('text', '')}"
            term_counts = Counter(self.preprocessor.process(searchable_text))

            index.doc_vectors[doc_id] = term_counts
            index.doc_lengths[doc_id] = sum(term_counts.values())
            index.doc_titles[doc_id] = document.get("title", "")

            for term, tf in term_counts.items():
                index.postings[term][doc_id] = tf

        index.total_docs = len(index.doc_vectors)
        total_length = sum(index.doc_lengths.values())
        index.average_doc_length = total_length / index.total_docs if index.total_docs else 0.0
        return index
