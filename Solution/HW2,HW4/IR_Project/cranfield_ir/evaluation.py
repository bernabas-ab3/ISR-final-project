from __future__ import annotations

from pathlib import Path


def relevant_documents(qrels: dict[str, dict[str, int]], query_id: str) -> set[str]:
    return {doc_id for doc_id, rel in qrels.get(query_id, {}).items() if rel > 0}


def precision_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    retrieved = ranked_doc_ids[:k]
    if not retrieved:
        return 0.0
    return sum(1 for doc_id in retrieved if doc_id in relevant) / k


def recall(ranked_doc_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    return sum(1 for doc_id in ranked_doc_ids if doc_id in relevant) / len(relevant)


def average_precision(ranked_doc_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def evaluate_run(
    results: dict[str, list[tuple[str, float]]],
    qrels: dict[str, dict[str, int]],
    precision_cutoffs: tuple[int, ...] = (5, 10, 20),
) -> dict[str, object]:
    """Compute per-query Precision@k, recall, AP, and overall MAP."""

    per_query: dict[str, dict[str, float]] = {}
    for query_id, ranking in results.items():
        ranked_doc_ids = [doc_id for doc_id, _score in ranking]
        relevant = relevant_documents(qrels, query_id)
        metrics = {
            f"precision@{k}": precision_at_k(ranked_doc_ids, relevant, k)
            for k in precision_cutoffs
        }
        metrics["recall"] = recall(ranked_doc_ids, relevant)
        metrics["average_precision"] = average_precision(ranked_doc_ids, relevant)
        per_query[query_id] = metrics

    map_score = (
        sum(metrics["average_precision"] for metrics in per_query.values()) / len(per_query)
        if per_query
        else 0.0
    )
    return {"map": map_score, "per_query": per_query}


def write_metrics(metrics: dict[str, object], path: Path) -> None:
    """Save evaluation metrics in a readable tab-separated report."""

    per_query = metrics["per_query"]
    assert isinstance(per_query, dict)
    path.parent.mkdir(parents=True, exist_ok=True)

    cutoffs = []
    if per_query:
        cutoffs = [key for key in next(iter(per_query.values())) if key.startswith("precision@")]

    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"MAP\t{metrics['map']:.6f}\n")
        header = ["query_id", *cutoffs, "recall", "average_precision"]
        handle.write("\t".join(header) + "\n")
        for query_id in sorted(per_query, key=lambda value: int(value) if value.isdigit() else value):
            row = per_query[query_id]
            values = [
                query_id,
                *(f"{row[key]:.6f}" for key in cutoffs),
                f"{row['recall']:.6f}",
                f"{row['average_precision']:.6f}",
            ]
            handle.write("\t".join(values) + "\n")
