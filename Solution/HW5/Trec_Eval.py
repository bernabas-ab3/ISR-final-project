from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path


K_VALUES = [5, 10, 20, 50, 100]


def retrieve_query_results(rank_list: str | Path) -> dict[str, list[str]]:
    query_results: dict[str, list[str]] = defaultdict(list)
    with Path(rank_list).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            items = line.split()
            query_id = items[0]
            document_id = items[2]
            query_results[query_id].append(document_id)
    return query_results


def get_relevance_judgements(qrel: str | Path) -> dict[str, set[str]]:
    relevance_judgements: dict[str, set[str]] = defaultdict(set)
    with Path(qrel).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            cols = line.split()
            query_id = cols[0]
            document_id = cols[2]
            relevance = int(cols[3])
            if relevance > 0:
                relevance_judgements[query_id].add(document_id)
    return relevance_judgements


def mean(values: list[float]) -> float:
    return 0.0 if not values else math.fsum(values) / len(values)


def calculate_metrics(
    query_results: dict[str, list[str]],
    relevance_judgements: dict[str, set[str]],
    show_per_query: bool,
) -> dict[str, float]:
    average_precision_values = []
    r_precision_values = []
    ndcg_values = []
    precision_at = defaultdict(list)
    recall_at = defaultdict(list)
    f1_at = defaultdict(list)

    details_path = Path("details.txt")
    with details_path.open("w", encoding="utf-8") as details:
        for query_id in sorted(relevance_judgements, key=int):
            relevant_documents = relevance_judgements[query_id]
            if not relevant_documents:
                continue

            retrieved_documents = query_results.get(query_id, [])
            relevant_number = 0
            precision_sum = 0.0
            relevance_scores = []

            for rank, document in enumerate(retrieved_documents, start=1):
                is_relevant = 1 if document in relevant_documents else 0
                if is_relevant:
                    relevant_number += 1
                    precision_sum += relevant_number / rank

                precision = relevant_number / rank
                recall = relevant_number / len(relevant_documents)
                relevance_scores.append(is_relevant)

                if rank in K_VALUES:
                    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
                    precision_at[rank].append(precision)
                    recall_at[rank].append(recall)
                    f1_at[rank].append(f1)

                details.write(
                    f"{query_id} {document} {rank} {is_relevant} "
                    f"{precision:.4f} {recall:.4f}\n"
                )

            for k in K_VALUES:
                if len(retrieved_documents) < k:
                    rel_seen = sum(1 for doc_id in retrieved_documents[:k] if doc_id in relevant_documents)
                    precision = rel_seen / k
                    recall = rel_seen / len(relevant_documents)
                    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
                    precision_at[k].append(precision)
                    recall_at[k].append(recall)
                    f1_at[k].append(f1)

            dcg = sum(score / math.log2(rank + 1) for rank, score in enumerate(relevance_scores, start=1))
            ideal_count = min(len(relevant_documents), len(retrieved_documents))
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
            ndcg = 0.0 if idcg == 0 else dcg / idcg
            r = len(relevant_documents)
            r_precision = sum(1 for doc in retrieved_documents[:r] if doc in relevant_documents) / r
            average_precision = precision_sum / len(relevant_documents)

            average_precision_values.append(average_precision)
            r_precision_values.append(r_precision)
            ndcg_values.append(ndcg)

            if show_per_query:
                print(f"Query {query_id}")
                print(f"Average Precision: {average_precision:.4f}")
                print(f"R-precision: {r_precision:.4f}")
                print(f"nDCG: {ndcg:.4f}")
                for k in K_VALUES:
                    print(f"P@{k}: {precision_at[k][-1]:.4f}")
                print()

    summary = {
        "Average Precision": mean(average_precision_values),
        "R-precision": mean(r_precision_values),
        "nDCG": mean(ndcg_values),
    }
    for k in K_VALUES:
        summary[f"Mean Precision@{k}"] = mean(precision_at[k])
        summary[f"Mean Recall@{k}"] = mean(recall_at[k])
        summary[f"Mean F1@{k}"] = mean(f1_at[k])
    return summary


def parse_command(argv: list[str]) -> tuple[bool, str, str]:
    if argv:
        parts = argv
    else:
        parts = input("Enter command: ").split()

    if parts and parts[0] == "trec_eval":
        parts = parts[1:]

    show_per_query = False
    if parts and parts[0] == "-q":
        show_per_query = True
        parts = parts[1:]

    if len(parts) != 2:
        raise SystemExit("Usage: python Trec_Eval.py [-q] qrel_file results_file")

    return show_per_query, parts[0], parts[1]


def main() -> None:
    show_per_query, qrel_file, results_file = parse_command(sys.argv[1:])
    query_results = retrieve_query_results(results_file)
    relevance_judgements = get_relevance_judgements(qrel_file)
    summary = calculate_metrics(query_results, relevance_judgements, show_per_query)

    print("Summary")
    for metric, value in summary.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
