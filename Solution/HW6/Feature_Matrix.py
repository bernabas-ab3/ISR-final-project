from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HW6_DIR = Path(__file__).resolve().parent
QRELS_FILE = ROOT / "cranfield-trec-dataset-main" / "cranqrel.trec.txt"
RUNS_DIR = ROOT / "runs"
OUTPUT_FILE = HW6_DIR / "staticFeatureMatrix.csv"

RUN_FILES = {
    "TF-IDF": RUNS_DIR / "cran_tfidf.txt",
    "Okapi TF": RUNS_DIR / "cran_okapi_tf.txt",
    "BM25": RUNS_DIR / "cran_bm25.txt",
    "Laplace": RUNS_DIR / "cran_laplace.txt",
    "Jelinek-Mercer": RUNS_DIR / "cran_jelinek_mercer.txt",
}


def read_qrels() -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with QRELS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            query_id, _iteration, doc_id, relevance = line.split()
            qrels[query_id][doc_id] = 1 if int(relevance) > 0 else 0
    return qrels


def read_run_scores(path: Path) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            query_id, _q0, doc_id, _rank, score, _tag = line.split()
            scores[query_id][doc_id] = float(score)
    return scores


def build_candidate_docs(
    qrels: dict[str, dict[str, int]],
    bm25_scores: dict[str, dict[str, float]],
) -> dict[str, list[str]]:
    candidates: dict[str, set[str]] = defaultdict(set)
    for query_id, docs in qrels.items():
        candidates[query_id].update(docs.keys())
    for query_id, docs in bm25_scores.items():
        candidates[query_id].update(docs.keys())
    return {
        query_id: sorted(doc_ids, key=lambda value: int(value))
        for query_id, doc_ids in candidates.items()
    }


def create_feature_matrix() -> int:
    qrels = read_qrels()
    model_scores = {
        model: read_run_scores(path)
        for model, path in RUN_FILES.items()
    }
    candidates = build_candidate_docs(qrels, model_scores["BM25"])

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    row_count = 0
    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "QID-DocID",
            "TF-IDF",
            "Okapi TF",
            "BM25",
            "Laplace",
            "Jelinek-Mercer",
            "Label",
        ])
        for query_id in sorted(candidates, key=int):
            for doc_id in candidates[query_id]:
                label = qrels.get(query_id, {}).get(doc_id, 0)
                writer.writerow([
                    f"{query_id}-{doc_id}",
                    model_scores["TF-IDF"].get(query_id, {}).get(doc_id, 0.0),
                    model_scores["Okapi TF"].get(query_id, {}).get(doc_id, 0.0),
                    model_scores["BM25"].get(query_id, {}).get(doc_id, 0.0),
                    model_scores["Laplace"].get(query_id, {}).get(doc_id, 0.0),
                    model_scores["Jelinek-Mercer"].get(query_id, {}).get(doc_id, 0.0),
                    label,
                ])
                row_count += 1
    return row_count


def main() -> None:
    row_count = create_feature_matrix()
    print(f"Created {OUTPUT_FILE} with {row_count} rows")


if __name__ == "__main__":
    main()
