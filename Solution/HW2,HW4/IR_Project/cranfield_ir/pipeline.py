from __future__ import annotations

from pathlib import Path

from cranfield_ir.evaluation import evaluate_run, write_metrics
from cranfield_ir.indexer import Indexer
from cranfield_ir.parser import parse_documents, parse_qrels, parse_queries
from cranfield_ir.preprocessing import Preprocessor
from cranfield_ir.retrieval import Retriever


SYSTEM_NAME = "cranfield_pyir"
DEFAULT_MODELS = ("tfidf", "bm25", "cosine")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    requested = PROJECT_ROOT / "data" / "cranfield"
    if requested.exists():
        return requested
    return PROJECT_ROOT / "cranfield-trec-dataset-main"


def write_trec_results(results: dict[str, list[tuple[str, float]]], path: Path, system_name: str) -> None:
    """Save rankings in TREC format: query_id Q0 doc_id rank score system_name."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for query_id in sorted(results, key=lambda value: int(value) if value.isdigit() else value):
            for rank, (doc_id, score) in enumerate(results[query_id], start=1):
                handle.write(f"{query_id} Q0 {doc_id} {rank} {score:.6f} {system_name}\n")


def run_pipeline(data_dir: Path, output_dir: Path, models: tuple[str, ...], top_k: int) -> None:
    documents = parse_documents(data_dir / "cran.all.1400.xml")
    queries = parse_queries(data_dir / "cran.qry.xml")
    qrels = parse_qrels(data_dir / "cranqrel.trec.txt")

    preprocessor = Preprocessor()
    index = Indexer(preprocessor).build(documents)
    retriever = Retriever(index, preprocessor)

    print(f"Loaded {len(documents)} documents, {len(queries)} queries, {len(qrels)} qrel query sets.")
    print(f"Built pure-Python index with {len(index.vocabulary)} terms.")

    for model in models:
        run_results = {
            query_id: retriever.rank(query_text, model=model, top_k=top_k)
            for query_id, query_text in queries.items()
        }
        results_path = output_dir / f"{model}_results.trec"
        metrics_path = output_dir / f"{model}_metrics.txt"

        write_trec_results(run_results, results_path, f"{SYSTEM_NAME}_{model}")
        metrics = evaluate_run(run_results, qrels)
        write_metrics(metrics, metrics_path)
        print(f"{model}: results -> {results_path}, metrics -> {metrics_path}, MAP={metrics['map']:.4f}")
