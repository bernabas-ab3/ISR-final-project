import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sklearn.cluster import KMeans
from itertools import combinations
from vectorization import load_qrels


def run_kmeans(document_topic_matrix, n_clusters: int = 25):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(document_topic_matrix)
    return kmeans.labels_


def save_clusters(output_dir: Path, doc_ids: list[str], labels) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cluster_map: dict[int, list[str]] = {}
    for doc_id, label in zip(doc_ids, labels):
        cluster_map.setdefault(int(label), []).append(doc_id)

    file_path = output_dir / 'clusters.txt'
    with file_path.open('w', encoding='utf-8') as writer:
        for cluster_id in sorted(cluster_map):
            writer.write(f'Cluster {cluster_id}: {','.join(cluster_map[cluster_id])}\n')
    return file_path


def build_doc_query_map(qrels_path: Path) -> dict[str, set[str]]:
    qrels = load_qrels(qrels_path)
    doc_query_map: dict[str, set[str]] = {}
    for query_id, docs in qrels.items():
        for doc_id in docs:
            doc_query_map.setdefault(doc_id, set()).add(query_id)
    return doc_query_map


def is_same_query(doc1: str, doc2: str, doc_query_map: dict[str, set[str]]) -> bool:
    return bool(doc_query_map.get(doc1, set()) & doc_query_map.get(doc2, set()))


def evaluate_clusters(doc_ids: list[str], labels, qrels_path: Path, max_pairs: int = 1000) -> float:
    doc_query_map = build_doc_query_map(qrels_path)
    relevant_docs = [doc for doc in doc_ids if doc in doc_query_map]

    if len(relevant_docs) < 2:
        return 0.0

    label_map = {doc_id: label for doc_id, label in zip(doc_ids, labels)}
    pair_count = 0
    sqsc = sqdc = dqsc = dqdc = 0

    for doc1, doc2 in combinations(relevant_docs, 2):
        if pair_count >= max_pairs:
            break
        same_query = is_same_query(doc1, doc2, doc_query_map)
        same_cluster = label_map[doc1] == label_map[doc2]

        if same_query and same_cluster:
            sqsc += 1
        elif same_query and not same_cluster:
            sqdc += 1
        elif not same_query and same_cluster:
            dqsc += 1
        else:
            dqdc += 1

        pair_count += 1

    if pair_count == 0:
        return 0.0
    return float(sqsc + dqdc) / pair_count
