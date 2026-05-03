import sys
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from vectorization import load_cranfield_collection, load_stoplist, load_qrels
from clustering import run_lda, save_query_topic_file, save_document_topics, print_topics
from partition import run_kmeans, save_clusters, evaluate_clusters

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLLECTION_FILE = PROJECT_ROOT / '..' / 'Cranfield_IR_System' / 'cranfield-trec-dataset-main' / 'cran.all.1400.xml'
STOPLIST_FILE = PROJECT_ROOT / '..' / 'Cranfield_IR_System' / 'cranfield-trec-dataset-main' / 'stoplist.txt'
QRELS_FILE = PROJECT_ROOT / '..' / 'Cranfield_IR_System' / 'cranfield-trec-dataset-main' / 'cranqrel.trec.txt'
QUERIES_FILE = PROJECT_ROOT / '..' / 'Cranfield_IR_System' / 'cranfield-trec-dataset-main' / 'cran.qry.xml'
OUTPUT_DIR = PROJECT_ROOT / 'outputs'


def main() -> None:
    parser = argparse.ArgumentParser(description='HW8 Clustering pipeline')
    parser.add_argument('--lda', action='store_true', help='Run LDA topic modeling')
    parser.add_argument('--kmeans', action='store_true', help='Run KMeans clustering on the topic matrix')
    parser.add_argument('--collection-file', type=Path, default=COLLECTION_FILE, help='Cranfield collection XML file')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR, help='Output directory')
    args = parser.parse_args()

    if not args.lda and not args.kmeans:
        parser.print_help()
        return

    if not args.collection_file.exists():
        print('Cranfield collection is not available at:')
        print(f'  {args.collection_file}')
        print('Please ensure the Cranfield dataset is in the Cranfield_IR_System folder.')
        return

    documents = load_cranfield_collection(args.collection_file)
    if not documents:
        print('No documents were loaded from the collection. Check the collection file.')
        return

    stopwords = load_stoplist(STOPLIST_FILE)
    doc_ids = list(documents.keys())
    text_docs = list(documents.values())

    if args.lda:
        lda, vectorizer, matrix = run_lda(text_docs, stop_words=stopwords)
        topic_dir = args.output_dir / 'lda_topics'
        topic_dir.mkdir(parents=True, exist_ok=True)
        topic_file = topic_dir / 'collection_topics.txt'
        topic_file.write_text(print_topics(lda, vectorizer.get_feature_names_out(), 30), encoding='utf-8')
        print(f'Wrote collection topic definitions to {topic_file}')

        document_topic_matrix = lda.transform(matrix)
        document_output_dir = topic_dir / 'documents'
        save_document_topics(document_output_dir, doc_ids, document_topic_matrix, lda, vectorizer)
        print(f'Wrote per-document topic summaries to {document_output_dir}')

    if args.kmeans:
        if 'lda' not in locals():
            lda, vectorizer, matrix = run_lda(text_docs, stop_words=stopwords)
        document_topic_matrix = lda.transform(matrix)
        labels = run_kmeans(document_topic_matrix)
        cluster_dir = args.output_dir / 'clusters'
        save_clusters(cluster_dir, doc_ids, labels)
        print(f'Wrote cluster assignments to {cluster_dir / 'clusters.txt'}')

        if QRELS_FILE.exists():
            accuracy = evaluate_clusters(doc_ids, labels, QRELS_FILE)
            print(f'Cluster evaluation accuracy (pairwise): {accuracy:.4f}')
        else:
            print('Qrels file not found; skipping cluster evaluation.')


if __name__ == '__main__':
    main()
