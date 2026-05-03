import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation


def print_topic_top_words(topic, feature_names, n_top_words):
    return ' | '.join(f'{feature_names[i]}:{topic[i]:.2f}' for i in topic.argsort()[:-n_top_words - 1:-1])


def print_topics(model, feature_names, n_top_words, selected_topics: set[int] | None = None) -> str:
    lines = []
    for topic_id, topic in enumerate(model.components_):
        if selected_topics is not None and topic_id not in selected_topics:
            continue
        header = f'Topic {topic_id + 1}:'
        lines.append(header + ' ' + print_topic_top_words(topic, feature_names, n_top_words))
    return '\n'.join(lines)


def run_lda(documents: list[str], stop_words: list[str], n_topics: int = 30, max_iter: int = 5):
    vectorizer = CountVectorizer(stop_words=stop_words)
    matrix = vectorizer.fit_transform(documents)
    lda = LatentDirichletAllocation(n_components=n_topics, max_iter=max_iter,
                                    learning_method='online', learning_offset=50., random_state=0)
    lda.fit(matrix)
    return lda, vectorizer, matrix


def save_query_topic_file(output_dir: Path, query_id: str, lda, vectorizer, n_top_words: int = 30):
    output_dir.mkdir(parents=True, exist_ok=True)
    features = vectorizer.get_feature_names_out()
    topics_file = output_dir / f'query{query_id}_topics.txt'
    topics_file.write_text(print_topics(lda, features, n_top_words), encoding='utf-8')
    return topics_file


def save_document_topics(output_dir: Path, doc_ids: list[str], doc_topic_matrix, lda, vectorizer, n_top_words: int = 10):
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = vectorizer.get_feature_names_out()
    for idx, doc_id in enumerate(doc_ids):
        topic_line = print_topics(lda, feature_names, n_top_words, selected_topics=set(doc_topic_matrix[idx].argsort()[-10:][::-1]))
        file_path = output_dir / f'{doc_id}.txt'
        file_path.write_text(f'DocID: {doc_id}\n{topic_line}', encoding='utf-8')
    return output_dir
