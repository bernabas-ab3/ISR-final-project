from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer


def build_count_features(texts: list[str], stop_words: list[str] | None = None):
    vectorizer = CountVectorizer(stop_words=stop_words)
    matrix = vectorizer.fit_transform(texts)
    return matrix, vectorizer


def build_tfidf_features(count_matrix, transformer: TfidfTransformer | None = None):
    if transformer is None:
        transformer = TfidfTransformer(use_idf=True)
    tfidf_matrix = transformer.fit_transform(count_matrix)
    return tfidf_matrix, transformer


def save_feature_names(vectorizer, output_path: Path):
    output_path.write_text('\n'.join(vectorizer.get_feature_names_out()), encoding='utf-8')
