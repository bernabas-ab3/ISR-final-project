from __future__ import annotations

import re


STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "s", "same", "she", "should", "so", "some", "such",
    "t", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "you", "your", "yours", "yourself", "yourselves",
}


class PorterStemmer:
    """Small Porter-style stemmer to keep the project dependency-free."""

    def stem(self, token: str) -> str:
        word = token.lower()
        if len(word) <= 3:
            return word

        for suffix, replacement in (
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
            ("anci", "ance"), ("izer", "ize"), ("fulness", "ful"),
            ("ousness", "ous"), ("iveness", "ive"), ("alism", "al"),
            ("biliti", "ble"), ("icate", "ic"), ("ative", ""),
            ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
        ):
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                word = word[: -len(suffix)] + replacement
                break

        for suffix in ("ingly", "edly", "ing", "edly", "ed"):
            if word.endswith(suffix) and len(word) > len(suffix) + 3:
                word = word[: -len(suffix)]
                break

        for suffix in (
            "ments", "ment", "ness", "able", "ible", "ance", "ence",
            "ship", "sion", "tion", "al", "er", "ic", "ive", "ous",
            "ful", "es", "s",
        ):
            if word.endswith(suffix) and len(word) > len(suffix) + 3:
                word = word[: -len(suffix)]
                break

        if len(word) > 3 and word[-1] == word[-2] and word[-1] in "bdfgmnprt":
            word = word[:-1]
        return word


class Preprocessor:
    """Tokenizes text, removes stopwords, and applies stemming."""

    def __init__(self, stopwords: set[str] | None = None, use_stemming: bool = True) -> None:
        self.stopwords = stopwords if stopwords is not None else STOPWORDS
        self.use_stemming = use_stemming
        self.stemmer = PorterStemmer()

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def process(self, text: str) -> list[str]:
        tokens = [token for token in self.tokenize(text) if token not in self.stopwords]
        if self.use_stemming:
            tokens = [self.stemmer.stem(token) for token in tokens]
        return tokens
