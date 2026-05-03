from pathlib import Path
from bs4 import BeautifulSoup


def load_cranfield_collection(collection_file: Path) -> dict[str, str]:
    documents: dict[str, str] = {}
    if not collection_file.exists():
        return documents

    raw = collection_file.read_text(encoding='utf-8', errors='replace')
    valid = '<root>' + raw + '</root>'
    soup = BeautifulSoup(valid, 'lxml-xml')
    for doc in soup.find_all('doc'):
        docno_tag = doc.find('docno')
        text_tag = doc.find('text')
        if docno_tag is None or text_tag is None:
            continue
        doc_id = docno_tag.get_text().strip()
        text = text_tag.get_text().strip()
        documents[doc_id] = text
    return documents


def load_stoplist(stoplist_path: Path) -> list[str]:
    if not stoplist_path.exists():
        return []
    return [line.strip() for line in stoplist_path.read_text(encoding='utf-8', errors='ignore').splitlines() if line.strip()]


def load_top_docs(result_file: Path) -> dict[str, set[str]]:
    top_docs: dict[str, set[str]] = {}
    if not result_file.exists():
        return top_docs

    for line in result_file.read_text(encoding='utf-8', errors='ignore').splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        qid = parts[0]
        doc_id = parts[2]
        top_docs.setdefault(qid, set()).add(doc_id)
    return top_docs


def load_qrels(qrels_path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    if not qrels_path.exists():
        return qrels

    for line in qrels_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        query_id, _, doc_id, relevance = parts[0], parts[1], parts[2], parts[3]
        if relevance == '1':
            qrels.setdefault(query_id, set()).add(doc_id)
    return qrels
