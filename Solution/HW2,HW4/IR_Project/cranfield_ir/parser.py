from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET


def _text(element: ET.Element, tag: str) -> str:
    child = element.find(tag)
    if child is None or child.text is None:
        return ""
    return " ".join(child.text.split())


def parse_documents(path: Path) -> list[dict[str, str]]:
    """Parse Cranfield <doc> records into document dictionaries."""

    raw_xml = path.read_text(encoding="utf-8", errors="ignore")
    root = ET.fromstring(f"<root>{raw_xml}</root>")
    documents: list[dict[str, str]] = []

    for doc in root.findall("doc"):
        doc_id = _text(doc, "docno")
        if doc_id:
            documents.append(
                {
                    "doc_id": doc_id,
                    "title": _text(doc, "title"),
                    "text": _text(doc, "text"),
                }
            )
    return documents


def parse_queries(path: Path) -> dict[str, str]:
    """Parse Cranfield TREC query <top> records."""

    root = ET.parse(path).getroot()
    queries: dict[str, str] = {}

    for top in root.findall("top"):
        query_id = _text(top, "num")
        title = _text(top, "title")
        if query_id and title:
            queries[query_id] = title
    return queries


def parse_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Load qrels with columns: query_id iteration doc_id relevance."""

    qrels: dict[str, dict[str, int]] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        query_id, _iteration, doc_id, relevance = parts
        qrels.setdefault(query_id, {})[doc_id] = int(relevance)
    return qrels
