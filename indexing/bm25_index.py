import os
import re
from typing import List, Tuple

from langchain_core.documents import Document
from whoosh import index as windex
from whoosh.fields import ID, NUMERIC, TEXT, Schema
from whoosh.qparser import MultifieldParser, OrGroup


_SCHEMA = Schema(
    doc_id=ID(stored=True, unique=True),
    source=ID(stored=True),
    page=NUMERIC(stored=True),
    content=TEXT(stored=True),
)


def _ensure_index(index_dir: str):
    """Create or open a Whoosh index at index_dir."""
    os.makedirs(index_dir, exist_ok=True)
    if not windex.exists_in(index_dir):
        return windex.create_in(index_dir, _SCHEMA)
    return windex.open_dir(index_dir)


def build_bm25_index(documents: List[Document], index_dir: str) -> str:
    """Build or update a BM25 index from LangChain Documents.

    Returns the path to the index directory.
    """
    idx = _ensure_index(index_dir)
    writer = idx.writer(limitmb=256)
    for d in documents:
        md = d.metadata or {}
        writer.update_document(
            doc_id=md.get("doc_id", ""),
            source=md.get("source", ""),
            page=int(md.get("page", 0)),
            content=d.page_content or "",
        )
    writer.commit()
    return index_dir


def search_bm25(
    query: str,
    index_dir: str,
    top_k: int = 60,
) -> List[Tuple[Document, float]]:
    """Run a BM25 search and return (Document, score) pairs.

    Scores are BM25F relevance values; higher is better.
    """
    idx = windex.open_dir(index_dir)
    qp = MultifieldParser(["content"], schema=idx.schema, group=OrGroup)
    q = qp.parse(re.sub(r"[^\w\s.]", " ", query))
    docs = []
    with idx.searcher() as s:
        results = s.search(q, limit=top_k)
        for r in results:
            docs.append((
                Document(
                    page_content=r["content"],
                    metadata={
                        "doc_id": r["doc_id"],
                        "source": r["source"],
                        "page": int(r["page"]),
                    },
                ),
                float(r.score),
            ))
    return docs
