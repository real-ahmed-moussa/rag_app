import os
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

try:
    from indexing.bm25_index import search_bm25
    HAS_BM25 = True
except Exception:
    HAS_BM25 = False


load_dotenv()

VECTORSTORE_DIR = "vectorstores/faiss_topic"
BM25_DIR = "vectorstores/bm25_index"

# Retrieval hyper-parameters
DENSE_TOP_K = 60
BM25_TOP_K = 60
RRF_K = 60        # larger → flatter fusion curve
FINAL_TOP_K = 5
USE_MULTI_QUERY = True
N_REWRITES = 3
USE_HYDE = True


def load_vectorstore(persist_path: str = VECTORSTORE_DIR) -> FAISS:
    """Load a persisted FAISS index using OpenAI text-embedding-3-small."""
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(
        persist_path, embedding_model, allow_dangerous_deserialization=True
    )


def _dense_search(vs: FAISS, q: str, k: int) -> List[Tuple[Document, float]]:
    """Return (Document, similarity_score) pairs from FAISS."""
    try:
        return vs.similarity_search_with_score(q, k=k)
    except Exception:
        return [(d, 0.0) for d in vs.similarity_search(q, k=k)]


def _generate_rewrites_openai(
    query: str, n: int = 3, hyde: bool = True
) -> List[str]:
    """Expand a query into paraphrases and an optional HyDE hypothesis.

    HyDE (Hypothetical Document Embeddings) generates a short plausible
    answer and uses it as an additional query vector — retrieving by answer
    shape rather than question shape, which improves recall for factoid
    questions.

    Returns [original_query, paraphrase_1, ..., paraphrase_n, hyde_text?]
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    paraphrase_resp = client.chat.completions.create(
        model="gpt-6-luna",
        messages=[
            {"role": "system", "content": "You rewrite search queries into diverse paraphrases."},
            {
                "role": "user",
                "content": f"Rewrite the following search query into {n} different short variants, one per line:\n\n{query}",
            },
        ],
        reasoning_effort="none",
        temperature=0.2,
        max_completion_tokens=150,
    )
    rewrites = [
        ln.strip("- ").strip()
        for ln in paraphrase_resp.choices[0].message.content.splitlines()
        if ln.strip()
    ]
    rewrites = [r for r in rewrites if r and r.lower() != query.lower()][:n]

    if hyde:
        hyde_resp = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "Write a 2-3 sentence factual mini-answer that could answer the question.",
                },
                {"role": "user", "content": query},
            ],
            reasoning_effort="none",
            temperature=0.2,
            max_completion_tokens=120,
        )
        rewrites.append(hyde_resp.choices[0].message.content.strip())

    return [query] + rewrites


def _rrf_fuse(ranked_lists: List[List[str]], k: int = RRF_K) -> Dict[str, float]:
    """Reciprocal Rank Fusion across multiple ranked doc-id lists.

    RRF avoids score-calibration problems by operating on ranks instead of
    raw scores, making it robust to mixing BM25 and cosine-similarity outputs.

    Returns a dict mapping doc_id -> fused_score (higher is better).
    """
    scores: Dict[str, float] = {}
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def retrieve_docs(
    query: str,
    persist_path: str = VECTORSTORE_DIR,
    bm25_dir: str = BM25_DIR,
    k: int = FINAL_TOP_K,
) -> List[Document]:
    """Hybrid retrieval with multi-query expansion, HyDE, and RRF fusion.

    Pipeline:
      1. Load the FAISS (dense) index.
      2. Expand the query into variants (multi-query rewrites + HyDE).
      3. For each variant run dense (FAISS) and lexical (BM25) search.
      4. Collect ordered doc_id lists from every result set.
      5. Fuse all lists with RRF into a single score per doc_id.
      6. Return the top-k Documents ordered by fused relevance.

    Args:
        query:        The user's original question.
        persist_path: Path to the FAISS vectorstore on disk.
        bm25_dir:     Path to the BM25 index directory.
        k:            Number of Documents to return after fusion.
    """
    vs = load_vectorstore(persist_path)

    queries = [query]
    if USE_MULTI_QUERY:
        try:
            queries = _generate_rewrites_openai(query, n=N_REWRITES, hyde=USE_HYDE)
        except Exception:
            queries = [query]

    doc_bank: Dict[str, Document] = {}
    ranked_lists: List[List[str]] = []

    for q in queries:
        dense_hits = _dense_search(vs, q, DENSE_TOP_K)
        dense_ids = []
        for d, _ in dense_hits:
            doc_id = (d.metadata or {}).get("doc_id") or (
                f"{(d.metadata or {}).get('source', '')}-{hash(d.page_content)}"
            )
            dense_ids.append(doc_id)
            doc_bank.setdefault(doc_id, d)
        ranked_lists.append(dense_ids)

        if HAS_BM25 and os.path.isdir(bm25_dir):
            try:
                lex_hits = search_bm25(q, bm25_dir, top_k=BM25_TOP_K)
                lex_ids = []
                for d, _ in lex_hits:
                    doc_id = (d.metadata or {}).get("doc_id") or (
                        f"{(d.metadata or {}).get('source', '')}-{hash(d.page_content)}"
                    )
                    lex_ids.append(doc_id)
                    doc_bank.setdefault(doc_id, d)
                ranked_lists.append(lex_ids)
            except Exception:
                pass

    if not ranked_lists:
        dense_hits = _dense_search(vs, query, DENSE_TOP_K)
        return [d for d, _ in dense_hits[:k]]

    fused = _rrf_fuse(ranked_lists, k=RRF_K)
    top_ids = sorted(fused, key=fused.__getitem__, reverse=True)[: max(k, 30)]
    return [doc_bank[i] for i in top_ids][:k]
