"""
debug_retrieval.py — Phase 8B diagnostic tool.
Traces hybrid retrieval for a question and prints every candidate
with all available signals (distance, BM25 score, RRF score, reranker
score, has_dense, has_bm25).

Usage:
    python debug_retrieval.py "What is Earned Leave?"
    python debug_retrieval.py "How many days can I take?"
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from dotenv import load_dotenv
load_dotenv()

import chromadb
from sentence_transformers import SentenceTransformer
import hybrid_retrieval

CHROMA_DIR = os.path.join(BACKEND_DIR, "chroma_db")
DISTANCE_THRESHOLD = float(os.getenv("RAG_MAX_DISTANCE_THRESHOLD", "1.20"))
MIN_BM25 = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.40"))


def debug_query(question: str):
    print()
    print("=" * 70)
    print(f"DEBUG RETRIEVAL — Question: {question!r}")
    print(f"Thresholds: distance <= {DISTANCE_THRESHOLD}, bm25 >= {MIN_BM25}")
    print("=" * 70)

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

    # --- Raw dense-only query to see what ChromaDB actually returns ---
    p_col = chroma_client.get_or_create_collection("pdf_data")
    print(f"\nChromaDB pdf_data total chunks: {p_col.count()}")
    q_emb = embedding_model.encode([question])[0]

    if p_col.count() > 0:
        raw = p_col.query(
            query_embeddings=[q_emb.tolist()],
            n_results=min(10, p_col.count()),
            where={"status": "active"},
            include=["documents", "metadatas", "distances"]
        )
        raw_docs  = raw.get("documents", [[]])[0]
        raw_metas = raw.get("metadatas", [[]])[0]
        raw_dists = raw.get("distances", [[]])[0]

        print(f"\n[RAW DENSE TOP-10 — active chunks only]")
        for i, (doc, meta, dist) in enumerate(zip(raw_docs, raw_metas, raw_dists)):
            within = "PASS" if dist <= DISTANCE_THRESHOLD else "FAIL"
            print(f"  Rank {i+1:2d} | dist={dist:.4f} [{within}] | "
                  f"doc={meta.get('document_name','?')} p{meta.get('page','?')} "
                  f"v{meta.get('version','?')} status={meta.get('status','?')}")
            print(f"         text: {doc[:120].replace(chr(10), ' ')!r}")

    # --- Full hybrid retrieval trace ---
    print(f"\n[HYBRID RETRIEVAL — post RRF + reranker + filter]")
    result = hybrid_retrieval.retrieve_hybrid_candidates(
        question=question,
        chroma_client=chroma_client,
        embedding_model=embedding_model,
        top_k=5,
        distance_threshold=DISTANCE_THRESHOLD
    )

    status = result["status"]
    candidates = result["candidates"]
    print(f"\nStatus: {status}")
    print(f"Policy candidates surviving filter: {len(result['policy_candidates'])}")
    print(f"Knowledge candidates surviving filter: {len(result['knowledge_candidates'])}")
    print(f"Total final candidates: {len(candidates)}")

    if not candidates:
        print("\n>>> NO CANDIDATES SURVIVED THE FILTER <<<")
    else:
        print("\n[FINAL CANDIDATES]")
        for i, c in enumerate(candidates, 1):
            meta = c.get("metadata", {})
            has_dense = c.get("has_dense", c.get("dense_rank") is not None)
            has_bm25  = c.get("has_bm25",  c.get("bm25_rank")  is not None)
            print(f"\n  --- Candidate {i} ---")
            print(f"  type        : {c.get('type')}")
            print(f"  doc         : {meta.get('document_name','?')} page={meta.get('page','?')} v={meta.get('version','?')}")
            print(f"  status      : {meta.get('status','?')}")
            print(f"  has_dense   : {has_dense}  |  dense_rank: {c.get('dense_rank')}")
            print(f"  has_bm25    : {has_bm25}   |  bm25_rank : {c.get('bm25_rank')}")
            print(f"  distance    : {c.get('distance', 'N/A')}")
            print(f"  similarity  : {c.get('similarity', 'N/A')}")
            print(f"  bm25_score  : {c.get('bm25_score', 'N/A')}")
            print(f"  rrf_score   : {c.get('rrf_score', 'N/A')}")
            print(f"  rerank_score: {c.get('rerank_score', 'N/A')}")
            print(f"  text        : {c.get('text','')[:200].replace(chr(10), ' ')!r}")

    # Also list all active document names in Chroma to spot stale/test uploads
    print("\n[ACTIVE DOCUMENTS IN CHROMA pdf_data]")
    active = p_col.get(where={"status": "active"}, include=["metadatas"])
    seen = {}
    for meta in (active.get("metadatas") or []):
        key = f"{meta.get('document_name')} v{meta.get('version')}"
        seen[key] = seen.get(key, 0) + 1
    for k, count in sorted(seen.items()):
        print(f"  {k!r:60s}  ({count} chunks)")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is Earned Leave?"
    debug_query(question)
