import os
import re
import math
import hashlib
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter

import chromadb
from sentence_transformers import SentenceTransformer

# Standard RRF constant
DEFAULT_RRF_K = 60
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PERSIST_DIR = os.path.join(BACKEND_DIR, "chroma_db")
RAG_MIN_RELEVANCE_SCORE = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.40"))

class BM25Index:
    """
    In-memory Okapi BM25 index for fast keyword retrieval over active chunks.
    """
    def __init__(self, corpus: Optional[List[Dict[str, Any]]] = None, k1: float = DEFAULT_BM25_K1, b: float = DEFAULT_BM25_B):
        self.k1 = k1
        self.b = b
        self.corpus: List[Dict[str, Any]] = []
        self.doc_tokens: List[List[str]] = []
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 0.0
        self.doc_freqs: Dict[str, int] = Counter()
        self.idf: Dict[str, float] = {}
        self.num_docs: int = 0

        if corpus is not None:
            self.fit(corpus)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple whitespace and alphanumeric tokenizer with lowercasing."""
        if not text:
            return []
        tokens = re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", text.lower())
        return tokens

    def fit(self, chunks: List[Dict[str, Any]]):
        """Indexes a list of candidate chunk dictionaries (must contain 'text')."""
        self.corpus = chunks
        self.num_docs = len(chunks)
        self.doc_tokens = []
        self.doc_lengths = []
        self.doc_freqs = Counter()

        if self.num_docs == 0:
            self.avg_doc_len = 0.0
            self.idf = {}
            return

        total_len = 0
        for chunk in chunks:
            tokens = self.tokenize(chunk.get("text", ""))
            self.doc_tokens.append(tokens)
            l = len(tokens)
            self.doc_lengths.append(l)
            total_len += l

            # Update document frequency for unique tokens in this chunk
            for token in set(tokens):
                self.doc_freqs[token] += 1

        self.avg_doc_len = total_len / self.num_docs if self.num_docs > 0 else 0.0

        # Compute standard Lucene/Okapi smoothed IDF
        self.idf = {}
        for token, df in self.doc_freqs.items():
            self.idf[token] = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Scores all indexed chunks against the query using Okapi BM25."""
        if self.num_docs == 0:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores: List[float] = [0.0] * self.num_docs

        for q_token in query_tokens:
            if q_token not in self.idf:
                continue
            idf_val = self.idf[q_token]

            for i in range(self.num_docs):
                doc_len = self.doc_lengths[i]
                tf = self.doc_tokens[i].count(q_token)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len > 0 else 1.0))
                    score = idf_val * (tf * (self.k1 + 1.0)) / denom
                    scores[i] += score

        ranked_indices = sorted(range(self.num_docs), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked_indices:
            if scores[idx] > 0.001:  # Only return chunks with positive term match
                res_item = self.corpus[idx].copy()
                res_item["score"] = float(scores[idx])
                res_item["bm25_score"] = float(scores[idx])
                results.append(res_item)
                if len(results) >= top_k:
                    break

        return results


def deduplicate_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicates identical or near-identical text chunks originating from duplicate test uploads in ChromaDB.
    """
    seen_hashes = set()
    deduped = []

    for chunk in chunks:
        text = chunk.get("text", "").strip()
        page = chunk.get("metadata", {}).get("page", 1)

        norm_text = re.sub(r"\s+", " ", text.lower())[:300]
        chunk_hash = hashlib.md5(f"{norm_text}_{page}".encode("utf-8")).hexdigest()

        if chunk_hash not in seen_hashes:
            seen_hashes.add(chunk_hash)
            deduped.append(chunk)

    return deduped


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    rrf_k: int = DEFAULT_RRF_K,
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Merges dense semantic and BM25 keyword rankings using Reciprocal Rank Fusion (RRF).
    RRF Score = Sum_r (1 / (k + rank_r))
    """
    if "k" in kwargs:
        rrf_k = kwargs["k"]

    fused_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}
    dense_ranks: Dict[str, int] = {}
    bm25_ranks: Dict[str, int] = {}

    def get_chunk_key(chunk: Dict[str, Any]) -> str:
        text = chunk.get("text", "").strip()
        doc_name = chunk.get("metadata", {}).get("document_name") or chunk.get("metadata", {}).get("title", "")
        page = chunk.get("metadata", {}).get("page", 1)
        norm_text = re.sub(r"\s+", " ", text.lower())[:250]
        return hashlib.md5(f"{norm_text}_{doc_name}_{page}".encode("utf-8")).hexdigest()

    # Score Dense results
    for rank, chunk in enumerate(dense_results, start=1):
        key = get_chunk_key(chunk)
        chunk_map[key] = chunk
        dense_ranks[key] = rank
        fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

    # Score BM25 results
    for rank, chunk in enumerate(bm25_results, start=1):
        key = get_chunk_key(chunk)
        if key not in chunk_map:
            chunk_map[key] = chunk
        bm25_ranks[key] = rank
        fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (rrf_k + rank))

    # Rank fused items
    sorted_keys = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)

    fused_list = []
    for key in sorted_keys:
        chunk = chunk_map[key].copy()
        chunk["rrf_score"] = round(fused_scores[key], 6)
        chunk["dense_rank"] = dense_ranks.get(key)
        chunk["bm25_rank"] = bm25_ranks.get(key)
        chunk["has_dense"] = key in dense_ranks
        chunk["has_bm25"] = key in bm25_ranks

        # If the chunk appeared in both lists, ensure we use the real dense
        # distance (not any placeholder that may have come from BM25 side)
        if chunk["has_dense"] and "distance" in chunk_map[key]:
            real_dist = chunk_map[key].get("distance")
            # Prefer the dense candidate's distance (always a real Chroma value)
            # If chunk_map entry came from BM25 side, look for a dense entry.
            # We store dense entries first so the distance on the chunk_map entry
            # is the dense distance when the dense pass ran first.
            if real_dist is None:
                # chunk_map entry was set from BM25 side; need to re-find dense distance
                for dc in dense_results:
                    dk = get_chunk_key(dc)
                    if dk == key and dc.get("distance") is not None:
                        chunk["distance"] = dc["distance"]
                        chunk["similarity"] = dc.get("similarity")
                        break
        fused_list.append(chunk)

    return fused_list


class CrossEncoderReranker:
    """
    Lightweight local Cross-Encoder reranker.
    Loads offline weights if available, or falls back to ensemble feature scoring.
    """
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_attempted = False

    def _lazy_load(self):
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            from sentence_transformers import CrossEncoder
            try:
                self.model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                self.model = None
        except Exception:
            self.model = None

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Scores query-chunk pairs and reorders candidates."""
        if "top_k" in kwargs:
            top_n = kwargs["top_k"]

        if not candidates:
            return []

        self._lazy_load()

        if self.model is not None:
            try:
                pairs = [[query, c.get("text", "")] for c in candidates]
                scores = self.model.predict(pairs)
                for idx, score in enumerate(scores):
                    candidates[idx]["rerank_score"] = float(score)
                reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
                return reranked[:top_n]
            except Exception as e:
                print(f"[Reranker Warning] CrossEncoder inference failed: {e}")

        # Fallback: Sort by lexical overlap + semantic similarity + RRF
        query_words = set(re.findall(r"\b\w+\b", query.lower()))
        for c in candidates:
            text_words = set(re.findall(r"\b\w+\b", c.get("text", "").lower()))
            overlap = len(query_words & text_words)
            rrf = c.get("rrf_score", 0.0)
            sim = c.get("similarity") or 0.0
            c["rerank_score"] = (overlap * 2.0) + (rrf * 100.0) + sim

        reranked = sorted(candidates, key=lambda c: c.get("rerank_score", 0.0), reverse=True)
        return reranked[:top_n]


reranker_instance = CrossEncoderReranker()
_default_chroma_client = None
_default_embedding_model = None

def get_default_chroma_client():
    global _default_chroma_client
    if _default_chroma_client is None:
        _default_chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return _default_chroma_client

def get_default_embedding_model():
    global _default_embedding_model
    if _default_embedding_model is None:
        try:
            _default_embedding_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        except Exception:
            _default_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _default_embedding_model


def retrieve_hybrid_candidates(
    question: str,
    chroma_client: Optional[chromadb.PersistentClient] = None,
    embedding_model: Optional[SentenceTransformer] = None,
    top_k: int = 5,
    distance_threshold: float = 1.20,
    dense_top_n: int = 10,
    bm25_top_n: int = 10,
    use_reranker: bool = True,
    **kwargs
) -> Dict[str, Any]:
    """
    Executes advanced Hybrid Retrieval:
    1. Dense Semantic Search (ChromaDB)
    2. BM25 Keyword Search (Active Chunks)
    3. Deduplication
    4. Reciprocal Rank Fusion (RRF)
    5. Cross-Encoder Reranking
    6. Policy Priority Hierarchy Enforcement
    """
    if chroma_client is None:
        chroma_client = get_default_chroma_client()
    if embedding_model is None:
        embedding_model = get_default_embedding_model()

    if "top_k_policy" in kwargs:
        top_k = kwargs["top_k_policy"]

    query_embedding = embedding_model.encode([question])[0]

    # 1. Retrieve Active Policy Chunks
    p_col = chroma_client.get_or_create_collection("pdf_data")
    all_policy_chunks = []
    dense_policy_candidates = []

    if p_col.count() > 0:
        try:
            active_data = p_col.get(
                where={"status": "active"},
                include=["documents", "metadatas"]
            )
            for i in range(len(active_data.get("ids", []))):
                all_policy_chunks.append({
                    "id": active_data["ids"][i],
                    "text": active_data["documents"][i],
                    "metadata": active_data["metadatas"][i] or {},
                    "source_type": "policy",
                    "type": "policy"
                })
        except Exception as e:
            print(f"[Hybrid Warning] Fetching active policy chunks failed: {e}")

        # Dense Query
        try:
            p_res = p_col.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=min(dense_top_n, p_col.count()),
                where={"status": "active"},
                include=["documents", "metadatas", "distances"]
            )
            p_docs = p_res.get("documents", [[]])[0]
            p_metas = p_res.get("metadatas", [[]])[0]
            p_dists = p_res.get("distances", [[]])[0]

            for i in range(len(p_docs)):
                dist = p_dists[i]
                sim = max(0.0, min(1.0, round(1.0 - (dist / 2.0), 4)))
                dense_policy_candidates.append({
                    "text": p_docs[i],
                    "metadata": p_metas[i] or {},
                    "distance": dist,
                    "similarity": sim,
                    "source_type": "policy",
                    "type": "policy"
                })
        except Exception as e:
            print(f"[Hybrid Warning] Dense policy query failed: {e}")

    # BM25 Search over active policy chunks
    bm25_policy_candidates = []
    if all_policy_chunks:
        bm25_policy_index = BM25Index(all_policy_chunks)
        bm25_res = bm25_policy_index.search(question, top_k=bm25_top_n)
        for chunk in bm25_res:
            bm25_policy_candidates.append({
                "id": chunk.get("id", ""),
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "bm25_score": chunk.get("score", 0.0),
                # BM25-only: no real semantic distance known
                "distance": None,
                "similarity": None,
                "has_dense": False,
                "has_bm25": True,
                "source_type": "policy",
                "type": "policy"
            })

    # Fuse Policy Chunks
    dense_policy_deduped = deduplicate_chunks(dense_policy_candidates)
    bm25_policy_deduped = deduplicate_chunks(bm25_policy_candidates)
    fused_policy = reciprocal_rank_fusion(dense_policy_deduped, bm25_policy_deduped)

    # 2. Retrieve Approved HR Knowledge Chunks
    k_col = chroma_client.get_or_create_collection("approved_hr_knowledge")
    all_knowledge_chunks = []
    dense_knowledge_candidates = []

    if k_col.count() > 0:
        try:
            k_active_data = k_col.get(
                where={"status": "approved"},
                include=["documents", "metadatas"]
            )
            for i in range(len(k_active_data.get("ids", []))):
                meta = k_active_data["metadatas"][i] or {}
                if meta.get("knowledge_type") in ("general_policy", "general_hr_information"):
                    all_knowledge_chunks.append({
                        "id": k_active_data["ids"][i],
                        "text": k_active_data["documents"][i],
                        "metadata": meta,
                        "source_type": "hr_knowledge",
                        "type": "hr_knowledge"
                    })
        except Exception as e:
            print(f"[Hybrid Warning] Fetching active HR knowledge failed: {e}")

        # Dense Query
        try:
            k_res = k_col.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=min(dense_top_n, k_col.count()),
                where={"status": "approved"},
                include=["documents", "metadatas", "distances"]
            )
            k_docs = k_res.get("documents", [[]])[0]
            k_metas = k_res.get("metadatas", [[]])[0]
            k_dists = k_res.get("distances", [[]])[0]

            for i in range(len(k_docs)):
                meta = k_metas[i] or {}
                if meta.get("knowledge_type") not in ("general_policy", "general_hr_information"):
                    continue
                dist = k_dists[i]
                sim = max(0.0, min(1.0, round(1.0 - (dist / 2.0), 4)))
                dense_knowledge_candidates.append({
                    "text": k_docs[i],
                    "metadata": meta,
                    "distance": dist,
                    "similarity": sim,
                    "source_type": "hr_knowledge",
                    "type": "hr_knowledge"
                })
        except Exception as e:
            print(f"[Hybrid Warning] Dense HR knowledge query failed: {e}")

    # BM25 Search over approved knowledge chunks
    bm25_knowledge_candidates = []
    if all_knowledge_chunks:
        bm25_k_index = BM25Index(all_knowledge_chunks)
        bm25_k_res = bm25_k_index.search(question, top_k=bm25_top_n)
        for chunk in bm25_k_res:
            bm25_knowledge_candidates.append({
                "id": chunk.get("id", ""),
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "bm25_score": chunk.get("score", 0.0),
                # BM25-only: no real semantic distance known
                "distance": None,
                "similarity": None,
                "has_dense": False,
                "has_bm25": True,
                "source_type": "hr_knowledge",
                "type": "hr_knowledge"
            })

    # Fuse HR Knowledge Chunks
    dense_k_deduped = deduplicate_chunks(dense_knowledge_candidates)
    bm25_k_deduped = deduplicate_chunks(bm25_knowledge_candidates)
    fused_knowledge = reciprocal_rank_fusion(dense_k_deduped, bm25_k_deduped)

    # 3. Rerank
    top_k_hr = kwargs.get("top_k_hr", 3)
    if use_reranker:
        reranked_policy = reranker_instance.rerank(question, fused_policy, top_n=top_k)
        reranked_knowledge = reranker_instance.rerank(question, fused_knowledge, top_n=top_k_hr)
    else:
        reranked_policy = fused_policy[:top_k]
        reranked_knowledge = fused_knowledge[:top_k_hr]

    # 4. Relevance filtering — each candidate is evaluated on the signals it actually has.
    #
    # has_dense only  → pass if distance <= threshold  (real semantic similarity confirmed)
    # has_bm25 only   → pass if bm25_score >= min_score (keyword evidence, no semantic check)
    # has_dense+bm25  → pass if EITHER condition holds  (both signals available, more lenient)
    #
    # This prevents the previous bug where dense-only candidates with bm25_score=0.0 were
    # incorrectly rejected by the AND filter.

    def _is_relevant(c: Dict[str, Any]) -> bool:
        has_dense = c.get("has_dense", c.get("dense_rank") is not None)
        has_bm25  = c.get("has_bm25",  c.get("bm25_rank")  is not None)
        dist      = c.get("distance")  # None means unknown (BM25-only)
        bm25_score = c.get("bm25_score", 0.0)

        dense_ok = (dist is not None) and (dist <= distance_threshold)
        bm25_ok  = bm25_score >= RAG_MIN_RELEVANCE_SCORE

        if has_dense and has_bm25:
            return dense_ok or bm25_ok   # Either signal is enough
        elif has_dense:
            return dense_ok              # Only semantic evidence available
        elif has_bm25:
            return bm25_ok              # Only keyword evidence available
        else:
            return False                 # No evidence at all (should not happen)

    valid_policy = [c for c in reranked_policy if _is_relevant(c)]
    valid_knowledge = [c for c in reranked_knowledge if _is_relevant(c)]

    # Ensure all surviving candidates have a usable similarity score.
    # BM25-only candidates that passed have no real distance; give them a
    # conservative similarity of 0.5 rather than None (avoids max() errors downstream).
    for c in valid_policy + valid_knowledge:
        if c.get("similarity") is None:
            c["similarity"] = 0.5

    # Enforce Policy Priority: Official active policies ALWAYS come first
    final_candidates = valid_policy + valid_knowledge
    status = "answered" if final_candidates else "insufficient_context"

    # Make result act like a list of candidates or dict
    return {
        "status": status,
        "candidates": final_candidates[:top_k],
        "policy_candidates": valid_policy,
        "knowledge_candidates": valid_knowledge,
        "dense_policy_count": len(dense_policy_candidates),
        "bm25_policy_count": len(bm25_policy_candidates),
        "dense_knowledge_count": len(dense_knowledge_candidates),
        "bm25_knowledge_count": len(bm25_knowledge_candidates)
    }
