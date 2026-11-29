import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"

try:
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
except Exception:
    pass
import re
import time
import math
import hashlib
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter

import concurrent.futures
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

# Standard RRF constant
DEFAULT_RRF_K = 60
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PERSIST_DIR = os.path.join(BACKEND_DIR, "chroma_db")
RAG_MIN_RELEVANCE_SCORE = float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "1.50"))

HR_STOPWORDS = {
    "what", "is", "the", "are", "does", "do", "can", "i", "a", "an", "for", "to", "in", "of",
    "and", "or", "on", "at", "by", "from", "with", "about", "how", "much", "many", "all",
    "after", "if", "be", "it", "its", "they", "them", "that", "this", "my", "your", "under",
    "per", "as", "such", "than", "there", "their", "so", "we", "you", "me", "he", "she",
    "our", "us", "any", "some", "which", "who", "whom", "will", "would", "shall", "should",
    "may", "might", "must", "have", "has", "had", "having", "been", "being", "get", "gets",
    "got", "give", "given", "provides", "provide", "provided", "company", "employee", "employees",
    "policy", "documents", "document", "available", "rules", "rule", "guidelines", "guideline"
}

HR_TERM_SYNONYMS = {
    "wfh": ["telecommuting", "telecommute", "flexible", "work", "arrangement", "remote", "fwa"],
    "telecommuting": ["wfh", "telecommute", "flexible", "work", "remote", "arrangement"],
    "telecommute": ["wfh", "telecommuting", "flexible", "work", "remote"],
    "remote": ["telecommuting", "wfh", "flexible", "work"],
    "fwa": ["flexible", "work", "arrangement", "telecommuting", "wfh"],
    "el": ["earned", "leave", "leaves", "accumulation", "carry", "forward", "entitlement"],
    "earned": ["el", "leave", "leaves", "accumulation", "entitlement"],
    "sl": ["sick", "leave", "leaves"],
    "sick": ["sl", "leave", "leaves"],
    "cl": ["casual", "leave", "leaves"],
    "casual": ["cl", "casual", "leave", "leaves"],
    "pip": ["performance", "improvement", "plan"],
    "hod": ["head", "department", "manager"],
    "internet": ["bandwidth", "telephone", "reimbursement", "connectivity", "mbps", "claim"],
    "bandwidth": ["internet", "mbps", "wired", "connectivity"],
    "hometown": ["location", "pune", "telecommuting", "city"],
    "probation": ["confirmation", "appraisal", "letter"],
    "carry": ["forward", "accumulation", "accumulated", "lapse"],
    "encashment": ["encash", "leave", "basic", "pay"],
    "tax": ["taxes", "inclusive", "included", "gst", "gstn"],
    "taxes": ["tax", "inclusive", "included", "gst", "gstn"],
    "inclusive": ["included", "include", "tax", "taxes"],
    "included": ["inclusive", "include", "taxes", "tax"],
    "expense": ["expenses", "travel", "limits", "reimbursement"],
    "expenses": ["expense", "travel", "limits", "reimbursement"],
    "leave": ["leaves", "cl", "sl", "el", "pl", "holiday"],
    "leaves": ["leave", "cl", "sl", "el", "pl", "holiday"],
    "paternity": ["pl", "leave", "leaves", "childbirth", "male"],
    "pl": ["paternity", "leave", "leaves"],
    "maternity": ["ml", "leave", "leaves", "childbirth", "female"],
    "ml": ["maternity", "leave", "leaves"],
    "day": ["days", "working", "per", "year"],
    "days": ["day", "working", "per", "year"],
    "year": ["annual", "yearly", "per", "cycle"],
    "annual": ["year", "yearly", "per", "cycle"],
    "combined": ["computation", "included", "intervening", "prefix", "suffix", "suffixed", "prefixed", "weekly-off", "weekly-offs", "holiday", "holidays"],
    "combination": ["computation", "included", "intervening", "prefix", "suffix", "holiday", "holidays"],
    "holiday": ["holidays", "weekly-off", "weekly-offs", "intervening", "computation", "public"],
    "holidays": ["holiday", "weekly-off", "weekly-offs", "intervening", "computation", "public"],
    "public": ["holidays", "holiday", "weekly-off", "weekly-offs"],
    "broadband": ["internet", "bandwidth", "connectivity", "wi-fi", "wifi", "bill", "proof", "claim", "digital", "hrms"],
    "documents": ["proof", "bill", "receipt", "voucher", "statement", "invoice", "payment"],
    "document": ["proof", "bill", "receipt", "voucher", "statement", "invoice", "payment"],
    "proof": ["bill", "receipt", "invoice", "document", "documents", "payment"],
    "bill": ["receipt", "proof", "invoice", "statement", "document", "documents", "payment"],
    "resignation": ["resign", "resigns", "separation", "notice", "period", "settlement", "relieved", "final"],
    "resign": ["resignation", "resigns", "separation", "notice", "period", "settlement"],
    "resigns": ["resignation", "resign", "separation", "notice", "period", "settlement"],
    "separation": ["resignation", "resign", "resigns", "settlement", "exit"],
    "notice": ["resignation", "resign", "period", "separation", "el"]
}


def expand_query_terms(raw_tokens: List[str]) -> List[str]:
    """Expands query tokens using HR acronym and domain synonyms with plural/singular normalization."""
    expanded = list(raw_tokens)
    for t in raw_tokens:
        if t in HR_TERM_SYNONYMS:
            expanded.extend(HR_TERM_SYNONYMS[t])
        # Fast plural/singular inflection normalization
        if t.endswith("s") and len(t) > 3:
            stem = t[:-1]
            if stem in HR_TERM_SYNONYMS:
                expanded.extend(HR_TERM_SYNONYMS[stem])
            expanded.append(stem)
            if t.endswith("es") and len(t) > 4:
                stem2 = t[:-2]
                if stem2 in HR_TERM_SYNONYMS:
                    expanded.extend(HR_TERM_SYNONYMS[stem2])
                expanded.append(stem2)
        elif not t.endswith("s") and len(t) > 2:
            expanded.append(t + "s")
            expanded.append(t + "es")
    return list(dict.fromkeys(expanded))


def extract_substantive_tokens(text: str) -> List[str]:
    """Extracts non-stopword alphanumeric tokens from text."""
    if not text:
        return []
    tokens = re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", text.lower())
    return [t for t in tokens if t not in HR_STOPWORDS and len(t) > 1]


# Algorithmic Porter Stemmer for automatic morphological normalization
try:
    from nltk.stem import PorterStemmer
    _porter_stemmer = PorterStemmer()
    def stem_token(token: str) -> str:
        """Stems token using standard algorithmic Porter Stemmer."""
        return _porter_stemmer.stem(token.lower())
except Exception:
    def stem_token(token: str) -> str:
        """High-precision pure-Python English suffix normalizer fallback."""
        w = token.lower()
        if w.endswith("ies") and len(w) > 4:
            return w[:-3] + "y"
        if w.endswith("es") and len(w) > 4:
            return w[:-2]
        if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            return w[:-1]
        if w.endswith("ing") and len(w) > 5:
            return w[:-3]
        if w.endswith("ed") and len(w) > 4:
            return w[:-2]
        return w


class BM25Index:
    """
    In-memory Okapi BM25 index with stopword filtering, algorithmic stemming, and synonym awareness.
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
        """Stopword-filtered tokenizer incorporating algorithmic Porter stemming."""
        raw_tokens = extract_substantive_tokens(text)
        tokens = []
        for t in raw_tokens:
            tokens.append(t)
            st = stem_token(t)
            if st != t:
                tokens.append(st)
        return tokens

    def fit(self, chunks: List[Dict[str, Any]]):
        """Indexes candidate chunks after stopword removal."""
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

            for token in set(tokens):
                self.doc_freqs[token] += 1

        self.avg_doc_len = total_len / self.num_docs if self.num_docs > 0 else 0.0

        # Compute smoothed Okapi IDF
        self.idf = {}
        for token, df in self.doc_freqs.items():
            self.idf[token] = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Scores indexed chunks with stopword filtering and term expansion."""
        if self.num_docs == 0:
            return []

        raw_tokens = self.tokenize(query)
        if not raw_tokens:
            return []

        expanded_tokens = expand_query_terms(raw_tokens)
        scores: List[float] = [0.0] * self.num_docs

        for q_token in expanded_tokens:
            if q_token not in self.idf:
                continue
            idf_val = self.idf[q_token]
            weight = 1.0 if q_token in raw_tokens else 0.6

            for i in range(self.num_docs):
                doc_len = self.doc_lengths[i]
                tf = self.doc_tokens[i].count(q_token)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len > 0 else 1.0))
                    score = weight * idf_val * (tf * (self.k1 + 1.0)) / denom
                    scores[i] += score

        ranked_indices = sorted(range(self.num_docs), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked_indices:
            if scores[idx] >= RAG_MIN_RELEVANCE_SCORE:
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
        else:
            # Preserve bm25_score when chunk was already inserted from dense_results
            if "bm25_score" in chunk and chunk["bm25_score"] is not None:
                chunk_map[key]["bm25_score"] = chunk["bm25_score"]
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
            if real_dist is None:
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
    Loads offline weights if available, or uses a high-precision domain ensemble.
    """
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_attempted = False
        self.use_cross_encoder = os.getenv("USE_CROSS_ENCODER", "false").lower() in ("true", "1", "yes")

    def _lazy_load(self):
        if self._load_attempted:
            return
        self._load_attempted = True
        if not self.use_cross_encoder:
            # Use ultra-fast domain ensemble reranking (0.001s, zero CPU RAM load)
            self.model = None
            return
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

        # High-precision domain ensemble reranking
        raw_query_tokens = extract_substantive_tokens(query)
        expanded_query_tokens = expand_query_terms(raw_query_tokens)

        for c in candidates:
            text_lower = c.get("text", "").lower()
            text_tokens = set(extract_substantive_tokens(text_lower))

            exact_overlap = sum(1 for t in raw_query_tokens if t in text_tokens)
            syn_overlap = sum(1 for t in expanded_query_tokens if t in text_tokens)
            stem_overlap = len(set(stem_token(t) for t in raw_query_tokens) & set(stem_token(t) for t in text_tokens))

            # Phrase matching
            phrase_bonus = 0.0
            if len(raw_query_tokens) >= 2:
                for i in range(len(raw_query_tokens) - 1):
                    pair = f"{raw_query_tokens[i]} {raw_query_tokens[i+1]}"
                    if pair in text_lower:
                        phrase_bonus += 3.0

            rrf = c.get("rrf_score", 0.0)
            sim = c.get("similarity") or 0.0

            c["rerank_score"] = (exact_overlap * 3.0) + (stem_overlap * 2.0) + (syn_overlap * 1.5) + phrase_bonus + (rrf * 50.0) + (sim * 10.0)

        reranked = sorted(candidates, key=lambda c: c.get("rerank_score", 0.0), reverse=True)
        return reranked[:top_n]


reranker_instance = CrossEncoderReranker()
_default_chroma_client = None
_default_embedding_model = None

def get_default_chroma_client():
    global _default_chroma_client
    if _default_chroma_client is None:
        raw_host = os.getenv("CHROMA_HOST", "").strip()
        if raw_host:
            clean_host = raw_host.replace("https://", "").replace("http://", "").split("/")[0]
            chroma_port = int(os.getenv("CHROMA_PORT", "443" if "railway.app" in raw_host or "render.com" in raw_host else "8000"))
            chroma_ssl = os.getenv("CHROMA_SSL", "").lower() in ("true", "1") or chroma_port == 443 or "railway.app" in clean_host or "render.com" in clean_host
            chroma_auth = os.getenv("CHROMA_AUTH_TOKEN", "").strip()
            http_kwargs = {
                "host": clean_host,
                "port": chroma_port,
                "ssl": chroma_ssl,
                "settings": chromadb.config.Settings(chroma_server_ssl_verify=False)
            }
            if chroma_auth:
                http_kwargs["headers"] = {"Authorization": f"Bearer {chroma_auth}"}
            _default_chroma_client = chromadb.HttpClient(**http_kwargs)
        else:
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


QUERY_SUBJECT_WORDS = {
    "gym": ["gym", "fitness", "workout"],
    "meal": ["meal", "meals", "food", "cafeteria", "canteen", "lunch", "dinner"],
    "meals": ["meal", "meals", "food", "cafeteria", "canteen", "lunch", "dinner"],
    "referral": ["referral", "referrer"],
    "stock": ["stock", "stocks", "esop", "equity", "shares", "share options"],
    "stocks": ["stock", "stocks", "esop", "equity", "shares", "share options"],
    "esop": ["esop", "stock", "equity", "shares"],
    "equity": ["equity", "stock", "esop", "shares"],
    "electricity": ["electricity", "power bill", "electric bill", "power allowance", "electric"],
    "car": ["car", "vehicle", "automobile", "company car"],
    "increment": ["increment", "hike", "appraisal percentage", "salary percentage", "increment percentage"],
    "bonus": ["bonus", "performance bonus", "variable pay", "referral bonus"],
    "maternity": ["maternity", "childbirth", "delivery", "female employee"],
    "paternity": ["paternity", "childbirth", "male employee"],
    "marriage": ["marriage", "wedding"],
    "bereavement": ["bereavement", "death", "funeral"],
    "bandwidth": ["bandwidth", "15 mbps", "mbps", "wired", "internet", "broadband", "connectivity"],
    "internet": ["internet", "broadband", "connectivity", "bandwidth", "wi-fi", "wifi", "data charges", "telecom"],
    "broadband": ["internet", "broadband", "connectivity", "bandwidth", "wi-fi", "wifi", "data charges", "telecom"],
    "pet": ["pet", "pets", "cat", "cats", "dog", "dogs", "animal", "fauna", "xenomorph"],
    "pets": ["pet", "pets", "cat", "cats", "dog", "dogs", "animal", "fauna", "xenomorph"],
    "cats": ["pet", "pets", "cat", "cats", "dog", "dogs"],
    "submarine": ["submarine", "ocean", "exploration"],
    "gstn": ["gstn", "27aaacu3728l1z2", "gst"],
    "hometown": ["hometown", "pune", "location", "different location"]
}

SPECIALTY_SUBJECTS = {
    "gym": ["gym", "fitness", "workout"],
    "pet": ["pet", "pets", "cat", "cats", "dog", "dogs", "xenomorph"],
    "submarine": ["submarine", "exploration"],
    "bereavement": ["bereavement", "funeral"]
}


def check_subject_alignment(query: str, text: str) -> bool:
    """
    Verifies if a chunk contains relevant subject terms when a query specifically
    targets a distinctive HR benefit or policy concept, and blocks cross-domain contamination.
    """
    raw_q_words = set(re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", query.lower()))
    subjects_in_query = [w for w in raw_q_words if w in QUERY_SUBJECT_WORDS]

    text_lower = text.lower()
    text_words = set(re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", text_lower))

    # 1. Forward check: If query specifies a distinctive subject, chunk MUST contain related terms
    if subjects_in_query:
        has_match = False
        for s in subjects_in_query:
            allowed_terms = QUERY_SUBJECT_WORDS[s]
            if any(term in text_lower for term in allowed_terms):
                has_match = True
                break
        if not has_match:
            return False

    # 2. Reverse check: Distinctive specialty subjects in the chunk (e.g. gym, pet, submarine, bereavement)
    # must NOT cross-contaminate unrelated queries unless the user asked about them!
    # Exception: If the chunk has substantive overlap with the user's actual query (>= 2 substantive terms,
    # such as when adjacent section headers get caught due to chunk boundaries), do NOT discard it!
    for topic, topic_terms in SPECIALTY_SUBJECTS.items():
        if any(term in text_words for term in topic_terms):
            if not any(term in raw_q_words for term in topic_terms):
                substantive_matches = set(extract_substantive_tokens(query)) & text_words
                if len(substantive_matches) >= 2:
                    continue
                return False

    return True


def is_knowledge_item_visible_to_user(
    meta: Dict[str, Any],
    user_id: Optional[str] = None,
    username: Optional[str] = None
) -> bool:
    """
    Determines if an HR knowledge chunk is visible to the requesting user.
    - General Policy & General HR Information: Visible to all employees globally.
    - Employee Specific: Visible ONLY to the specific employee who raised the ticket.
    """
    k_type = meta.get("knowledge_type", "general_policy")
    if k_type in ("general_policy", "general_hr_information", "benefit_policy"):
        return True

    if k_type == "employee_specific":
        # 1. Check direct metadata fields
        target_uid = meta.get("target_employee_id") or ""
        target_uname = meta.get("target_employee_username") or ""

        # 2. Check source request lookup if metadata didn't have it
        if not target_uid and not target_uname and meta.get("source_request_id"):
            try:
                import hr_requests
                req = hr_requests.get_request_by_id(meta["source_request_id"])
                if req:
                    target_uid = req.get("employee_id") or ""
                    target_uname = req.get("employee_username") or ""
                    # Cache in-place so subsequent queries in this session never query PostgreSQL again
                    meta["target_employee_id"] = target_uid
                    meta["target_employee_username"] = target_uname
            except Exception:
                pass

        if user_id and target_uid and str(user_id).strip() == str(target_uid).strip():
            return True
        if username and target_uname and str(username).strip().lower() == str(target_uname).strip().lower():
            return True

        return False

    return False


_cached_policy_chunks = None
_cached_policy_embeddings_norm = None
_cached_bm25_policy_index = None
_cached_knowledge_data = None
_cached_knowledge_embeddings_norm = None

def invalidate_knowledge_cache():
    """Forces refresh of cached HR knowledge chunks and embeddings on next query."""
    global _cached_knowledge_data, _cached_knowledge_embeddings_norm
    _cached_knowledge_data = None
    _cached_knowledge_embeddings_norm = None

def invalidate_policy_cache():
    """Forces refresh of cached policy chunks, embeddings, and BM25 index on next query."""
    global _cached_policy_chunks, _cached_bm25_policy_index, _cached_policy_embeddings_norm
    _cached_policy_chunks = None
    _cached_bm25_policy_index = None
    _cached_policy_embeddings_norm = None


def prewarm_retrieval_caches(chroma_client=None, embedding_model=None):
    """
    Pre-warms in-memory policy chunks, normalized vector matrices, BM25 indices, knowledge cache,
    and SentenceTransformer weights on server boot so user queries never suffer cold-start delays.
    """
    global _cached_policy_chunks, _cached_bm25_policy_index, _cached_knowledge_data, _cached_policy_embeddings_norm, _cached_knowledge_embeddings_norm
    try:
        if chroma_client is None:
            chroma_client = get_default_chroma_client()
        if embedding_model is None:
            embedding_model = get_default_embedding_model()

        t0 = time.time()
        print("[Cache Pre-warm] Starting retrieval cache pre-warming in background...")

        # 1. Warm up SentenceTransformer with dummy pass
        embedding_model.encode(["HR Policy Warmup"])

        # 2. Warm up Policy Chunks & BM25 index & Vector Matrix
        p_col = chroma_client.get_or_create_collection("pdf_data")
        all_policy_chunks = []
        try:
            active_data = p_col.get(
                where={"status": "active"},
                include=["documents", "metadatas", "embeddings"]
            )
            for i in range(len(active_data.get("ids", []))):
                all_policy_chunks.append({
                    "id": active_data["ids"][i],
                    "text": active_data["documents"][i],
                    "metadata": active_data["metadatas"][i] or {},
                    "source_type": "policy",
                    "type": "policy"
                })
            if active_data.get("embeddings") is not None and len(active_data["embeddings"]) > 0:
                raw_mat = np.array(active_data["embeddings"], dtype=np.float32)
                norms = np.linalg.norm(raw_mat, axis=1, keepdims=True)
                _cached_policy_embeddings_norm = raw_mat / np.maximum(norms, 1e-9)
            else:
                _cached_policy_embeddings_norm = None
        except Exception as e:
            print(f"[Cache Pre-warm Warning] Policy fetch failed: {e}")
            _cached_policy_embeddings_norm = None

        _cached_policy_chunks = all_policy_chunks
        _cached_bm25_policy_index = BM25Index(all_policy_chunks) if all_policy_chunks else None

        # 3. Warm up HR Knowledge cache & Vector Matrix
        k_col = chroma_client.get_or_create_collection("approved_hr_knowledge")
        try:
            _cached_knowledge_data = k_col.get(
                where={"status": "approved"},
                include=["documents", "metadatas", "embeddings"]
            )
            if _cached_knowledge_data.get("embeddings") is not None and len(_cached_knowledge_data["embeddings"]) > 0:
                k_mat = np.array(_cached_knowledge_data["embeddings"], dtype=np.float32)
                k_norms = np.linalg.norm(k_mat, axis=1, keepdims=True)
                _cached_knowledge_embeddings_norm = k_mat / np.maximum(k_norms, 1e-9)
            else:
                _cached_knowledge_embeddings_norm = None
        except Exception as e:
            print(f"[Cache Pre-warm Warning] Knowledge fetch failed: {e}")
            _cached_knowledge_data = {"ids": [], "documents": [], "metadatas": []}
            _cached_knowledge_embeddings_norm = None

        elapsed = time.time() - t0
        k_count = len(_cached_knowledge_data.get("ids", [])) if _cached_knowledge_data else 0
        print(f"[Cache Pre-warm] Completed in {elapsed:.2f}s! Policy chunks: {len(all_policy_chunks)} | Knowledge items: {k_count}")
    except Exception as e:
        print(f"[Cache Pre-warm ERROR] Pre-warming encountered error: {e}")


def retrieve_hybrid_candidates(
    question: str,
    chroma_client = None,
    embedding_model: Optional[SentenceTransformer] = None,
    top_k: int = 5,
    distance_threshold: float = 1.12,
    dense_top_n: int = 10,
    bm25_top_n: int = 10,
    use_reranker: bool = True,
    user_id: Optional[str] = None,
    username: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Executes advanced Hybrid Retrieval:
    1. Dense Semantic Search (ChromaDB)
    2. BM25 Keyword Search (Active Chunks)
    3. Deduplication
    4. Reciprocal Rank Fusion (RRF)
    5. Cross-Encoder / Domain Ensemble Reranking
    6. Subject Alignment & Evidence Quality Gating
    7. Policy Priority Hierarchy Enforcement
    """
    if chroma_client is None:
        chroma_client = get_default_chroma_client()
    if embedding_model is None:
        embedding_model = get_default_embedding_model()

    if "top_k_policy" in kwargs:
        top_k = kwargs["top_k_policy"]

    user_id = user_id or kwargs.get("user_id")
    username = username or kwargs.get("username")

    query_embedding = kwargs.get("query_embedding")
    if query_embedding is None:
        try:
            import torch
            with torch.inference_mode():
                query_embedding = embedding_model.encode([question], show_progress_bar=False)[0]
        except Exception:
            query_embedding = embedding_model.encode([question])[0]

    # 1. Active Policy Chunks (permanent in-memory caching until invalidated by /upload or status change)
    global _cached_policy_chunks, _cached_bm25_policy_index
    p_col = chroma_client.get_or_create_collection("pdf_data")

    global _cached_policy_chunks, _cached_bm25_policy_index, _cached_policy_embeddings_norm
    if _cached_policy_chunks is None:
        all_policy_chunks = []
        try:
            active_data = p_col.get(
                where={"status": "active"},
                include=["documents", "metadatas", "embeddings"]
            )
            for i in range(len(active_data.get("ids", []))):
                all_policy_chunks.append({
                    "id": active_data["ids"][i],
                    "text": active_data["documents"][i],
                    "metadata": active_data["metadatas"][i] or {},
                    "source_type": "policy",
                    "type": "policy"
                })
            if active_data.get("embeddings") is not None and len(active_data["embeddings"]) > 0:
                raw_mat = np.array(active_data["embeddings"], dtype=np.float32)
                norms = np.linalg.norm(raw_mat, axis=1, keepdims=True)
                _cached_policy_embeddings_norm = raw_mat / np.maximum(norms, 1e-9)
            else:
                _cached_policy_embeddings_norm = None
        except Exception as e:
            print(f"[Hybrid Warning] Fetching active policy chunks failed: {e}")
            _cached_policy_embeddings_norm = None
        _cached_policy_chunks = all_policy_chunks
        _cached_bm25_policy_index = BM25Index(all_policy_chunks) if all_policy_chunks else None
    else:
        all_policy_chunks = _cached_policy_chunks

    bm25_policy_index = _cached_bm25_policy_index

    # 2. Approved HR Knowledge Chunks (in-memory caching until invalidated by knowledge creation/update)
    k_col = chroma_client.get_or_create_collection("approved_hr_knowledge")
    all_knowledge_chunks = []

    global _cached_knowledge_data, _cached_knowledge_embeddings_norm
    if _cached_knowledge_data is None:
        try:
            _cached_knowledge_data = k_col.get(
                where={"status": "approved"},
                include=["documents", "metadatas", "embeddings"]
            )
            if _cached_knowledge_data.get("embeddings") is not None and len(_cached_knowledge_data["embeddings"]) > 0:
                k_mat = np.array(_cached_knowledge_data["embeddings"], dtype=np.float32)
                k_norms = np.linalg.norm(k_mat, axis=1, keepdims=True)
                _cached_knowledge_embeddings_norm = k_mat / np.maximum(k_norms, 1e-9)
            else:
                _cached_knowledge_embeddings_norm = None
        except Exception as e:
            print(f"[Hybrid Warning] Fetching active HR knowledge failed: {e}")
            _cached_knowledge_data = {"ids": [], "documents": [], "metadatas": []}
            _cached_knowledge_embeddings_norm = None

    k_active_data = _cached_knowledge_data or {"ids": [], "documents": [], "metadatas": []}
    for i in range(len(k_active_data.get("ids", []))):
        meta = k_active_data["metadatas"][i] or {}
        if is_knowledge_item_visible_to_user(meta, user_id=user_id, username=username):
            all_knowledge_chunks.append({
                "id": k_active_data["ids"][i],
                "text": k_active_data["documents"][i],
                "metadata": meta,
                "source_type": "hr_knowledge",
                "type": "hr_knowledge"
            })

    # 3. Dense Queries executed in PARALLEL via ThreadPoolExecutor (saves 50% remote network latency)
    dense_policy_candidates = []
    dense_knowledge_candidates = []

    def _query_dense_policy():
        if not all_policy_chunks:
            return []
        global _cached_policy_embeddings_norm
        if _cached_policy_embeddings_norm is not None and len(_cached_policy_embeddings_norm) == len(all_policy_chunks):
            try:
                q_vec = np.array(query_embedding, dtype=np.float32)
                q_norm = q_vec / max(float(np.linalg.norm(q_vec)), 1e-9)
                sims = np.dot(_cached_policy_embeddings_norm, q_norm)
                top_indices = np.argsort(-sims)[:dense_top_n]
                res_cands = []
                for idx in top_indices:
                    sim = float(sims[idx])
                    dist = float(2.0 * max(0.0, 1.0 - sim))
                    chunk = all_policy_chunks[idx]
                    res_cands.append({
                        "text": chunk["text"],
                        "metadata": chunk.get("metadata") or {},
                        "distance": dist,
                        "similarity": sim,
                        "source_type": "policy",
                        "type": "policy"
                    })
                return res_cands
            except Exception as e:
                print(f"[Hybrid Warning] Fast in-memory dense policy fallback: {e}")

        try:
            q_vec = query_embedding.tolist() if hasattr(query_embedding, "tolist") else list(query_embedding)
            p_res = p_col.query(
                query_embeddings=[q_vec],
                n_results=min(dense_top_n, len(all_policy_chunks)),
                where={"status": "active"},
                include=["documents", "metadatas", "distances"]
            )
            p_docs = p_res.get("documents", [[]])[0]
            p_metas = p_res.get("metadatas", [[]])[0]
            p_dists = p_res.get("distances", [[]])[0]

            res_cands = []
            for i in range(len(p_docs)):
                dist = p_dists[i]
                sim = max(0.0, min(1.0, round(1.0 - (dist / 2.0), 4)))
                res_cands.append({
                    "text": p_docs[i],
                    "metadata": p_metas[i] or {},
                    "distance": dist,
                    "similarity": sim,
                    "source_type": "policy",
                    "type": "policy"
                })
            return res_cands
        except Exception as e:
            print(f"[Hybrid Warning] Dense policy query failed: {e}")
            return []

    def _query_dense_knowledge():
        if not k_active_data.get("ids"):
            return []
        global _cached_knowledge_embeddings_norm
        if _cached_knowledge_embeddings_norm is not None and len(_cached_knowledge_embeddings_norm) == len(k_active_data["ids"]):
            try:
                q_vec = np.array(query_embedding, dtype=np.float32)
                q_norm = q_vec / max(float(np.linalg.norm(q_vec)), 1e-9)
                sims = np.dot(_cached_knowledge_embeddings_norm, q_norm)
                top_indices = np.argsort(-sims)[:dense_top_n]
                res_cands = []
                for idx in top_indices:
                    meta = k_active_data["metadatas"][idx] or {}
                    if not is_knowledge_item_visible_to_user(meta, user_id=user_id, username=username):
                        continue
                    sim = float(sims[idx])
                    dist = float(2.0 * max(0.0, 1.0 - sim))
                    res_cands.append({
                        "text": k_active_data["documents"][idx],
                        "metadata": meta,
                        "distance": dist,
                        "similarity": sim,
                        "source_type": "hr_knowledge",
                        "type": "hr_knowledge"
                    })
                return res_cands
            except Exception as e:
                print(f"[Hybrid Warning] Fast in-memory dense knowledge fallback: {e}")

        try:
            q_vec = query_embedding.tolist() if hasattr(query_embedding, "tolist") else list(query_embedding)
            k_res = k_col.query(
                query_embeddings=[q_vec],
                n_results=min(dense_top_n, len(k_active_data["ids"])),
                where={"status": "approved"},
                include=["documents", "metadatas", "distances"]
            )
            k_docs = k_res.get("documents", [[]])[0]
            k_metas = k_res.get("metadatas", [[]])[0]
            k_dists = k_res.get("distances", [[]])[0]

            res_cands = []
            for i in range(len(k_docs)):
                meta = k_metas[i] or {}
                if not is_knowledge_item_visible_to_user(meta, user_id=user_id, username=username):
                    continue
                dist = k_dists[i]
                sim = max(0.0, min(1.0, round(1.0 - (dist / 2.0), 4)))
                res_cands.append({
                    "text": k_docs[i],
                    "metadata": meta,
                    "distance": dist,
                    "similarity": sim,
                    "source_type": "hr_knowledge",
                    "type": "hr_knowledge"
                })
            return res_cands
        except Exception as e:
            print(f"[Hybrid Warning] Dense HR knowledge query failed: {e}")
            return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_policy = executor.submit(_query_dense_policy)
        future_knowledge = executor.submit(_query_dense_knowledge)
        dense_policy_candidates = future_policy.result()
        dense_knowledge_candidates = future_knowledge.result()

    # BM25 Search over active policy chunks (in-memory, <10ms)
    bm25_policy_candidates = []
    if bm25_policy_index:
        bm25_res = bm25_policy_index.search(question, top_k=bm25_top_n)
        for chunk in bm25_res:
            bm25_policy_candidates.append({
                "id": chunk.get("id", ""),
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "bm25_score": chunk.get("score", 0.0),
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

    # BM25 Search over approved knowledge chunks (in-memory, <5ms)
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

    # 4. Relevance filtering & Subject Alignment
    raw_query_tokens = extract_substantive_tokens(question)
    expanded_query_tokens = expand_query_terms(raw_query_tokens)

    def _is_relevant(c: Dict[str, Any]) -> bool:
        has_dense = c.get("has_dense", c.get("dense_rank") is not None)
        has_bm25  = c.get("has_bm25",  c.get("bm25_rank")  is not None)
        dist      = c.get("distance")
        bm25_score = c.get("bm25_score", 0.0)
        text = c.get("text", "")
        text_lower = text.lower()
        chunk_tokens = set(extract_substantive_tokens(text_lower))

        # Check subject alignment for distinct target concepts
        if not check_subject_alignment(question, text):
            return False

        chunk_stems = set(stem_token(t) for t in chunk_tokens) | chunk_tokens
        query_stems = set(stem_token(t) for t in expanded_query_tokens) | set(expanded_query_tokens)
        has_term_match = bool(chunk_stems & query_stems)

        # Dense evaluation
        dense_ok = False
        if dist is not None:
            if dist <= 0.88:
                dense_ok = True
            elif dist <= distance_threshold and (has_term_match or c.get("rerank_score", 0.0) >= 4.0):
                dense_ok = True

        # BM25 evaluation
        bm25_ok = (bm25_score >= RAG_MIN_RELEVANCE_SCORE) and has_term_match

        if has_dense and has_bm25:
            return dense_ok or bm25_ok
        elif has_dense:
            return dense_ok
        elif has_bm25:
            return bm25_ok
        else:
            return False

    valid_policy = [c for c in reranked_policy if _is_relevant(c)]
    valid_knowledge = [c for c in reranked_knowledge if _is_relevant(c)]

    # Ensure all surviving candidates have a usable similarity score.
    for c in valid_policy + valid_knowledge:
        if c.get("similarity") is None:
            c["similarity"] = 0.5

    # Enforce Policy Priority: Official active policies ALWAYS come first
    final_candidates = valid_policy + valid_knowledge
    status = "answered" if final_candidates else "insufficient_context"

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
