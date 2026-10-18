import os, sys, json, re, math
from collections import Counter
sys.path.insert(0, ".")
import chromadb
from sentence_transformers import SentenceTransformer

STOPWORDS = {
    "what", "is", "the", "are", "does", "do", "can", "i", "a", "an", "for", "to", "in", "of",
    "and", "or", "on", "at", "by", "from", "with", "about", "how", "much", "many", "all",
    "after", "if", "be", "it", "its", "they", "them", "that", "this", "my", "your", "under",
    "per", "as", "such", "than", "there", "their", "so", "we", "you", "me", "he", "she",
    "our", "us", "any", "some", "which", "who", "whom", "will", "would", "shall", "should",
    "may", "might", "must", "have", "has", "had", "having", "been", "being", "get", "gets",
    "got", "give", "given", "provides", "provide", "provided", "company", "employee", "employees",
    "policy", "documents", "document", "available"
}

SYNONYMS = {
    "wfh": ["telecommuting", "telecommute", "flexible", "work", "arrangement", "remote", "fwa"],
    "telecommuting": ["wfh", "telecommute", "flexible", "work", "remote"],
    "telecommute": ["wfh", "telecommuting", "flexible", "work", "remote"],
    "remote": ["telecommuting", "wfh", "flexible", "work"],
    "fwa": ["flexible", "work", "arrangement", "telecommuting", "wfh"],
    "el": ["earned", "leave", "accumulation", "carry", "forward", "entitlement"],
    "earned": ["el", "leave", "accumulation"],
    "sl": ["sick", "leave"],
    "sick": ["sl", "leave"],
    "cl": ["casual", "leave"],
    "casual": ["cl", "leave"],
    "pip": ["performance", "improvement", "plan"],
    "hod": ["head", "department", "manager"],
    "internet": ["bandwidth", "telephone", "reimbursement", "connectivity", "mbps", "claim"],
    "bandwidth": ["internet", "mbps", "wired", "connectivity"],
    "hometown": ["location", "pune", "telecommuting", "city"],
    "probation": ["confirmation", "appraisal", "letter"]
}

def expand_query_terms(query_tokens):
    expanded = list(query_tokens)
    for t in query_tokens:
        if t in SYNONYMS:
            expanded.extend(SYNONYMS[t])
    return list(dict.fromkeys(expanded))

class ImprovedBM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.num_docs = len(corpus)
        self.doc_tokens = []
        self.doc_lengths = []
        self.doc_freqs = Counter()
        
        total_len = 0
        for chunk in corpus:
            tokens = [t for t in re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", chunk.get("text", "").lower()) if t not in STOPWORDS]
            self.doc_tokens.append(tokens)
            l = len(tokens)
            self.doc_lengths.append(l)
            total_len += l
            for token in set(tokens):
                self.doc_freqs[token] += 1
                
        self.avg_doc_len = total_len / self.num_docs if self.num_docs > 0 else 0.0
        self.idf = {}
        for token, df in self.doc_freqs.items():
            self.idf[token] = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def search(self, query, top_k=10):
        if self.num_docs == 0:
            return []
        raw_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", query.lower()) if t not in STOPWORDS]
        query_tokens = expand_query_terms(raw_tokens)
        if not query_tokens:
            return []
            
        scores = [0.0] * self.num_docs
        for q_token in query_tokens:
            if q_token not in self.idf:
                continue
            idf_val = self.idf[q_token]
            weight = 1.0 if q_token in raw_tokens else 0.6
            for i in range(self.num_docs):
                doc_len = self.doc_lengths[i]
                tf = self.doc_tokens[i].count(q_token)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len > 0 else 1.0))
                    scores[i] += weight * idf_val * (tf * (self.k1 + 1.0)) / denom
                    
        ranked_indices = sorted(range(self.num_docs), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked_indices:
            if scores[idx] >= 1.5:  # Require real substantive match
                res = self.corpus[idx].copy()
                res["bm25_score"] = float(scores[idx])
                results.append(res)
                if len(results) >= top_k:
                    break
        return results

c = chromadb.PersistentClient(path="chroma_db")
em = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
p_col = c.get_collection("pdf_data")

active_data = p_col.get(where={"status": "active"}, include=["documents", "metadatas"])
all_policy_chunks = []
for i in range(len(active_data["ids"])):
    all_policy_chunks.append({
        "id": active_data["ids"][i],
        "text": active_data["documents"][i],
        "metadata": active_data["metadatas"][i] or {},
        "source_type": "policy",
        "type": "policy"
    })
bm25 = ImprovedBM25(all_policy_chunks)

test_queries = [
    ("Q01", "How many days of Earned Leave do employees get?"),
    ("Q02", "What is the Earned Leave carry-forward policy?"),
    ("Q03", "What is the maximum Earned Leave accumulation/carry-forward limit?"),
    ("Q04", "Can an employee take Earned Leave while still on probation?"),
    ("Q05", "Can an employee take Earned Leave if they completed probation but have not received a confirmation letter?"),
    ("Q06", "What are the Work From Home (WFH) / telecommuting rules under the Flexible Work Arrangement policy?"),
    ("Q07", "What are the WFH rules?"),
    ("Q08", "How many days can an employee work remotely per week?"),
    ("Q09", "Is an employee who has worked for four months eligible for flexible work telecommuting?"),
    ("Q10", "Is an employee on a Performance Improvement Plan (PIP) eligible for telecommuting?"),
    ("Q11", "Can an employee work from their hometown or a different location while telecommuting?"),
    ("Q12", "Does the company provide a gym membership discount?"),
    ("Q13", "Does the company provide free meals?"),
    ("Q14", "What is the employee referral bonus?"),
    ("Q15", "How much annual performance bonus does an employee receive?"),
    ("Q16", "Does the company provide stock options or ESOP?"),
    ("Q17", "What is the company work-from-home electricity allowance?"),
    ("Q18", "What is the exact salary increment percentage after probation?"),
    ("Q19", "How many sick leave days can an employee carry forward?"),
    ("Q20", "Does the company provide a company car to all employees?")
]

print("="*60)
for q_id, q in test_queries:
    # Dense
    q_emb = em.encode([q])[0]
    p_res = p_col.query(
        query_embeddings=[q_emb.tolist()],
        n_results=10,
        where={"status": "active"},
        include=["documents", "metadatas", "distances"]
    )
    dense_hits = []
    for d_text, d_meta, d_dist in zip(p_res["documents"][0], p_res["metadatas"][0], p_res["distances"][0]):
        # Substantive check
        raw_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", q.lower()) if t not in STOPWORDS]
        query_tokens = expand_query_terms(raw_tokens)
        text_lower = d_text.lower()
        has_substantive = any(t in text_lower for t in query_tokens)
        if d_dist <= 0.88 or (d_dist <= 1.12 and has_substantive):
            dense_hits.append((d_meta.get("document_name"), d_meta.get("page"), d_dist))
            
    # BM25
    bm25_hits = bm25.search(q, top_k=5)
    
    total_valid = len(dense_hits) + len(bm25_hits)
    status = "GROUNDED" if total_valid > 0 else "INSUFFICIENT"
    print(f"[{q_id}] {status:12s} | Dense: {len(dense_hits):2d} | BM25: {len(bm25_hits):2d} | Q: {q}")
    if dense_hits:
        print(f"     -> Top Dense: {dense_hits[0][0]} p{dense_hits[0][1]} dist={dense_hits[0][2]:.4f}")
    if bm25_hits:
        print(f"     -> Top BM25 : {bm25_hits[0]['metadata'].get('document_name')} p{bm25_hits[0]['metadata'].get('page')} score={bm25_hits[0]['bm25_score']:.2f}")

