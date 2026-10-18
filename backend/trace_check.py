import sys
sys.path.insert(0, ".")
import chromadb
from sentence_transformers import SentenceTransformer
import hybrid_retrieval

c = chromadb.PersistentClient(path="chroma_db")
em = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

for q in ["Does the company provide a gym membership discount?", "Does the company provide free meals?", "Does the company provide a company car to all employees?"]:
    res = hybrid_retrieval.retrieve_hybrid_candidates(q, c, em, top_k=5, distance_threshold=1.12)
    print("Q:", q)
    print("  Status:", res["status"])
    print("  Candidates:", len(res["candidates"]))
    for cand in res["candidates"]:
        print("    ->", cand["metadata"].get("document_name"), "p", cand["metadata"].get("page"))
