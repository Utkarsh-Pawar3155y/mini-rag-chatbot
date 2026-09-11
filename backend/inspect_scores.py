import os
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path=os.path.join(os.path.dirname(__file__), "chroma_db"))
col = client.get_collection("pdf_data")
model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

test_queries = [
    "What is the internet reimbursement policy?",
    "Can I work from home on Friday?",
    "What are the core hours for flexible work?",
    "What expenses are reimbursable for telephone?",
    "How do I bake a chocolate cake?",
    "Who is the president of France?",
    "Quantum physics quantum entanglement teleportation",
    "What is the capital city of Australia?"
]

print(f"Total chunks in collection: {col.count()}")
for q in test_queries:
    emb = model.encode(q).tolist()
    res = col.query(
        query_embeddings=[emb],
        n_results=3,
        where={"status": "active"},
        include=["documents", "metadatas", "distances"]
    )
    print("\n" + "=" * 60)
    print(f"Query: {q}")
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    for i in range(len(docs)):
        dist = dists[i]
        meta = metas[i] if i < len(metas) else {}
        snippet = docs[i][:80].replace("\n", " ")
        doc_name = meta.get("document_name", "Unknown")
        page = meta.get("page", "?")
        print(f"  [Rank {i+1}] Distance: {dist:.4f} | Doc: {doc_name} (p.{page}) | Ch: {snippet}...")
