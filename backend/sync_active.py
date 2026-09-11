import sqlite3, chromadb
from collections import Counter

conn = sqlite3.connect("data/document_registry.db")
c = chromadb.PersistentClient(path="chroma_db")
p = c.get_collection("pdf_data")

docs_to_activate = ["reimbursement_memo.pdf", "flexible_work_guidelines.pdf", "flexible_work_faqs.pdf"]

for doc_name in docs_to_activate:
    row = conn.execute("SELECT document_id, version FROM documents WHERE document_name=? ORDER BY version DESC LIMIT 1", (doc_name,)).fetchone()
    if row:
        doc_id, ver = row
        conn.execute("UPDATE documents SET status=? WHERE document_id=?", ("active", doc_id))
        res = p.get(where={"document_id": doc_id}, include=["metadatas"])
        if res["ids"]:
            metas = [dict(m, status="active") for m in res["metadatas"]]
            p.update(ids=res["ids"], metadatas=metas)
            print("Activated " + str(len(res["ids"])) + " chunks for " + doc_name + " v" + str(ver))

conn.commit()
print("Registry committed.")

all_res = p.get(include=["metadatas"])
counts = Counter(m.get("status","?") + " | " + m.get("document_name","?") for m in all_res["metadatas"] if m.get("status")=="active")
print("Active docs in Chroma:")
for k, v in sorted(counts.items()):
    print("  " + str(v) + "  " + k)
