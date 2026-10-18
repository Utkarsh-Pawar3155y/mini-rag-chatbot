import chromadb, re
from hybrid_retrieval import QUERY_SUBJECT_WORDS, check_subject_alignment

c = chromadb.PersistentClient(path="chroma_db")
p = c.get_collection("pdf_data")

# Check Q12 chunk p21
res = p.get(where={"status": "active"}, include=["documents", "metadatas"])
for t, m in zip(res["documents"], res["metadatas"]):
    if m.get("document_name") == "(27 Pages) UCCI Company  Policy (Rev.)- April 23.pdf" and m.get("page") == 21:
        print("Q12 Chunk text:", t[:200])
        print("check_subject_alignment for Q12:", check_subject_alignment("Does the company provide a gym membership discount?", t))
    if m.get("document_name") == "(27 Pages) UCCI Company  Policy (Rev.)- April 23.pdf" and m.get("page") == 9:
        print("Q13 Chunk text:", t[:200])
        print("check_subject_alignment for Q13:", check_subject_alignment("Does the company provide free meals?", t))
    if m.get("document_name") == "(27 Pages) UCCI Company  Policy (Rev.)- April 23.pdf" and m.get("page") == 15:
        print("Q20 Chunk text:", t[:200])
        print("check_subject_alignment for Q20:", check_subject_alignment("Does the company provide a company car to all employees?", t))
