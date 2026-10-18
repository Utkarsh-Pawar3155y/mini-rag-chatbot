import chromadb, re
from hybrid_retrieval import QUERY_SUBJECT_WORDS, check_subject_alignment

c = chromadb.PersistentClient(path="chroma_db")
p = c.get_collection("pdf_data")

# Check Q12
q12 = "Does the company provide a gym membership discount?"
q13 = "Does the company provide free meals?"
q20 = "Does the company provide a company car to all employees?"

for q in [q12, q13, q20]:
    raw_q_words = re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", q.lower())
    subjects = [w for w in raw_q_words if w in QUERY_SUBJECT_WORDS]
    print("Q:", q)
    print("  Subjects detected:", subjects)
