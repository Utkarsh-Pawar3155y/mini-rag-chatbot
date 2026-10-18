import os, sys, json
sys.path.insert(0, ".")
import chromadb
from sentence_transformers import SentenceTransformer
import hybrid_retrieval

c = chromadb.PersistentClient(path="chroma_db")
em = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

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
    res = hybrid_retrieval.retrieve_hybrid_candidates(
        question=q,
        chroma_client=c,
        embedding_model=em,
        top_k=5,
        distance_threshold=1.12
    )
    status = res["status"]
    count = len(res["candidates"])
    print(f"[{q_id}] {status:22s} | Candidates: {count:2d} | Q: {q}")
    if res["candidates"]:
        top = res["candidates"][0]
        meta = top["metadata"]
        print(f"     -> Top: {meta.get('document_name')} p{meta.get('page')} | dist={top.get('distance')} | sim={top.get('similarity')}")
