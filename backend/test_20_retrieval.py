import os, sys, json
sys.path.insert(0, ".")
import chromadb
from sentence_transformers import SentenceTransformer
import hybrid_retrieval

c = chromadb.PersistentClient(path="chroma_db")
em = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)

test_queries = [
    "How many days of Earned Leave do employees get?",
    "What is the Earned Leave carry-forward policy?",
    "What is the maximum Earned Leave accumulation/carry-forward limit?",
    "Can an employee take Earned Leave while still on probation?",
    "Can an employee take Earned Leave if they completed probation but have not received a confirmation letter?",
    "What are the Work From Home (WFH) / telecommuting rules under the Flexible Work Arrangement policy?",
    "What are the WFH rules?",
    "How many days can an employee work remotely per week?",
    "Is an employee who has worked for four months eligible for flexible work telecommuting?",
    "Is an employee on a Performance Improvement Plan (PIP) eligible for telecommuting?",
    "Can an employee work from their hometown or a different location while telecommuting?",
    "Does the company provide a gym membership discount?",
    "Does the company provide free meals?",
    "What is the employee referral bonus?",
    "How much annual performance bonus does an employee receive?",
    "Does the company provide stock options or ESOP?",
    "What is the company work-from-home electricity allowance?",
    "What is the exact salary increment percentage after probation?",
    "How many sick leave days can an employee carry forward?",
    "Does the company provide a company car to all employees?"
]

for i, q in enumerate(test_queries, 1):
    res = hybrid_retrieval.retrieve_hybrid_candidates(
        question=q,
        chroma_client=c,
        embedding_model=em,
        top_k=5,
        distance_threshold=1.15
    )
    print(f"[{i:02d}] Q: {q}")
    print(f"     Status: {res['status']} | Policy candidates: {len(res['policy_candidates'])}")
    for cand in res["candidates"][:2]:
        print(f"     -> Doc: {cand['metadata'].get('document_name')} p{cand['metadata'].get('page')} | dist={cand.get('distance')} | sim={cand.get('similarity')}")
    print()
