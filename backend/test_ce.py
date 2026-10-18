import os, sys
sys.path.insert(0, ".")
from sentence_transformers import CrossEncoder

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
print("CrossEncoder loaded successfully:", ce)

pairs = [
    ("How many days of Earned Leave do employees get?", "18 working days per year , w.e.f. 1st July 2026 Casual Leave (CL) 8 working days per year."),
    ("What are the WFH rules?", "Employees working on regular full time basis with the company continuously for a minimum period of 6 months. Telecommuting is allowed for maximum 2 days per week."),
    ("Does the company provide a gym membership discount?", "Second or subsequent deviation from acceptable grooming and attire standards will again result in the employee being sent home."),
    ("Does the company provide free meals?", "Employees can choose any of the flexible work options listed below."),
    ("What is the company work-from-home electricity allowance?", "The calculation of daily allowance will be done from the time the employee leaves.")
]

scores = ce.predict(pairs)
for (q, text), score in zip(pairs, scores):
    print(f"Score: {score:7.3f} | Q: {q}")
