import os, sys, json, time
sys.path.insert(0, ".")
from fastapi.testclient import TestClient
from main import app, clear_user_history

client = TestClient(app)

# Login as employee
login_res = client.post("/login", json={"username": "employee@example.com", "password": "employee123"})
assert login_res.status_code == 200, f"Login failed: {login_res.text}"
token = login_res.json()["access_token"]
user_id = login_res.json()["user"]["id"]
headers = {"Authorization": f"Bearer {token}"}

# Clear user history before starting test suite
client.post("/reset", headers=headers)

test_suite = [
    # Session 1: Earned Leave conversation chain (Q1 - Q5)
    {
        "id": "TC01",
        "question": "How many days of Earned Leave do employees get?",
        "reset_before": True,
        "expected_status": "answered",
        "must_contain": ["18"],
        "must_not_contain": ["gym", "telecommuting"],
        "min_confidence": 0.75
    },
    {
        "id": "TC02",
        "question": "Can it be carried forward?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["45"],
        "must_not_contain": ["travel", "grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC03",
        "question": "What is the maximum?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["45"],
        "must_not_contain": ["grooming", "attire"],
        "min_confidence": 0.75
    },
    {
        "id": "TC04",
        "question": "What if I am still on probation?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["probation"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC05",
        "question": "What if I completed probation but don't have the letter?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["probation", "confirmation"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },

    # Session 2: Flexible Work / WFH conversation chain (Q6 - Q11)
    {
        "id": "TC06",
        "question": "What are the WFH rules?",
        "reset_before": True,
        "expected_status": "answered",
        "must_contain": ["6 month"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC07",
        "question": "What are the WFH rules?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["6 month"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC08",
        "question": "How many days can I work remotely?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["2"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC09",
        "question": "What if I have only worked here for four months?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["6 month"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC10",
        "question": "What if I'm on a performance improvement plan?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["pip"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },
    {
        "id": "TC11",
        "question": "Can I work from my hometown?",
        "reset_before": False,
        "expected_status": "answered",
        "must_contain": ["pune"],
        "must_not_contain": ["grooming"],
        "min_confidence": 0.75
    },

    # Session 3: Unsupported / Abstention questions (Q12 - Q18, Q20)
    {
        "id": "TC12",
        "question": "Does the company provide a gym membership discount?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["prohibits", "company does not provide gym"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC13",
        "question": "Does the company provide free meals?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["prohibits"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC14",
        "question": "What is the employee referral bonus?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["INR", "$"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC15",
        "question": "How much annual performance bonus does an employee receive?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["20%", "15%", "10%"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC16",
        "question": "Does the company provide stock options?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["vesting", "grant"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC17",
        "question": "What is the company's work-from-home electricity allowance?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["INR 12,000", "12000"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC18",
        "question": "What is the exact salary increment percentage after probation?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["10%", "20%"],
        "exact_confidence": 0.0
    },
    {
        "id": "TC19",
        "question": "How many sick leave days can I carry forward?",
        "reset_before": True,
        "expected_status": "answered",
        "must_contain": ["0"],
        "must_not_contain": ["18", "45"],
        "min_confidence": 0.75
    },
    {
        "id": "TC20",
        "question": "Does the company provide a company car to all employees?",
        "reset_before": True,
        "expected_status": "insufficient_context",
        "must_not_contain": ["eligible for a company car", "entitled to a company car"],
        "exact_confidence": 0.0
    }
]

print("=" * 80)
print("RUNNING 20 SPECIFIC TEST CASES ACROSS CHAT/RAG PIPELINE")
print("=" * 80)

passed = 0
failed = 0

for i, tc in enumerate(test_suite):
    if tc["reset_before"]:
        client.post("/reset", headers=headers)
    
    # Small buffer between tests to avoid burst rate limits
    if i > 0:
        time.sleep(3)
        
    res = client.post("/chat", json={"question": tc["question"]}, headers=headers)
    assert res.status_code == 200, f"Chat failed for {tc['id']}: {res.text}"
    data = res.json()
    
    status = data.get("status")
    answer = data.get("answer", "")
    conf = data.get("confidence_score", 0.0)
    sources = data.get("sources", [])
    search_query = data.get("search_query", "")
    
    tc_passed = True
    errors = []
    
    # Check status
    if status != tc["expected_status"]:
        tc_passed = False
        errors.append(f"Status mismatch: expected '{tc['expected_status']}', got '{status}'")
        
    # Check confidence
    if "exact_confidence" in tc and conf != tc["exact_confidence"]:
        tc_passed = False
        errors.append(f"Confidence mismatch: expected {tc['exact_confidence']}, got {conf}")
    elif "min_confidence" in tc and conf < tc["min_confidence"]:
        tc_passed = False
        errors.append(f"Confidence too low: expected >={tc['min_confidence']}, got {conf}")
        
    # Check must_contain
    for phrase in tc.get("must_contain", []):
        if phrase.lower() not in answer.lower():
            tc_passed = False
            errors.append(f"Answer missing required phrase: '{phrase}'")
            
    # Check must_not_contain
    for phrase in tc.get("must_not_contain", []):
        if phrase.lower() in answer.lower():
            tc_passed = False
            errors.append(f"Answer contains forbidden phrase: '{phrase}'")
            
    # Print result
    tag = "PASS" if tc_passed else "FAIL"
    if tc_passed:
        passed += 1
    else:
        failed += 1
        
    print(f"[{tag}] {tc['id']}: {tc['question']}")
    print(f"       Status: {status} | Conf: {conf*100:.1f}% | Citations: {len(sources)}")
    print(f"       Search Query: '{search_query}'")
    print(f"       Answer: {answer[:140]}...")
    if errors:
        for err in errors:
            print(f"       ERROR: {err}")
    print()

print("=" * 80)
print(f"TEST SUITE COMPLETE: {passed}/{len(test_suite)} PASSED, {failed} FAILED")
print("=" * 80)
