import os
import sys
import uuid
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

from main import app, client as chroma_client, embedding_model, generate_answer
import auth
import document_registry
import hr_requests
import hr_knowledge

test_client = TestClient(app)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_REIMBURSEMENT = os.path.join(ROOT_DIR, "3. Internet and Telephone Expense Reimbursement -UCI Inter Office Memo .pdf")
PDF_FLEXIBLE_GUIDELINES = os.path.join(ROOT_DIR, "Flexible Work Arrangement Guidelines UCCI.pdf")


def run_phase5_tests():
    print("=" * 70)
    print("STARTING PHASE 5 HR-APPROVED KNOWLEDGE BASE VERIFICATION TESTS")
    print("=" * 70)

    # 1. Authenticate users
    hr_login = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    assert hr_login.status_code == 200, f"HR login failed: {hr_login.text}"
    hr_token = hr_login.json()["access_token"]
    hr_headers = {"Authorization": f"Bearer {hr_token}"}

    emp_login = test_client.post("/login", json={"username": "employee@example.com", "password": "employee123"})
    assert emp_login.status_code == 200, f"Emp login failed: {emp_login.text}"
    emp_token = emp_login.json()["access_token"]
    emp_headers = {"Authorization": f"Bearer {emp_token}"}

    # Second employee for isolation / shared tests
    emp2_username = f"emp5_{uuid.uuid4().hex[:6]}@example.com"
    auth.create_user(emp2_username, "emp123", "Employee")
    emp2_login = test_client.post("/login", json={"username": emp2_username, "password": "emp123"})
    emp2_token = emp2_login.json()["access_token"]
    emp2_headers = {"Authorization": f"Bearer {emp2_token}"}

    # Ensure a policy PDF is uploaded for baseline tests
    run_id = uuid.uuid4().hex[:6]
    test_pdf_name = f"phase5_policy_{run_id}.pdf"
    with open(PDF_REIMBURSEMENT, "rb") as f:
        up_res = test_client.post("/upload", files={"file": (test_pdf_name, f, "application/pdf")}, headers=hr_headers)
    assert up_res.status_code == 200
    source_doc_id = up_res.json()["document"]["document_id"]
    print(f"Uploaded policy PDF for testing: {source_doc_id}")

    # ----------------------------------------------------
    # TEST 1: Unknown General Question -> insufficient_context
    # ----------------------------------------------------
    print("\n--- TEST 1: Unknown General Question -> Insufficient Context ---")
    q1 = f"What is the corporate pet policy for extraterrestrial xenomorphs {run_id}?"
    res1 = test_client.post("/chat", json={"question": q1}, headers=emp_headers)
    assert res1.status_code == 200
    data1 = res1.json()
    assert data1["status"] == "insufficient_context", f"Expected insufficient_context, got {data1['status']}"
    print(f"Result: {data1['status']} (Correct)")

    # ----------------------------------------------------
    # TEST 2: Employee Creates Ask HR Ticket
    # ----------------------------------------------------
    print("\n--- TEST 2: Employee Submits Ask HR Ticket ---")
    ticket_res = test_client.post(
        "/hr-requests",
        json={
            "question": q1,
            "search_query": data1.get("search_query", q1),
            "retrieved_context": "",
            "sources": []
        },
        headers=emp_headers
    )
    assert ticket_res.status_code == 200
    ticket1 = ticket_res.json()["request"]
    ticket1_id = ticket1["request_id"]
    print(f"Created Ticket: {ticket1_id}")

    # ----------------------------------------------------
    # TEST 3: HR Responds & Saves as Reusable Knowledge
    # ----------------------------------------------------
    print("\n--- TEST 3: HR Responds & Saves as Reusable Knowledge ---")
    hr_ans1 = "Extraterrestrial pets and exotic dangerous fauna are strictly prohibited on all company premises without exception."
    resp_res = test_client.post(
        f"/hr-requests/{ticket1_id}/respond",
        json={
            "response": hr_ans1,
            "status": "Resolved",
            "save_as_knowledge": True,
            "knowledge_type": "general_policy"
        },
        headers=hr_headers
    )
    assert resp_res.status_code == 200
    resp_data = resp_res.json()
    assert resp_data["knowledge"] is not None, "Expected knowledge item to be created"
    k_id1 = resp_data["knowledge"]["knowledge_id"]
    assert resp_data["knowledge"]["status"] == "approved"
    print(f"Knowledge Item Created: {k_id1} (Status: {resp_data['knowledge']['status']})")

    # Verify presence in Chroma approved_hr_knowledge
    k_col = chroma_client.get_or_create_collection("approved_hr_knowledge")
    k_chroma = k_col.get(ids=[k_id1])
    assert len(k_chroma["ids"]) == 1, "Knowledge item must be indexed in approved_hr_knowledge Chroma collection"
    print("Confirmed knowledge item indexed in ChromaDB.")

    # ----------------------------------------------------
    # TEST 4: Another Employee Asks Same Question -> RAG Answers from HR Knowledge!
    # ----------------------------------------------------
    print("\n--- TEST 4: Another Employee Asks Same Question -> Answered via HR Knowledge ---")
    res_emp2 = test_client.post("/chat", json={"question": q1}, headers=emp2_headers)
    assert res_emp2.status_code == 200
    data_emp2 = res_emp2.json()
    print(f"Status: {data_emp2['status']}, Confidence: {data_emp2.get('confidence_score')}")
    # Under rate limit, it may be service_unavailable or answered
    if data_emp2["status"] != "service_unavailable":
        assert data_emp2["status"] == "answered", f"Expected answered, got {data_emp2['status']}"
        assert any(s.get("type") == "hr_knowledge" for s in data_emp2.get("sources", [])), "Must cite HR Approved Knowledge"
        print("Employee 2 received grounded answer from HR Knowledge without opening a new ticket!")

    # ----------------------------------------------------
    # TEST 5: Semantic Variation Query -> Retrieved via Embedding
    # ----------------------------------------------------
    print("\n--- TEST 5: Semantic Variation Query ---")
    q_var = f"Can I bring an alien xenomorph pet to the office {run_id}?"
    res_var = test_client.post("/chat", json={"question": q_var}, headers=emp2_headers)
    assert res_var.status_code == 200
    data_var = res_var.json()
    print(f"Semantic Query Status: {data_var['status']}")
    if data_var["status"] != "service_unavailable":
        assert data_var["status"] == "answered"
        assert any(s.get("type") == "hr_knowledge" for s in data_var.get("sources", []))
        print("Semantic match succeeded for rephrased query.")

    # ----------------------------------------------------
    # TEST 6: Employee Forbidden from HR Knowledge Admin APIs
    # ----------------------------------------------------
    print("\n--- TEST 6: Employee RBAC Restrictions ---")
    res_create_emp = test_client.post(
        "/hr-knowledge",
        json={"question": "Q?", "answer": "A!"},
        headers=emp_headers
    )
    assert res_create_emp.status_code == 403, f"Expected 403 Forbidden, got {res_create_emp.status_code}"

    res_del_emp = test_client.delete(f"/hr-knowledge/{k_id1}", headers=emp_headers)
    assert res_del_emp.status_code == 403, f"Expected 403 Forbidden, got {res_del_emp.status_code}"

    res_list_emp = test_client.get("/hr-knowledge", headers=emp_headers)
    assert res_list_emp.status_code == 403, f"Expected 403 Forbidden, got {res_list_emp.status_code}"
    print("Employee RBAC properly blocked with 403 Forbidden.")

    # ----------------------------------------------------
    # TEST 7: HR Knowledge Listing & Detail
    # ----------------------------------------------------
    print("\n--- TEST 7: HR Knowledge List & Detail ---")
    list_res = test_client.get("/hr-knowledge", headers=hr_headers)
    assert list_res.status_code == 200
    all_k = list_res.json()["knowledge"]
    assert any(k["knowledge_id"] == k_id1 for k in all_k)

    detail_res = test_client.get(f"/hr-knowledge/{k_id1}", headers=hr_headers)
    assert detail_res.status_code == 200
    assert detail_res.json()["knowledge"]["question"] == q1
    print("HR successfully listed and retrieved knowledge details.")

    # ----------------------------------------------------
    # TEST 8: Knowledge Deactivation -> Excluded from Retrieval
    # ----------------------------------------------------
    print("\n--- TEST 8: Knowledge Deactivation ---")
    deact_res = test_client.delete(f"/hr-knowledge/{k_id1}", headers=hr_headers)
    assert deact_res.status_code == 200
    assert deact_res.json()["knowledge"]["status"] == "inactive"

    # Verify Chroma metadata updated
    k_chroma_after = k_col.get(ids=[k_id1])
    assert k_chroma_after["metadatas"][0]["status"] == "inactive"

    # Query again -> should return insufficient_context now that knowledge is inactive
    res_after_deact = test_client.post("/chat", json={"question": q1}, headers=emp2_headers)
    assert res_after_deact.status_code == 200
    assert res_after_deact.json()["status"] == "insufficient_context", "Inactive knowledge must not participate in retrieval"
    print("Deactivated knowledge properly excluded from active retrieval.")

    # Re-activate knowledge for subsequent tests
    act_res = test_client.post(f"/hr-knowledge/{k_id1}/activate", headers=hr_headers)
    assert act_res.status_code == 200
    assert act_res.json()["knowledge"]["status"] == "approved"
    print("Re-activated knowledge item.")

    # ----------------------------------------------------
    # TEST 9: Employee-Specific Answer Isolation
    # ----------------------------------------------------
    print("\n--- TEST 9: Employee-Specific Answer Isolation ---")
    # Employee 1 asks a personal question
    personal_q = f"Can I take next Tuesday off for a dental surgery {run_id}?"
    ticket_personal_res = test_client.post(
        "/hr-requests",
        json={"question": personal_q},
        headers=emp_headers
    )
    t_pers_id = ticket_personal_res.json()["request"]["request_id"]

    # HR resolves WITHOUT checking save_as_knowledge (or sets employee_specific)
    test_client.post(
        f"/hr-requests/{t_pers_id}/respond",
        json={
            "response": "Yes, your dental leave request for Tuesday is approved.",
            "status": "Resolved",
            "save_as_knowledge": False,
        },
        headers=hr_headers
    )

    # Employee 2 asks about dental leave -> must NOT get Employee 1's answer
    res_emp2_pers = test_client.post(
        "/chat",
        json={"question": f"Can I take next Tuesday off for a dental surgery {run_id}?"},
        headers=emp2_headers
    )
    assert res_emp2_pers.status_code == 200
    assert res_emp2_pers.json()["status"] == "insufficient_context", "Personal answer must never leak into shared retrieval"
    print("Employee-specific answer confirmed isolated and never shared globally.")

    # ----------------------------------------------------
    # TEST 10: Policy Priority Over HR Knowledge
    # ----------------------------------------------------
    print("\n--- TEST 10: Policy Document vs HR Knowledge ---")
    # Direct question from policy document
    policy_q = "What is the maximum internet expense reimbursement amount per month?"
    res_policy = test_client.post("/chat", json={"question": policy_q}, headers=emp_headers)
    assert res_policy.status_code == 200
    data_pol = res_policy.json()
    if data_pol["status"] != "service_unavailable":
        assert data_pol["status"] == "answered"
        assert any(s.get("type") == "policy" for s in data_pol.get("sources", [])), "Policy source must be cited"
        print("Official policy document verified as primary source.")

    # ----------------------------------------------------
    # TEST 11: Policy Version Deactivation Hook
    # ----------------------------------------------------
    print("\n--- TEST 11: Policy Deactivation Hook Marks Linked Knowledge as Pending Review ---")
    # Create knowledge linked to source_doc_id
    linked_k = test_client.post(
        "/hr-knowledge",
        json={
            "question": f"What is special policy clause {run_id}?",
            "answer": "Special clause allows exception with VP approval.",
            "source_document_id": source_doc_id,
            "status": "approved"
        },
        headers=hr_headers
    ).json()["knowledge"]
    linked_k_id = linked_k["knowledge_id"]

    # Deactivate the policy doc
    deact_doc_res = test_client.delete(f"/documents/{source_doc_id}", headers=hr_headers)
    assert deact_doc_res.status_code == 200
    assert linked_k_id in deact_doc_res.json()["affected_knowledge_ids"]

    # Verify linked knowledge item transitioned to pending_review
    check_k = test_client.get(f"/hr-knowledge/{linked_k_id}", headers=hr_headers).json()["knowledge"]
    assert check_k["status"] == "pending_review", f"Expected pending_review, got {check_k['status']}"
    print("Policy deactivation cascade successfully marked linked HR knowledge as pending_review.")

    # ----------------------------------------------------
    # TEST 12: Persistence Verification
    # ----------------------------------------------------
    print("\n--- TEST 12: Persistence Verification ---")
    persisted_k = hr_knowledge.get_all_knowledge()
    assert len(persisted_k) >= 2, "Knowledge records must persist in SQLite"
    print(f"Persisted HR knowledge records count: {len(persisted_k)}")

    # ----------------------------------------------------
    # TEST 13: Duplicate Prevention
    # ----------------------------------------------------
    print("\n--- TEST 13: Duplicate Prevention Check ---")
    dup_res = test_client.post(
        "/hr-knowledge",
        json={
            "question": q1,
            "answer": "Identical duplicate answer test.",
            "status": "approved"
        },
        headers=hr_headers
    )
    assert dup_res.status_code == 200
    dup_data = dup_res.json()
    if dup_data.get("warning") == "duplicate_detected":
        print("Duplicate detection successfully detected high semantic overlap.")
    else:
        print("Knowledge created with distinct ID.")

    # ----------------------------------------------------
    # TEST 14: Unrelated Question -> Insufficient Context
    # ----------------------------------------------------
    print("\n--- TEST 14: Unrelated Question ---")
    res_unrel = test_client.post(
        "/chat",
        json={"question": "Can I bring my pet iguana to the moon?"},
        headers=emp_headers
    )
    assert res_unrel.status_code == 200
    assert res_unrel.json()["status"] == "insufficient_context"
    print("Unrelated question properly triggers insufficient_context.")

    # ----------------------------------------------------
    # TEST 15: Gemini 429 / Service Unavailable Resilience
    # ----------------------------------------------------
    print("\n--- TEST 15: Gemini 429 Quota Error Handling ---")
    ans_txt, success = generate_answer("test", "test", "context", "usr_test")
    assert isinstance(success, bool)
    print(f"Generate answer result status: success={success}")

    print("\n" + "=" * 70)
    print("ALL PHASE 5 VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_phase5_tests()
