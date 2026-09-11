import os
import sys
import time
import uuid
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

import main as main_module
from main import app, client as chroma_client
import document_registry
import auth

test_client = TestClient(app)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_REIMBURSEMENT = os.path.join(ROOT_DIR, "3. Internet and Telephone Expense Reimbursement -UCI Inter Office Memo .pdf")
PDF_FLEXIBLE_GUIDELINES = os.path.join(ROOT_DIR, "Flexible Work Arrangement Guidelines UCCI.pdf")
PDF_FLEXIBLE_FAQS = os.path.join(ROOT_DIR, "Flexible Work Arrangement - FAQ's (UCCI).pdf")


def run_phase3_tests():
    print("=" * 70)
    print("STARTING PHASE 3 RAG RETRIEVAL QUALITY & CONFIDENCE TESTS")
    print("=" * 70)

    # 1. Login HR and Employee
    res_hr = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    hr_token = res_hr.json()["access_token"]
    hr_headers = {"Authorization": f"Bearer {hr_token}"}

    res_emp = test_client.post("/login", json={"username": "employee@example.com", "password": "employee123"})
    emp_token = res_emp.json()["access_token"]
    emp_headers = {"Authorization": f"Bearer {emp_token}"}

    # Upload test policies as HR
    test_run_id = uuid.uuid4().hex[:6]
    doc_a_name = f"phase3_reimbursement_{test_run_id}.pdf"
    doc_b_name = f"phase3_flex_{test_run_id}.pdf"

    with open(PDF_REIMBURSEMENT, "rb") as f:
        res_a = test_client.post("/upload", files={"file": (doc_a_name, f, "application/pdf")}, headers=hr_headers)
    assert res_a.status_code == 200
    doc_a_id = res_a.json()["document"]["document_id"]
    print(f"Uploaded Doc A: {doc_a_name} (ID: {doc_a_id})")

    with open(PDF_FLEXIBLE_GUIDELINES, "rb") as f:
        res_b = test_client.post("/upload", files={"file": (doc_b_name, f, "application/pdf")}, headers=hr_headers)
    assert res_b.status_code == 200
    doc_b_id = res_b.json()["document"]["document_id"]
    print(f"Uploaded Doc B: {doc_b_name} (ID: {doc_b_id})")

    # ----------------------------------------------------
    # TEST 1: Known question directly answered by a policy
    # ----------------------------------------------------
    print("\n--- TEST 1: Known Question (Internet Reimbursement Limit) ---")
    res1 = test_client.post(
        "/chat",
        json={"question": "What is the internet reimbursement monthly limit?"},
        headers=emp_headers
    )
    assert res1.status_code == 200
    data1 = res1.json()
    print("Response status:", data1.get("status"))
    print("Confidence score:", data1.get("confidence_score"))
    print("Sources:", data1.get("sources"))
    print("Answer snippet:", data1.get("answer")[:150], "...")
    assert data1["status"] == "answered", f"Expected 'answered', got {data1['status']}"
    assert len(data1["sources"]) > 0, "Sources should be populated"
    assert data1["confidence_score"] > 0.40, "Confidence score should exceed threshold"

    # ----------------------------------------------------
    # TEST 2: Known question from another active PDF
    # ----------------------------------------------------
    print("\n--- TEST 2: Known Question from Doc B (Flexible Work Approval) ---")
    res2 = test_client.post(
        "/chat",
        json={"question": "Who must an employee speak to in order to request flexible work?"},
        headers=emp_headers
    )
    assert res2.status_code == 200
    data2 = res2.json()
    print("Response status:", data2.get("status"))
    print("Confidence score:", data2.get("confidence_score"))
    print("Sources:", data2.get("sources"))
    assert data2["status"] == "answered"
    assert any(s["document_name"] == doc_b_name for s in data2["sources"]), "Should cite Doc B"

    # ----------------------------------------------------
    # TEST 3: Unrelated question not covered by policies
    # ----------------------------------------------------
    print("\n--- TEST 3: Unrelated Question (Chocolate Cake Recipe) ---")
    res3 = test_client.post(
        "/chat",
        json={"question": "How do I bake a chocolate cake with vanilla frosting?"},
        headers=emp_headers
    )
    assert res3.status_code == 200
    data3 = res3.json()
    print("Response status:", data3.get("status"))
    print("Confidence score:", data3.get("confidence_score"))
    print("Answer:", data3.get("answer"))
    assert data3["status"] == "insufficient_context", f"Expected 'insufficient_context', got {data3['status']}"
    assert len(data3["sources"]) == 0, "No sources should be returned for insufficient context"
    assert "couldn't find sufficient information" in data3["answer"].lower()

    # ----------------------------------------------------
    # TEST 4: Semantic synonym / phrasing variation
    # ----------------------------------------------------
    print("\n--- TEST 4: Semantic Query Variation (WFH / Remote Work) ---")
    res4 = test_client.post(
        "/chat",
        json={"question": "Is telecommuting allowed for team members?"},
        headers=emp_headers
    )
    assert res4.status_code == 200
    data4 = res4.json()
    print("Response status:", data4.get("status"))
    print("Confidence score:", data4.get("confidence_score"))
    assert data4["status"] == "answered"

    # ----------------------------------------------------
    # TEST 5: Follow-up question using pronouns
    # ----------------------------------------------------
    print("\n--- TEST 5: Follow-up Pronoun Resolution ---")
    # Reset first
    test_client.post("/reset", headers=emp_headers)
    # Turn 1
    test_client.post("/chat", json={"question": "Tell me about the telephone reimbursement advance."}, headers=emp_headers)
    # Turn 2: uses "its"
    res5 = test_client.post(
        "/chat",
        json={"question": "What is its amount for entitled employees?"},
        headers=emp_headers
    )
    assert res5.status_code == 200
    data5 = res5.json()
    print("Rewritten query used:", data5.get("search_query"))
    print("Response status:", data5.get("status"))
    assert data5["status"] == "answered"

    # ----------------------------------------------------
    # TEST 6: Inactive document filtering
    # ----------------------------------------------------
    print("\n--- TEST 6: Inactive Document Filtering ---")
    # Deactivate Doc A
    test_client.delete(f"/documents/{doc_a_id}", headers=hr_headers)
    print(f"Deactivated Doc A ({doc_a_id})")

    # Now ask specific telephone reimbursement question that was only in Doc A
    test_client.post("/reset", headers=emp_headers)
    res6 = test_client.post(
        "/chat",
        json={"question": "What is the exact standing advance amount for internet and telephone combined?"},
        headers=emp_headers
    )
    assert res6.status_code == 200
    data6 = res6.json()
    print("Response with Doc A inactive:", data6.get("status"), "| Answer:", data6.get("answer")[:120])
    # Doc A is inactive, so either insufficient context or does not cite Doc A
    assert not any(s.get("document_id") == doc_a_id for s in data6.get("sources", []))

    # Reactivate Doc A
    test_client.post(f"/documents/{doc_a_id}/activate", headers=hr_headers)
    print("Re-activated Doc A.")

    # ----------------------------------------------------
    # TEST 7: Multiple active PDFs searchable together
    # ----------------------------------------------------
    print("\n--- TEST 7: Multiple Active PDFs Searchable ---")
    res7_a = test_client.post("/chat", json={"question": "When can employees submit reimbursement claims?"}, headers=emp_headers)
    assert res7_a.status_code == 200 and res7_a.json()["status"] == "answered"

    res7_b = test_client.post("/chat", json={"question": "What are the core hours or schedule for telecommuting?"}, headers=emp_headers)
    assert res7_b.status_code == 200 and res7_b.json()["status"] == "answered"
    print("Both documents successfully queried independently.")

    # ----------------------------------------------------
    # TEST 8: User memory isolation (Employee vs HR)
    # ----------------------------------------------------
    print("\n--- TEST 8: Memory Isolation ---")
    test_client.post("/reset", headers=emp_headers)
    test_client.post("/reset", headers=hr_headers)

    test_client.post("/chat", json={"question": "What is the internet reimbursement policy?"}, headers=emp_headers)
    emp_user_id = res_emp.json()["user"]["id"]
    hr_user_id = res_hr.json()["user"]["id"]

    assert len(main_module.user_conversations.get(emp_user_id, [])) == 1
    assert len(main_module.user_conversations.get(hr_user_id, [])) == 0
    print("User memory strictly isolated.")

    # ----------------------------------------------------
    # TEST 9: Persistence & Regression Check (Phase 1 & 2)
    # ----------------------------------------------------
    print("\n--- TEST 9: Phase 1 & 2 Regression Checks ---")
    # Employee cannot upload
    with open(PDF_REIMBURSEMENT, "rb") as f:
        res_fail_upload = test_client.post("/upload", files={"file": ("fail.pdf", f, "application/pdf")}, headers=emp_headers)
    assert res_fail_upload.status_code == 403, "Employee must not upload"

    # Employee cannot get documents
    res_fail_docs = test_client.get("/documents", headers=emp_headers)
    assert res_fail_docs.status_code == 403, "Employee must not list documents"

    # HR can get documents
    res_hr_docs = test_client.get("/documents", headers=hr_headers)
    assert res_hr_docs.status_code == 200

    print("\n" + "=" * 70)
    print("ALL 9 PHASE 3 TESTS & REGRESSION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_phase3_tests()
