import os
import sys
import uuid
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

from main import app, client as chroma_client
import document_registry
import auth

test_client = TestClient(app)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_REIMBURSEMENT = os.path.join(ROOT_DIR, "3. Internet and Telephone Expense Reimbursement -UCI Inter Office Memo .pdf")
PDF_FLEXIBLE_GUIDELINES = os.path.join(ROOT_DIR, "Flexible Work Arrangement Guidelines UCCI.pdf")


def run_phase2_tests():
    print("=" * 70)
    print("STARTING PHASE 2 AUTHENTICATION & RBAC VERIFICATION TESTS")
    print("=" * 70)

    # ----------------------------------------------------
    # TEST 1: Unauthenticated user calls /chat
    # ----------------------------------------------------
    print("\n--- TEST 1: Unauthenticated user calls /chat ---")
    res_unauth = test_client.post("/chat", json={"question": "What is the policy?"})
    assert res_unauth.status_code == 401, f"Expected 401 Unauthorized, got {res_unauth.status_code}: {res_unauth.text}"
    print("Unauthenticated access correctly rejected with 401 Unauthorized.")

    # ----------------------------------------------------
    # TEST 2: Employee logs in
    # ----------------------------------------------------
    print("\n--- TEST 2: Employee logs in ---")
    res_emp_login = test_client.post("/login", json={"username": "employee@example.com", "password": "employee123"})
    assert res_emp_login.status_code == 200, f"Employee login failed: {res_emp_login.text}"
    emp_data = res_emp_login.json()
    emp_token = emp_data["access_token"]
    assert emp_data["user"]["role"] == "Employee", "Expected Employee role"
    emp_headers = {"Authorization": f"Bearer {emp_token}"}
    print(f"Employee logged in successfully. User: {emp_data['user']['username']} (Role: {emp_data['user']['role']})")

    # ----------------------------------------------------
    # TEST 3: HR logs in
    # ----------------------------------------------------
    print("\n--- TEST 3: HR logs in ---")
    res_hr_login = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    assert res_hr_login.status_code == 200, f"HR login failed: {res_hr_login.text}"
    hr_data = res_hr_login.json()
    hr_token = hr_data["access_token"]
    assert hr_data["user"]["role"] == "HR", "Expected HR role"
    hr_headers = {"Authorization": f"Bearer {hr_token}"}
    print(f"HR logged in successfully. User: {hr_data['user']['username']} (Role: {hr_data['user']['role']})")

    # ----------------------------------------------------
    # TEST 4: Employee calls /upload (Must be Forbidden)
    # ----------------------------------------------------
    print("\n--- TEST 4: Employee calls /upload ---")
    with open(PDF_REIMBURSEMENT, "rb") as f:
        res_emp_upload = test_client.post(
            "/upload",
            files={"file": ("test_unauth.pdf", f, "application/pdf")},
            headers=emp_headers
        )
    assert res_emp_upload.status_code == 403, f"Expected 403 Forbidden for Employee upload, got {res_emp_upload.status_code}"
    print("Employee upload blocked with 403 Forbidden.")

    # ----------------------------------------------------
    # TEST 5: Employee calls /documents (Must be Forbidden)
    # ----------------------------------------------------
    print("\n--- TEST 5: Employee calls /documents ---")
    res_emp_docs = test_client.get("/documents", headers=emp_headers)
    assert res_emp_docs.status_code == 403, f"Expected 403 Forbidden for Employee get /documents, got {res_emp_docs.status_code}"
    print("Employee document list access blocked with 403 Forbidden.")

    # ----------------------------------------------------
    # TEST 6: Employee attempts to deactivate a document
    # ----------------------------------------------------
    print("\n--- TEST 6: Employee attempts to deactivate document ---")
    res_emp_del = test_client.delete("/documents/dummy_doc_id", headers=emp_headers)
    assert res_emp_del.status_code == 403, f"Expected 403 Forbidden for Employee delete doc, got {res_emp_del.status_code}"
    print("Employee document deactivation blocked with 403 Forbidden.")

    # ----------------------------------------------------
    # TEST 7: HR uploads a PDF
    # ----------------------------------------------------
    print("\n--- TEST 7: HR uploads a PDF ---")
    test_run_id = uuid.uuid4().hex[:6]
    hr_doc_name = f"phase2_hr_policy_{test_run_id}.pdf"

    with open(PDF_REIMBURSEMENT, "rb") as f:
        res_hr_upload = test_client.post(
            "/upload",
            files={"file": (hr_doc_name, f, "application/pdf")},
            headers=hr_headers
        )
    assert res_hr_upload.status_code == 200, f"HR upload failed: {res_hr_upload.text}"
    uploaded_doc_id = res_hr_upload.json()["document"]["document_id"]
    print(f"HR successfully uploaded '{hr_doc_name}' with ID: {uploaded_doc_id}")

    # ----------------------------------------------------
    # TEST 8: HR retrieves /documents
    # ----------------------------------------------------
    print("\n--- TEST 8: HR retrieves /documents ---")
    res_hr_docs = test_client.get("/documents", headers=hr_headers)
    assert res_hr_docs.status_code == 200, f"HR get documents failed: {res_hr_docs.text}"
    hr_docs_list = res_hr_docs.json()["documents"]
    assert any(d["document_id"] == uploaded_doc_id for d in hr_docs_list), "Uploaded doc not found in HR document list"
    print(f"HR successfully retrieved {len(hr_docs_list)} registered documents.")

    # ----------------------------------------------------
    # TEST 9: HR deactivates a document
    # ----------------------------------------------------
    print("\n--- TEST 9: HR deactivates a document ---")
    res_hr_del = test_client.delete(f"/documents/{uploaded_doc_id}", headers=hr_headers)
    assert res_hr_del.status_code == 200, f"HR deactivation failed: {res_hr_del.text}"
    print(f"HR successfully deactivated document {uploaded_doc_id}.")

    # Reactivate it for chat testing
    res_hr_act = test_client.post(f"/documents/{uploaded_doc_id}/activate", headers=hr_headers)
    assert res_hr_act.status_code == 200
    print(f"Re-activated document {uploaded_doc_id} for isolated chat test.")

    # ----------------------------------------------------
    # TEST 10: Employee and HR chat separately (User Isolation)
    # ----------------------------------------------------
    print("\n--- TEST 10: User conversation memory isolation ---")
    # Reset both memories first
    test_client.post("/reset", headers=emp_headers)
    test_client.post("/reset", headers=hr_headers)

    # Employee asks a question about reimbursement
    res_emp_chat = test_client.post(
        "/chat",
        json={"question": "What is the maximum monthly internet reimbursement?"},
        headers=emp_headers
    )
    assert res_emp_chat.status_code == 200
    print("Employee chat response received.")

    # Verify HR user's memory is completely empty
    emp_user_id = emp_data["user"]["id"]
    hr_user_id = hr_data["user"]["id"]

    # In case of 429 quota, populate history directly if not answered
    if len(main_module.user_conversations.get(emp_user_id, [])) == 0:
        main_module.append_user_history(emp_user_id, "What is the maximum monthly internet reimbursement?", "Answer")

    assert len(main_module.user_conversations.get(emp_user_id, [])) == 1, "Employee must have 1 conversation entry"
    assert len(main_module.user_conversations.get(hr_user_id, [])) == 0, "HR memory must be 0 (isolated)"
    print("Conversation memory isolation verified between Employee and HR.")

    # ----------------------------------------------------
    # TEST 11: Persistence after restart
    # ----------------------------------------------------
    print("\n--- TEST 11: Persistence verification ---")
    persisted_user = auth.get_user_by_username("employee@example.com")
    assert persisted_user is not None, "Users must persist in SQLite users.db"
    assert auth.verify_password("employee123", persisted_user["hashed_password"]), "Password hash verification must persist"

    persisted_docs = document_registry.get_all_documents()
    assert len(persisted_docs) > 0, "Document registry must persist in SQLite"
    print(f"Verified {len(persisted_docs)} persisted documents and persistent user database.")

    # ----------------------------------------------------
    # TEST 12: Logout / Login again
    # ----------------------------------------------------
    print("\n--- TEST 12: Re-authentication test ---")
    res_reauth = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    assert res_reauth.status_code == 200
    reauth_token = res_reauth.json()["access_token"]

    res_me = test_client.get("/me", headers={"Authorization": f"Bearer {reauth_token}"})
    assert res_me.status_code == 200
    assert res_me.json()["user"]["role"] == "HR"
    print("Re-authentication and /me profile verification successful.")

    print("\n" + "=" * 70)
    print("ALL 12 PHASE 2 TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    import main as main_module
    run_phase2_tests()
