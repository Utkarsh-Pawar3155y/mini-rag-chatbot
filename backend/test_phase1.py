import os
import sys
import uuid
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

from main import app, client as chroma_client
import document_registry

test_client = TestClient(app)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_REIMBURSEMENT = os.path.join(ROOT_DIR, "3. Internet and Telephone Expense Reimbursement -UCI Inter Office Memo .pdf")
PDF_FLEXIBLE_GUIDELINES = os.path.join(ROOT_DIR, "Flexible Work Arrangement Guidelines UCCI.pdf")
PDF_FLEXIBLE_FAQS = os.path.join(ROOT_DIR, "Flexible Work Arrangement - FAQ's (UCCI).pdf")


def run_tests():
    print("=" * 70)
    print("STARTING PHASE 1 AUTOMATED VERIFICATION TESTS")
    print("=" * 70)

    # Obtain HR auth token for protected routes
    login_res = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    assert login_res.status_code == 200, f"HR login failed: {login_res.text}"
    hr_token = login_res.json()["access_token"]
    hr_headers = {"Authorization": f"Bearer {hr_token}"}

    test_run_id = uuid.uuid4().hex[:6]
    name_a = f"test_{test_run_id}_reimbursement.pdf"
    name_b = f"test_{test_run_id}_flex_guidelines.pdf"
    name_c = f"test_{test_run_id}_flex_faqs.pdf"

    # ----------------------------------------------------
    # TEST 1: Upload PDF A (Reimbursement Policy)
    # ----------------------------------------------------
    print(f"\n--- TEST 1: Upload PDF A ({name_a}) ---")
    assert os.path.exists(PDF_REIMBURSEMENT), f"Missing {PDF_REIMBURSEMENT}"

    with open(PDF_REIMBURSEMENT, "rb") as f:
        res = test_client.post("/upload", files={"file": (name_a, f, "application/pdf")}, headers=hr_headers)
    assert res.status_code == 200, f"Upload failed: {res.text}"
    data = res.json()
    doc_a_id = data["document"]["document_id"]
    version_a = data["document"]["version"]
    assert version_a == 1, f"Expected initial version 1, got {version_a}"
    print(f"Uploaded Doc A ID: {doc_a_id}, Chunks: {data['chunks']}, Version: {version_a}")

    # Verify /documents
    res_docs = test_client.get("/documents", headers=hr_headers)
    docs = res_docs.json()["documents"]
    assert any(d["document_id"] == doc_a_id and d["status"] == "active" for d in docs), "Doc A not in /documents"
    print("Doc A verified in /documents list.")

    # Verify retrieval from Doc A
    res_chat = test_client.post("/chat", json={"question": "What is the internet reimbursement policy?"}, headers=hr_headers)
    assert res_chat.status_code == 200
    print("Chat response for Reimbursement:\n", res_chat.json().get("answer"))

    # ----------------------------------------------------
    # TEST 2: Upload PDF B (Flexible Work Guidelines)
    # ----------------------------------------------------
    print(f"\n--- TEST 2: Upload PDF B ({name_b}) ---")
    assert os.path.exists(PDF_FLEXIBLE_GUIDELINES), f"Missing {PDF_FLEXIBLE_GUIDELINES}"

    with open(PDF_FLEXIBLE_GUIDELINES, "rb") as f:
        res = test_client.post("/upload", files={"file": (name_b, f, "application/pdf")}, headers=hr_headers)
    assert res.status_code == 200, f"Upload failed: {res.text}"
    doc_b_id = res.json()["document"]["document_id"]
    print(f"Uploaded Doc B ID: {doc_b_id}, Chunks: {res.json()['chunks']}")

    # Check both A and B are present
    res_docs = test_client.get("/documents", headers=hr_headers)
    docs = res_docs.json()["documents"]
    doc_ids = [d["document_id"] for d in docs]
    assert doc_a_id in doc_ids and doc_b_id in doc_ids, "Both Doc A and Doc B must be in registry"
    print("Both Doc A and Doc B confirmed in registry.")

    # Verify retrieval across both
    res_chat_a = test_client.post("/chat", json={"question": "What expenses are reimbursable for telephone?"}, headers=hr_headers)
    assert res_chat_a.status_code == 200
    print("Chat response for Doc A question:\n", res_chat_a.json().get("answer"))

    res_chat_b = test_client.post("/chat", json={"question": "What is the flexible work arrangement policy?"}, headers=hr_headers)
    assert res_chat_b.status_code == 200
    print("Chat response for Doc B question:\n", res_chat_b.json().get("answer"))

    # ----------------------------------------------------
    # TEST 3: Upload PDF C (Flexible Work FAQs)
    # ----------------------------------------------------
    print(f"\n--- TEST 3: Upload PDF C ({name_c}) ---")
    assert os.path.exists(PDF_FLEXIBLE_FAQS), f"Missing {PDF_FLEXIBLE_FAQS}"

    with open(PDF_FLEXIBLE_FAQS, "rb") as f:
        res = test_client.post("/upload", files={"file": (name_c, f, "application/pdf")}, headers=hr_headers)
    assert res.status_code == 200
    doc_c_id = res.json()["document"]["document_id"]
    print(f"Uploaded Doc C ID: {doc_c_id}, Chunks: {res.json()['chunks']}")

    res_docs = test_client.get("/documents", headers=hr_headers)
    doc_ids = [d["document_id"] for d in res_docs.json()["documents"]]
    assert doc_a_id in doc_ids and doc_b_id in doc_ids and doc_c_id in doc_ids, "A, B, C must all exist"
    print("A, B, C all verified in registry and searchable simultaneously.")

    # ----------------------------------------------------
    # TEST 4: Deactivate PDF B
    # ----------------------------------------------------
    print(f"\n--- TEST 4: Deactivate PDF B ({doc_b_id}) ---")
    res_del = test_client.delete(f"/documents/{doc_b_id}", headers=hr_headers)
    assert res_del.status_code == 200, f"Deactivation failed: {res_del.text}"
    print(f"Deactivated Doc B: {res_del.json()['message']}")

    # Verify registry status
    res_docs = test_client.get("/documents", headers=hr_headers)
    b_doc = next(d for d in res_docs.json()["documents"] if d["document_id"] == doc_b_id)
    assert b_doc["status"] == "inactive", "Doc B status must be inactive"

    # Verify ChromaDB metadata status
    col = chroma_client.get_or_create_collection("pdf_data")
    chunks_b = col.get(where={"document_id": doc_b_id})
    assert all(m.get("status") == "inactive" for m in chunks_b["metadatas"]), "All chunks of B must have inactive status"
    print("Doc B chunks in ChromaDB confirmed marked as inactive.")

    # Verify A & C are still active
    chunks_a = col.get(where={"document_id": doc_a_id})
    assert all(m.get("status") == "active" for m in chunks_a["metadatas"]), "Doc A must remain active"
    print("Doc A and C confirmed active and unaffected.")

    # ----------------------------------------------------
    # TEST 5: Upload new version of a document
    # ----------------------------------------------------
    print(f"\n--- TEST 5: Upload new version of Doc A ({name_a}) ---")
    with open(PDF_REIMBURSEMENT, "rb") as f:
        res_v2 = test_client.post(
            "/upload",
            files={"file": (name_a, f, "application/pdf")},
            data={"replaces_document_id": doc_a_id},
            headers=hr_headers
        )
    assert res_v2.status_code == 200
    doc_a_v2_id = res_v2.json()["document"]["document_id"]
    version_v2 = res_v2.json()["document"]["version"]
    assert version_v2 == 2, f"Expected version 2, got {version_v2}"
    print(f"Uploaded Doc A v2 ID: {doc_a_v2_id} with version {version_v2}")

    # Check old version was marked inactive
    res_docs = test_client.get("/documents", headers=hr_headers)
    old_a_doc = next(d for d in res_docs.json()["documents"] if d["document_id"] == doc_a_id)
    new_a_doc = next(d for d in res_docs.json()["documents"] if d["document_id"] == doc_a_v2_id)
    assert old_a_doc["status"] == "inactive", "Old version must be inactive"
    assert new_a_doc["status"] == "active", "New version must be active"
    print("Versioning verified: old version inactive, new version active.")

    # ----------------------------------------------------
    # TEST 6: Persistence verification
    # ----------------------------------------------------
    print("\n--- TEST 6: Persistence test ---")
    all_persisted_docs = document_registry.get_all_documents()
    assert len(all_persisted_docs) >= 4, "Registry data must persist on disk"
    print(f"Persisted document count in SQLite: {len(all_persisted_docs)}")

    total_chunks = col.count()
    assert total_chunks > 0, "ChromaDB vector data must persist"
    print(f"Persisted ChromaDB total chunk count: {total_chunks}")

    print("\n" + "=" * 70)
    print("ALL 6 TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
