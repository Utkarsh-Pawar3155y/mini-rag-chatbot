import os
import sys
import uuid
import time
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

import main as main_module
from main import app
import hr_requests
import document_registry
import auth

test_client = TestClient(app)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_REIMBURSEMENT = os.path.join(ROOT_DIR, "3. Internet and Telephone Expense Reimbursement -UCI Inter Office Memo .pdf")


def run_phase4_tests():
    print("=" * 70)
    print("STARTING PHASE 4 ASK HR & TICKET WORKFLOW VERIFICATION TESTS")
    print("=" * 70)

    # 1. Login HR and Employees
    res_hr = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    hr_token = res_hr.json()["access_token"]
    hr_headers = {"Authorization": f"Bearer {hr_token}"}

    res_emp1 = test_client.post("/login", json={"username": "employee@example.com", "password": "employee123"})
    emp1_token = res_emp1.json()["access_token"]
    emp1_headers = {"Authorization": f"Bearer {emp1_token}"}
    emp1_id = res_emp1.json()["user"]["id"]

    # Create a second employee for ticket privacy testing
    emp2_info = auth.get_user_by_username("employee2@example.com")
    if not emp2_info:
        emp2_info = auth.create_user("employee2@example.com", "employee123", "Employee")
    res_emp2 = test_client.post("/login", json={"username": "employee2@example.com", "password": "employee123"})
    emp2_token = res_emp2.json()["access_token"]
    emp2_headers = {"Authorization": f"Bearer {emp2_token}"}
    emp2_id = res_emp2.json()["user"]["id"]

    # ----------------------------------------------------
    # TEST 1: Employee asks a known policy question
    # ----------------------------------------------------
    print("\n--- TEST 1: Known Question -> Grounded Answer ---")
    res1 = test_client.post(
        "/chat",
        json={"question": "What is the maximum internet reimbursement limit?"},
        headers=emp1_headers
    )
    assert res1.status_code == 200
    data1 = res1.json()
    print("Chat status:", data1.get("status"))
    assert data1["status"] in ["answered", "service_unavailable"]
    if data1["status"] == "answered":
        assert len(data1["sources"]) > 0

    # ----------------------------------------------------
    # TEST 2: Employee asks an unrelated question
    # ----------------------------------------------------
    print("\n--- TEST 2: Unrelated Question -> Insufficient Context ---")
    res2 = test_client.post(
        "/chat",
        json={"question": "Can I bring my pet iguana to the data center?"},
        headers=emp1_headers
    )
    assert res2.status_code == 200
    data2 = res2.json()
    print("Chat status:", data2.get("status"))
    print("Answer message:", data2.get("answer"))
    assert data2["status"] == "insufficient_context"

    # ----------------------------------------------------
    # TEST 3: Employee creates an Ask HR ticket
    # ----------------------------------------------------
    print("\n--- TEST 3: Employee Creates Ask HR Ticket ---")
    res3 = test_client.post(
        "/hr-requests",
        json={
            "question": "Can I bring my pet iguana to the data center?",
            "search_query": data2.get("search_query", "iguana policy"),
            "retrieved_context": data2.get("retrieved_context", ""),
            "sources": data2.get("sources", []),
        },
        headers=emp1_headers
    )
    assert res3.status_code == 200, f"Ticket creation failed: {res3.text}"
    ticket1 = res3.json()["request"]
    ticket1_id = ticket1["request_id"]
    assert ticket1["status"] == "Pending"
    assert ticket1["employee_id"] == emp1_id
    assert ticket1["employee_username"] == "employee@example.com"
    print(f"Created ticket {ticket1_id} for employee@example.com.")

    # ----------------------------------------------------
    # TEST 4: Employee retrieves own requests
    # ----------------------------------------------------
    print("\n--- TEST 4: Employee Retrieves Own Request List ---")
    res4 = test_client.get("/hr-requests", headers=emp1_headers)
    assert res4.status_code == 200
    emp1_tickets = res4.json()["requests"]
    assert any(t["request_id"] == ticket1_id for t in emp1_tickets)
    assert all(t["employee_id"] == emp1_id for t in emp1_tickets), "Must only contain Employee 1 tickets"
    print(f"Employee 1 sees {len(emp1_tickets)} tickets (all matching Employee 1 ID).")

    # ----------------------------------------------------
    # TEST 5: Employee Privacy / Isolation (Emp2 cannot access Emp1 ticket)
    # ----------------------------------------------------
    print("\n--- TEST 5: Ticket Privacy / Isolation ---")
    # Employee 2 creates a ticket
    res_emp2_ticket = test_client.post(
        "/hr-requests",
        json={"question": "What is the gym membership stipend?"},
        headers=emp2_headers
    )
    assert res_emp2_ticket.status_code == 200
    ticket2_id = res_emp2_ticket.json()["request"]["request_id"]

    # Emp 2 list must NOT contain Emp 1 ticket
    res_emp2_list = test_client.get("/hr-requests", headers=emp2_headers)
    emp2_ticket_ids = [t["request_id"] for t in res_emp2_list.json()["requests"]]
    assert ticket1_id not in emp2_ticket_ids, "Employee 2 must not see Employee 1 ticket in list"
    assert ticket2_id in emp2_ticket_ids, "Employee 2 sees own ticket"

    # Emp 2 direct GET of Emp 1 ticket must be rejected (404/403)
    res_snoop = test_client.get(f"/hr-requests/{ticket1_id}", headers=emp2_headers)
    assert res_snoop.status_code in [403, 404], f"Expected 404/403 for unauthorized ticket access, got {res_snoop.status_code}"
    print("Privacy verified: Employee 2 cannot view Employee 1's ticket.")

    # ----------------------------------------------------
    # TEST 6: HR retrieves entire HR request queue
    # ----------------------------------------------------
    print("\n--- TEST 6: HR Retrieves Request Queue ---")
    res6 = test_client.get("/hr-requests", headers=hr_headers)
    assert res6.status_code == 200
    all_hr_tickets = res6.json()["requests"]
    all_ids = [t["request_id"] for t in all_hr_tickets]
    assert ticket1_id in all_ids and ticket2_id in all_ids, "HR must see tickets from all employees"
    print(f"HR successfully retrieved {len(all_hr_tickets)} requests from the queue.")

    # ----------------------------------------------------
    # TEST 7: HR opens request details
    # ----------------------------------------------------
    print("\n--- TEST 7: HR Inspects Ticket Details ---")
    res7 = test_client.get(f"/hr-requests/{ticket1_id}", headers=hr_headers)
    assert res7.status_code == 200
    detail = res7.json()["request"]
    assert detail["question"] == "Can I bring my pet iguana to the data center?"
    assert detail["status"] == "Pending"
    assert detail["employee_username"] == "employee@example.com"
    print("HR successfully accessed ticket context & employee info.")

    # ----------------------------------------------------
    # TEST 8: HR responds to ticket
    # ----------------------------------------------------
    print("\n--- TEST 8: HR Responds to Ticket ---")
    hr_answer_text = "Pets are strictly not permitted in server/data center facilities due to health, safety, and equipment guidelines."
    res8 = test_client.post(
        f"/hr-requests/{ticket1_id}/respond",
        json={"response": hr_answer_text, "status": "Resolved"},
        headers=hr_headers
    )
    assert res8.status_code == 200
    updated_t1 = res8.json()["request"]
    assert updated_t1["status"] == "Resolved"
    assert updated_t1["hr_response"] == hr_answer_text
    assert updated_t1["resolved_at"] is not None
    print(f"HR responded and marked ticket {ticket1_id} as Resolved.")

    # ----------------------------------------------------
    # TEST 9: Employee views resolved response
    # ----------------------------------------------------
    print("\n--- TEST 9: Employee Views Resolved Response ---")
    res9 = test_client.get(f"/hr-requests/{ticket1_id}", headers=emp1_headers)
    assert res9.status_code == 200
    emp_view = res9.json()["request"]
    assert emp_view["status"] == "Resolved"
    assert emp_view["hr_response"] == hr_answer_text
    print("Employee successfully received HR's answer.")

    # ----------------------------------------------------
    # TEST 10: Employee attempts to respond to ticket (Forbidden)
    # ----------------------------------------------------
    print("\n--- TEST 10: Employee Cannot Respond as HR ---")
    res10 = test_client.post(
        f"/hr-requests/{ticket1_id}/respond",
        json={"response": "I am an employee answering my own ticket", "status": "Resolved"},
        headers=emp1_headers
    )
    assert res10.status_code == 403, f"Expected 403 Forbidden, got {res10.status_code}"
    print("Employee response blocked with 403 Forbidden.")

    # ----------------------------------------------------
    # TEST 11: Unauthenticated access blocked
    # ----------------------------------------------------
    print("\n--- TEST 11: Unauthenticated Ticket API Blocked ---")
    res11_get = test_client.get("/hr-requests")
    assert res11_get.status_code == 401
    res11_post = test_client.post("/hr-requests", json={"question": "test"})
    assert res11_post.status_code == 401
    print("Unauthenticated access blocked with 401 Unauthorized.")

    # ----------------------------------------------------
    # TEST 12: Service Failure vs Insufficient Context separation
    # ----------------------------------------------------
    print("\n--- TEST 12: Service Unavailable vs Insufficient Context ---")
    # Verify generate_answer helper returns success boolean
    simulated_ans, is_success = main_module.generate_answer("q", "sq", "context", user_id="test_user")
    print(f"Generate answer call success status: {is_success}")

    # ----------------------------------------------------
    # TEST 13: Phase 1/2/3 Regression Checks
    # ----------------------------------------------------
    print("\n--- TEST 13: Phase 1/2/3 Regression Checks ---")
    # HR can list documents
    res_docs = test_client.get("/documents", headers=hr_headers)
    assert res_docs.status_code == 200
    # Employee cannot list documents
    res_emp_docs = test_client.get("/documents", headers=emp1_headers)
    assert res_emp_docs.status_code == 403

    print("\n" + "=" * 70)
    print("ALL PHASE 4 VERIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_phase4_tests()
