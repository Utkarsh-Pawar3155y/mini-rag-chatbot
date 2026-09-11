import os
import sys
import uuid
import smtplib
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Ensure backend directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

os.environ["EMAIL_NOTIFICATIONS_ENABLED"] = "false"
os.environ["EMAIL_LOG_ONLY"] = "false"
os.environ["HR_NOTIFICATION_EMAIL"] = "hr-team@company.com"

from main import app
import auth
import hr_requests
import hr_knowledge
import email_service

test_client = TestClient(app)


def run_phase6_tests():
    print("=" * 70)
    print("STARTING PHASE 6 EMAIL NOTIFICATION VERIFICATION TESTS")
    print("=" * 70)

    # Initialize databases
    auth.init_user_db()
    auth.seed_default_users()
    hr_requests.init_requests_db()
    hr_knowledge.init_knowledge_db()

    # 1. Login as employee
    resp_emp = test_client.post("/login", json={"username": "employee@example.com", "password": "employee123"})
    assert resp_emp.status_code == 200, f"Employee login failed: {resp_emp.text}"
    emp_token = resp_emp.json()["access_token"]
    emp_headers = {"Authorization": f"Bearer {emp_token}"}
    print("[PASS] Employee authentication successful.")

    # 2. Login as HR
    resp_hr = test_client.post("/login", json={"username": "hr@example.com", "password": "hr123"})
    assert resp_hr.status_code == 200, f"HR login failed: {resp_hr.text}"
    hr_token = resp_hr.json()["access_token"]
    hr_headers = {"Authorization": f"Bearer {hr_token}"}
    print("[PASS] HR authentication successful.")

    # ----------------------------------------------------
    # TEST 1: Config Parsing & Defaults
    # ----------------------------------------------------
    print("\n--- TEST 1: Email Service Configuration Retrieval ---")
    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true", "EMAIL_LOG_ONLY": "true", "HR_NOTIFICATION_EMAIL": "hr-alerts@test.org"}):
        cfg = email_service.get_email_config()
        assert cfg["enabled"] is True, "Expected enabled=True"
        assert cfg["log_only"] is True, "Expected log_only=True"
        assert cfg["hr_email"] == "hr-alerts@test.org"

    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "false", "EMAIL_LOG_ONLY": "false"}):
        cfg_disabled = email_service.get_email_config()
        assert cfg_disabled["enabled"] is False, "Expected enabled=False"
        assert cfg_disabled["log_only"] is False, "Expected log_only=False"
    print("[PASS] Email configuration and environment parsing verified.")

    # ----------------------------------------------------
    # TEST 2: Log-Only Dev Mode
    # ----------------------------------------------------
    print("\n--- TEST 2: Log-Only Development Mode ---")
    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true", "EMAIL_LOG_ONLY": "true"}):
        ok_hr = email_service.notify_hr_new_request(
            request_id="REQ-TEST-LOG-01",
            employee_username="employee@example.com",
            question="What are the remote work hours?",
            created_at="2026-09-09T10:00:00Z"
        )
        assert ok_hr is True, "Expected notify_hr_new_request to return True in log-only mode"

        ok_emp = email_service.notify_employee_request_resolved(
            request_id="REQ-TEST-LOG-01",
            employee_email="employee@example.com",
            question="What are the remote work hours?",
            hr_response="Core hours are 10:00 AM to 4:00 PM.",
            status="Resolved"
        )
        assert ok_emp is True, "Expected notify_employee_request_resolved to return True in log-only mode"
    print("[PASS] Log-only mode renders messages without live SMTP connection.")

    # ----------------------------------------------------
    # TEST 3: SMTP Protocol Unit Test
    # ----------------------------------------------------
    print("\n--- TEST 3: SMTP Protocol Transmission Unit Test ---")
    with patch.dict(os.environ, {
        "EMAIL_NOTIFICATIONS_ENABLED": "true",
        "EMAIL_LOG_ONLY": "false",
        "SMTP_HOST": "smtp.testserver.internal",
        "SMTP_PORT": "587",
        "SMTP_USERNAME": "smtp_user",
        "SMTP_PASSWORD": "smtp_password",
        "SMTP_USE_TLS": "true"
    }):
        with patch("smtplib.SMTP") as mock_smtp_cls:
            mock_server = MagicMock()
            mock_smtp_cls.return_value = mock_server

            success = email_service.send_email(
                to_email="test-recipient@example.com",
                subject="Test Subject",
                body_text="Hello World Plaintext",
                body_html="<p>Hello World HTML</p>"
            )
            assert success is True, "Expected send_email to return True"
            mock_smtp_cls.assert_called_with("smtp.testserver.internal", 587, timeout=5)
            mock_server.starttls.assert_called_once()
            mock_server.login.assert_called_with("smtp_user", "smtp_password")
            mock_server.sendmail.assert_called_once()
            mock_server.quit.assert_called_once()
    print("[PASS] SMTP protocol connection, TLS, login, and sendmail verified.")

    # ----------------------------------------------------
    # TEST 4: Ticket Creation with Email Disabled
    # ----------------------------------------------------
    print("\n--- TEST 4: Ticket Creation with Email Notifications Disabled ---")
    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "false", "EMAIL_LOG_ONLY": "false"}):
        with patch("smtplib.SMTP") as mock_smtp_disabled:
            # Also verify unit behavior: send_email returns False directly
            direct_send_res = email_service.send_email("hr@example.com", "Test", "Body")
            assert direct_send_res is False, "send_email should return False when disabled"

            res_disabled = test_client.post(
                "/hr-requests",
                headers=emp_headers,
                json={
                    "question": "Can I roll over unused vacation days?",
                    "search_query": "vacation rollover policy",
                    "retrieved_context": "Policy sample text",
                    "sources": [{"title": "Leave Policy", "page": 2}]
                }
            )
            assert res_disabled.status_code == 200, f"Ticket creation failed: {res_disabled.text}"
            ticket_data = res_disabled.json()["request"]
            assert ticket_data["status"] == "Pending"
            mock_smtp_disabled.assert_not_called()
    print("[PASS] Ticket created successfully without initiating SMTP when disabled.")

    # ----------------------------------------------------
    # TEST 5: Ticket Creation Triggers HR Email
    # ----------------------------------------------------
    print("\n--- TEST 5: Ticket Creation Triggers HR Notification ---")
    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true", "HR_NOTIFICATION_EMAIL": "hr-team@company.com"}):
        with patch("email_service.send_email", return_value=True) as mock_send_hr:
            res_notify = test_client.post(
                "/hr-requests",
                headers=emp_headers,
                json={
                    "question": "Is dental care covered under international travel insurance?",
                    "search_query": "travel dental coverage",
                    "retrieved_context": "Context details",
                    "sources": [{"title": "Insurance Policy", "page": 5}]
                }
            )
            assert res_notify.status_code == 200, f"Ticket creation failed: {res_notify.text}"
            req_id_notify = res_notify.json()["request"]["request_id"]

            mock_send_hr.assert_called_once()
            call_kwargs = mock_send_hr.call_args[1]
            assert call_kwargs["to_email"] == "hr-team@company.com"
            assert req_id_notify in call_kwargs["subject"]
            assert "dental care" in call_kwargs["body_text"]
            assert "employee@example.com" in call_kwargs["body_text"]
    print(f"[PASS] HR email notification dispatched with request ID: {req_id_notify}")

    # ----------------------------------------------------
    # TEST 6: Fault Isolation - SMTP Failure on Ticket Creation
    # ----------------------------------------------------
    print("\n--- TEST 6: Fault Isolation - SMTP Failure on Ticket Creation ---")
    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true"}):
        with patch("email_service.send_email", side_effect=Exception("SMTP Connection Timeout: 504 Gateway Timeout")):
            res_fault1 = test_client.post(
                "/hr-requests",
                headers=emp_headers,
                json={
                    "question": "What is the pet insurance benefit policy?",
                    "search_query": "pet insurance",
                    "retrieved_context": "",
                    "sources": []
                }
            )
            # Ticket creation MUST succeed (200 OK) even if email fails
            assert res_fault1.status_code == 200, f"Ticket creation should succeed despite SMTP error: {res_fault1.text}"
            req_id_fault1 = res_fault1.json()["request"]["request_id"]

            # Verify persisted in database
            saved_req = hr_requests.get_request_by_id(req_id_fault1)
            assert saved_req is not None
            assert saved_req["question"] == "What is the pet insurance benefit policy?"
    print("[PASS] Ticket creation remained fully operational (200 OK) when SMTP failed.")

    # ----------------------------------------------------
    # TEST 7: HR Response Triggers Employee Notification
    # ----------------------------------------------------
    print("\n--- TEST 7: HR Response Triggers Employee Notification ---")
    ticket_q7 = test_client.post(
        "/hr-requests",
        headers=emp_headers,
        json={"question": "What is the annual education reimbursement cap?"}
    ).json()["request"]["request_id"]

    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true"}):
        with patch("email_service.send_email", return_value=True) as mock_send_emp:
            res_respond = test_client.post(
                f"/hr-requests/{ticket_q7}/respond",
                headers=hr_headers,
                json={
                    "response": "The annual education reimbursement cap is $2,000 per employee.",
                    "status": "Resolved",
                    "save_as_knowledge": False
                }
            )
            assert res_respond.status_code == 200, f"HR respond failed: {res_respond.text}"
            assert res_respond.json()["request"]["status"] == "Resolved"

            mock_send_emp.assert_called_once()
            emp_call_kwargs = mock_send_emp.call_args[1]
            assert "employee@example.com" in emp_call_kwargs["to_email"]
            assert ticket_q7 in emp_call_kwargs["subject"]
            assert "$2,000" in emp_call_kwargs["body_text"]
            assert "Resolved" in emp_call_kwargs["body_text"]
    print(f"[PASS] Employee notification dispatched for ticket {ticket_q7}.")

    # ----------------------------------------------------
    # TEST 8: Fault Isolation - SMTP Failure on HR Response
    # ----------------------------------------------------
    print("\n--- TEST 8: Fault Isolation - SMTP Failure on HR Response ---")
    ticket_q8 = test_client.post(
        "/hr-requests",
        headers=emp_headers,
        json={"question": "How do I claim gym subsidy?"}
    ).json()["request"]["request_id"]

    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true"}):
        with patch("email_service.send_email", side_effect=Exception("SMTP Authentication Rejected")):
            res_fault2 = test_client.post(
                f"/hr-requests/{ticket_q8}/respond",
                headers=hr_headers,
                json={
                    "response": "Submit gym receipts to wellness@company.com monthly.",
                    "status": "Resolved",
                    "save_as_knowledge": True,
                    "knowledge_type": "benefit_policy"
                }
            )
            # Response resolution MUST succeed (200 OK) even if email fails
            assert res_fault2.status_code == 200, f"HR response should succeed despite SMTP error: {res_fault2.text}"
            assert res_fault2.json()["request"]["status"] == "Resolved"

            # Check database persistence
            saved_resp_ticket = hr_requests.get_request_by_id(ticket_q8)
            assert saved_resp_ticket["status"] == "Resolved"
            assert "wellness@company.com" in saved_resp_ticket["hr_response"]
            assert res_fault2.json().get("knowledge") is not None
    print("[PASS] HR response & knowledge creation succeeded (200 OK) despite email failure.")

    # ----------------------------------------------------
    # TEST 9: Sanitized Email Content (No Context Leaks)
    # ----------------------------------------------------
    print("\n--- TEST 9: Sanitized Email Content (No Context Leaks) ---")
    with patch.dict(os.environ, {"EMAIL_NOTIFICATIONS_ENABLED": "true"}):
        with patch("email_service.send_email") as mock_send_leak:
            test_client.post(
                "/hr-requests",
                headers=emp_headers,
                json={
                    "question": "What is the notice period for engineering leads?",
                    "search_query": "notice period engineering lead",
                    "retrieved_context": "CONFIDENTIAL_INTERNAL_SYSTEM_CHUNKS_VECTOR_RAW_DATA",
                    "sources": [{"title": "Internal Doc", "page": 1}]
                }
            )
            mock_send_leak.assert_called_once()
            leak_body = mock_send_leak.call_args[1]["body_text"]
            assert "CONFIDENTIAL_INTERNAL_SYSTEM_CHUNKS_VECTOR_RAW_DATA" not in leak_body
    print("[PASS] Verified email bodies contain only clean user-facing summaries.")

    # ----------------------------------------------------
    # TEST 10: RBAC Security Enforcement
    # ----------------------------------------------------
    print("\n--- TEST 10: RBAC Security Enforcement on HR Endpoints ---")
    ticket_rbac = test_client.post(
        "/hr-requests",
        headers=emp_headers,
        json={"question": "Test RBAC restriction"}
    ).json()["request"]["request_id"]

    # Employee attempting to respond -> 403 Forbidden
    resp_emp_respond = test_client.post(
        f"/hr-requests/{ticket_rbac}/respond",
        headers=emp_headers,
        json={"response": "Attempting unauthorized resolution"}
    )
    assert resp_emp_respond.status_code == 403, f"Expected 403 Forbidden, got {resp_emp_respond.status_code}"

    # Unauthenticated attempt -> 401 Unauthorized
    resp_unauth = test_client.post(
        f"/hr-requests/{ticket_rbac}/respond",
        json={"response": "Attempting unauthenticated resolution"}
    )
    assert resp_unauth.status_code == 401, f"Expected 401 Unauthorized, got {resp_unauth.status_code}"
    print("[PASS] RBAC protection properly enforced (403 for Employee, 401 for Unauthenticated).")

    print("\n" + "=" * 70)
    print("ALL 10 PHASE 6 EMAIL NOTIFICATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_phase6_tests()
