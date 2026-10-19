import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional

from email.utils import make_msgid, formatdate

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def is_email_enabled() -> bool:
    """Checks if email notifications are enabled in environment configuration."""
    return os.getenv("EMAIL_NOTIFICATIONS_ENABLED", "false").lower() in ("true", "1", "yes")


def is_log_only_mode() -> bool:
    """Checks if email service is in development log-only mode."""
    return os.getenv("EMAIL_LOG_ONLY", "false").lower() in ("true", "1", "yes")


def get_email_config():
    """Retrieves SMTP configuration settings from environment variables."""
    return {
        "enabled": is_email_enabled(),
        "log_only": is_log_only_mode(),
        "smtp_host": os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
        "smtp_port": int(os.getenv("SMTP_PORT", "587")),
        "smtp_username": os.getenv("SMTP_USERNAME", "").strip(),
        "smtp_password": os.getenv("SMTP_PASSWORD", "").replace(" ", "").strip(),
        "smtp_use_tls": os.getenv("SMTP_USE_TLS", "true").lower() in ("true", "1", "yes"),
        "email_from": os.getenv("EMAIL_FROM", "HR Support Bot <pawarutkarsh1010@gmail.com>").strip(),
        "hr_email": os.getenv("HR_NOTIFICATION_EMAIL", "hrteam.ucc@gmail.com").strip(),
        "frontend_url": os.getenv("FRONTEND_URL", "https://mini-rag-chatbot-psi.vercel.app/").strip(),
    }


def send_email(
    to_email: str,
    subject: str,
    body_text: str,
    body_html: Optional[str] = None
) -> bool:
    """
    Sends an email using configured SMTP settings.
    Includes RFC 5322 anti-spam headers and automatic port fallback (587 <-> 465).
    Guaranteed never to throw an unhandled exception that could break calling workflows.
    Returns True if sent/logged successfully, False otherwise.
    """
    config = get_email_config()

    if not config["enabled"]:
        return False

    if not to_email:
        print("[EmailService] No recipient address provided. Skipping email.")
        return False

    # Dev / Mock / Log-only mode (useful for testing and local dev without live SMTP)
    if config["log_only"]:
        print()
        print("=" * 60)
        print("[EmailService LOG-ONLY NOTIFICATION]")
        print(f"From: {config['email_from']}")
        print(f"To: {to_email}")
        print(f"Subject: {subject}")
        print("-" * 60)
        print(body_text)
        print("=" * 60)
        print()
        return True

    # Check for minimal SMTP host configuration
    if not config["smtp_host"]:
        print("[EmailService] SMTP_HOST not configured. Email skipped.")
        return False

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = config["email_from"]
        msg["To"] = to_email
        msg["Date"] = formatdate(localtime=True)
        msg["Message-ID"] = make_msgid(domain="gmail.com")
        msg["Reply-To"] = config["email_from"]

        # Attach plain text version
        msg.attach(MIMEText(body_text, "plain", "utf-8"))

        # Attach optional HTML version
        if body_html:
            msg.attach(MIMEText(body_html, "html", "utf-8"))

        # Dual-port fallback for reliable cloud delivery (ports 587 & 465)
        primary_port = config["smtp_port"]
        fallback_port = 465 if primary_port != 465 else 587
        ports_to_try = [primary_port, fallback_port]
        last_err = None

        for port in ports_to_try:
            try:
                if port == 465:
                    server = smtplib.SMTP_SSL(config["smtp_host"], port, timeout=12)
                else:
                    server = smtplib.SMTP(config["smtp_host"], port, timeout=12)
                    if config["smtp_use_tls"]:
                        server.starttls()

                if config["smtp_username"] and config["smtp_password"]:
                    server.login(config["smtp_username"], config["smtp_password"])

                server.sendmail(config["email_from"], [to_email], msg.as_string())
                server.quit()

                print(f"[EmailService] Notification successfully sent to {to_email} via port {port} (Subject: '{subject}')")
                return True
            except Exception as err:
                last_err = err
                print(f"[EmailService WARNING] Failed on port {port}: {err}. Trying fallback...")

        print(f"[EmailService ERROR] All ports failed to send email to {to_email}: {last_err}")
        return False

    except Exception as e:
        print(f"[EmailService ERROR] Failed to send email to {to_email}: {e}")
        return False


def check_email_health() -> dict:
    """Diagnostic check to test SMTP connectivity and configuration."""
    config = get_email_config()
    status_info = {
        "enabled": config["enabled"],
        "log_only": config["log_only"],
        "smtp_host": config["smtp_host"],
        "smtp_port": config["smtp_port"],
        "smtp_username": config["smtp_username"],
        "has_password": bool(config["smtp_password"]),
        "hr_recipient": config["hr_email"],
        "connection_test": "skipped",
    }
    if not config["enabled"]:
        status_info["connection_test"] = "disabled_in_env"
        return status_info

    try:
        primary_port = config["smtp_port"]
        if primary_port == 465:
            server = smtplib.SMTP_SSL(config["smtp_host"], primary_port, timeout=8)
        else:
            server = smtplib.SMTP(config["smtp_host"], primary_port, timeout=8)
            if config["smtp_use_tls"]:
                server.starttls()
        if config["smtp_username"] and config["smtp_password"]:
            server.login(config["smtp_username"], config["smtp_password"])
        server.quit()
        status_info["connection_test"] = f"connected_and_authenticated_via_port_{primary_port}"
    except Exception as e:
        status_info["connection_test"] = f"error: {str(e)}"

    return status_info


def notify_hr_new_request(
    request_id: str,
    employee_username: str,
    question: str,
    created_at: str
) -> bool:
    """
    Sends a notification email to the HR team when a new employee request is created.
    """
    config = get_email_config()
    hr_recipient = config["hr_email"]

    subject = f"New HR Request - {request_id}"
    body_text = f"""Hello HR Team,

A new employee support request has been submitted to the HR queue.

Request ID: {request_id}
Employee: {employee_username}
Created At: {created_at}
Status: Pending

Employee Question:
"{question}"

Please open the HR Portal to review details and submit an official response.

-- HR RAG Assistant System
"""

    body_html = f"""
<div style="font-family: Arial, sans-serif; line-height: 1.6; color: #1e293b; max-width: 600px; margin: 0 auto; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px;">
  <h2 style="color: #2563eb; margin-top: 0;">New HR Support Request</h2>
  <p>A new employee support request has been submitted to the HR queue.</p>
  
  <table style="width: 100%; border-collapse: collapse; margin: 16px 0;">
    <tr><td style="padding: 6px 0; color: #64748b; width: 120px;"><strong>Request ID:</strong></td><td><strong>{request_id}</strong></td></tr>
    <tr><td style="padding: 6px 0; color: #64748b;"><strong>Employee:</strong></td><td>{employee_username}</td></tr>
    <tr><td style="padding: 6px 0; color: #64748b;"><strong>Submitted:</strong></td><td>{created_at}</td></tr>
    <tr><td style="padding: 6px 0; color: #64748b;"><strong>Status:</strong></td><td><span style="background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 12px; font-weight: bold; font-size: 12px;">Pending</span></td></tr>
  </table>

  <div style="background: #f8fafc; border-left: 4px solid #3b82f6; padding: 12px 16px; margin: 16px 0; border-radius: 4px;">
    <strong>Employee Question:</strong>
    <p style="margin: 6px 0 0 0; font-style: italic;">"{question}"</p>
  </div>

  <div style="text-align: center; margin: 24px 0;">
    <a href="{config['frontend_url']}" style="background-color: #2563eb; color: #ffffff; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; font-size: 14px; display: inline-block;">Open HR Portal & Respond</a>
  </div>

  <p style="margin-top: 24px; font-size: 13px; color: #64748b; text-align: center;">HR RAG Assistant Automated Notification</p>
</div>
"""
    return send_email(to_email=hr_recipient, subject=subject, body_text=body_text, body_html=body_html)


def notify_employee_request_resolved(
    request_id: str,
    employee_email: str,
    question: str,
    hr_response: str,
    status: str = "Resolved",
    resolved_at: Optional[str] = None
) -> bool:
    """
    Sends a notification email to the employee when HR responds to their request.
    """
    config = get_email_config()
    subject = f"HR Response - {request_id}"
    body_text = f"""Hello,

Your HR support request ({request_id}) has received an official response.

Original Question:
"{question}"

HR Response:
"{hr_response}"

Status: {status}

You can also view this response directly in the HR Assistant Portal under "My HR Requests":
{config['frontend_url']}

-- HR Support Team
"""

    body_html = f"""
<div style="font-family: Arial, sans-serif; line-height: 1.6; color: #1e293b; max-width: 600px; margin: 0 auto; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px;">
  <h2 style="color: #059669; margin-top: 0;">💬 HR Request Response</h2>
  <p>Your HR support request (<strong>{request_id}</strong>) has received an official response.</p>
  
  <div style="background: #f8fafc; border-left: 4px solid #94a3b8; padding: 10px 14px; margin: 14px 0; border-radius: 4px;">
    <strong>Your Question:</strong>
    <p style="margin: 4px 0 0 0; color: #334155;">"{question}"</p>
  </div>

  <div style="background: #ecfdf5; border-left: 4px solid #10b981; padding: 12px 16px; margin: 16px 0; border-radius: 4px;">
    <strong style="color: #065f46;">Official HR Response:</strong>
    <p style="margin: 6px 0 0 0; color: #0f172a; white-space: pre-wrap;">{hr_response}</p>
  </div>

  <div style="text-align: center; margin: 24px 0;">
    <a href="{config['frontend_url']}" style="background-color: #059669; color: #ffffff; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; font-size: 14px; display: inline-block;">Open Employee Portal</a>
  </div>

  <p style="font-size: 13px; color: #64748b; margin-top: 20px; text-align: center;">
    Status: <strong>{status}</strong> {f'• Resolved at: {resolved_at}' if resolved_at else ''}
  </p>
</div>
"""
    return send_email(to_email=employee_email, subject=subject, body_text=body_text, body_html=body_html)
