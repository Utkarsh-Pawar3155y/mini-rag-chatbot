"""
test_email.py
-------------
Quick standalone tester for Email Notifications.

Usage:
    python test_email.py [recipient_email]

If recipient_email is not passed, it sends a test email to HR_NOTIFICATION_EMAIL.
"""

import os
import sys
from dotenv import load_dotenv

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

load_dotenv()

import email_service


def main():
    config = email_service.get_email_config()
    print("=" * 60)
    print("HR RAG Chatbot - Email Notification Diagnostic Tool")
    print("=" * 60)
    print(f"EMAIL_NOTIFICATIONS_ENABLED: {config['enabled']}")
    print(f"EMAIL_LOG_ONLY:             {config['log_only']}")
    print(f"SMTP_HOST:                  {config['smtp_host']}")
    print(f"SMTP_PORT:                  {config['smtp_port']}")
    print(f"SMTP_USERNAME:              {config['smtp_username'] or '(not set)'}")
    print(f"SMTP_PASSWORD:              {'*' * len(config['smtp_password']) if config['smtp_password'] else '(not set)'}")
    print(f"SMTP_USE_TLS:               {config['smtp_use_tls']}")
    print(f"EMAIL_FROM:                 {config['email_from']}")
    print(f"HR_NOTIFICATION_EMAIL:       {config['hr_email']}")
    print(f"FRONTEND_URL:               {config['frontend_url']}")
    print("=" * 60)

    if not config["enabled"]:
        print("\n[!] WARNING: EMAIL_NOTIFICATIONS_ENABLED is false in .env.")
        print("To send real emails, set in backend/.env:")
        print("EMAIL_NOTIFICATIONS_ENABLED=true")
        print("SMTP_HOST=smtp.gmail.com")
        print("SMTP_PORT=587")
        print("SMTP_USERNAME=your_email@gmail.com")
        print("SMTP_PASSWORD=your_16_char_app_password")
        print("EMAIL_FROM=HR Support Bot <your_email@gmail.com>")
        print("HR_NOTIFICATION_EMAIL=your_email@gmail.com\n")
        return

    recipient = sys.argv[1] if len(sys.argv) > 1 else config["hr_email"]
    if not recipient or recipient == "hr@example.com":
        print("\n[!] Please specify a valid recipient email:")
        print("    python test_email.py your_email@gmail.com")
        return

    print(f"\nAttempting to send test email to: {recipient} ...")

    subject = "HR Assistant - Email Notification Test"
    body_text = f"""Hello,

This is a test notification from your HR RAG Assistant chatbot system!
If you received this email, your SMTP configuration is 100% working and ready for production.

-- HR Support Team
"""
    body_html = f"""
<div style="font-family: Arial, sans-serif; line-height: 1.6; color: #1e293b; max-width: 600px; margin: 0 auto; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px;">
  <h2 style="color: #2563eb; margin-top: 0;">🎉 Email System Working!</h2>
  <p>This is a test notification from your <strong>HR RAG Assistant</strong> chatbot system.</p>
  <p>Your SMTP credentials are authenticated and email notifications are fully active.</p>
  
  <div style="text-align: center; margin: 24px 0;">
    <a href="{config['frontend_url']}" style="background-color: #2563eb; color: #ffffff; padding: 12px 24px; text-decoration: none; border-radius: 6px; font-weight: bold; font-size: 14px; display: inline-block;">Open HR Assistant</a>
  </div>
  
  <p style="font-size: 13px; color: #64748b; text-align: center;">HR RAG Assistant Automated Test</p>
</div>
"""

    success = email_service.send_email(
        to_email=recipient,
        subject=subject,
        body_text=body_text,
        body_html=body_html
    )

    if success:
        print("\n[SUCCESS] Test email sent successfully! Please check your inbox (or spam folder).")
    else:
        print("\n[FAILED] Could not send email. Please verify your SMTP credentials in .env.")


if __name__ == "__main__":
    main()
