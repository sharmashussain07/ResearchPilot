import logging
import smtplib
from email.message import EmailMessage

from .config import (
    ENVIRONMENT, SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD,
    SMTP_FROM, SMTP_USE_TLS, PASSWORD_RESET_URL,
)

logger = logging.getLogger("researchpilot.password_reset")


def reset_url(raw_token: str) -> str:
    if PASSWORD_RESET_URL:
        separator = "&" if "?" in PASSWORD_RESET_URL else "?"
        return f"{PASSWORD_RESET_URL}{separator}token={raw_token}"
    return f"/#/reset-password?token={raw_token}"


def deliver_password_reset(email: str, raw_token: str) -> None:
    link = reset_url(raw_token)
    if ENVIRONMENT != "production":
        logger.warning("Development password reset link for %s: %s", email, link)
        return
    if not SMTP_HOST or not SMTP_FROM:
        raise RuntimeError("Production password reset email is not configured.")

    message = EmailMessage()
    message["Subject"] = "ResearchPilot password reset"
    message["From"] = SMTP_FROM
    message["To"] = email
    message.set_content(
        "A password reset was requested for your ResearchPilot account.\n\n"
        f"Reset link: {link}\n\n"
        "If you did not request this, ignore this email."
    )
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as smtp:
        if SMTP_USE_TLS:
            smtp.starttls()
        if SMTP_USERNAME:
            smtp.login(SMTP_USERNAME, SMTP_PASSWORD)
        smtp.send_message(message)
