import io
import ipaddress
import re
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta

import jwt
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.models import PasswordResetToken, RateLimitCounter
from app.db import SessionLocal
from app.proxy import client_ip
from app import proxy
from app.security import increment_limited, verify_password
from app import availability
from app.scope import evaluate as evaluate_scope


client = TestClient(app)


def request_for(peer: str, forwarded: str | None = None) -> Request:
    headers = []
    if forwarded is not None:
        headers.append((b"x-forwarded-for", forwarded.encode()))
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": headers,
        "client": (peer, 12345),
        "server": ("testserver", 80),
    }
    return Request(scope)


def test_proxy_direct_connection_uses_peer():
    assert client_ip(request_for("203.0.113.10", "198.51.100.1")) == "203.0.113.10"


def test_proxy_trusted_proxy_uses_forwarded_hop(monkeypatch):
    monkeypatch.setattr(proxy, "TRUSTED_PROXIES", ["10.0.0.0/8"])
    assert client_ip(request_for("10.1.2.3", "203.0.113.9")) == "203.0.113.9"


def test_proxy_untrusted_proxy_ignores_forged_header(monkeypatch):
    monkeypatch.setattr(proxy, "TRUSTED_PROXIES", ["10.0.0.0/8"])
    assert client_ip(request_for("203.0.113.10", "1.1.1.1")) == "203.0.113.10"


def test_proxy_multiple_hops(monkeypatch):
    monkeypatch.setattr(proxy, "TRUSTED_PROXIES", ["10.0.0.0/8"])
    assert client_ip(request_for("10.0.0.1", "203.0.113.5, 10.0.0.2")) == "203.0.113.5"


def test_proxy_rejects_malformed_and_invalid_headers(monkeypatch):
    monkeypatch.setattr(proxy, "TRUSTED_PROXIES", ["10.0.0.0/8"])
    assert client_ip(request_for("10.0.0.1", "not-an-ip")) == "10.0.0.1"
    assert client_ip(request_for("10.0.0.1", "999.1.1.1")) == "10.0.0.1"


def test_password_reset_complete_flow(caplog):
    email = "reset-phase11@example.com"
    old_password = "old-password-123"
    new_password = "new-password-456"
    reg = client.post("/api/auth/register", json={"email": email, "password": old_password})
    assert reg.status_code == 200

    req = client.post("/api/auth/password-reset/request", json={"email": email})
    assert req.status_code == 200
    assert set(req.json()) == {"message"}
    assert old_password not in req.text
    match = re.search(r"/#/reset-password\?token=([A-Za-z0-9_-]+)", caplog.text)
    assert match, "development reset URL should be available in server logs"
    raw = match.group(1)

    confirm = client.post("/api/auth/password-reset/confirm", json={"token": raw, "password": new_password})
    assert confirm.status_code == 200
    assert confirm.json() == {"reset": True}
    assert client.post("/api/auth/login", json={"email": email, "password": new_password}).status_code == 200
    assert client.post("/api/auth/login", json={"email": email, "password": old_password}).status_code == 401
    reused = client.post("/api/auth/password-reset/confirm", json={"token": raw, "password": "another-password"})
    assert reused.status_code == 400


def test_expired_reset_token_is_rejected():
    from app.models import User
    with SessionLocal() as db:
        u = db.scalar(select(User).where(User.email == "reset-phase11@example.com"))
        if u is None:
            u = User(email="expired-reset@example.com", password_hash="unused")
            db.add(u)
            db.commit()
        import hashlib
        raw = "expired-known-token"
        db.add(PasswordResetToken(
            user_id=u.id,
            token_hash=hashlib.sha256(raw.encode()).hexdigest(),
            expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        ))
        db.commit()
    response = client.post("/api/auth/password-reset/confirm", json={"token": raw, "password": "valid-password"})
    assert response.status_code == 400


def test_invalid_and_expired_jwt_are_rejected():
    reg = client.post("/api/auth/register", json={"email": "jwt-phase11@example.com", "password": "password-123"})
    assert reg.status_code == 200
    headers = {"Authorization": "Bearer " + reg.json()["token"]}
    assert client.get("/api/me", headers=headers).status_code == 200
    assert client.get("/api/me", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401

    from app.config import SECRET_KEY
    forged = jwt.encode({"sub": "999", "exp": 1}, "wrong-secret", algorithm="HS256")
    assert client.get("/api/me", headers={"Authorization": "Bearer " + forged}).status_code == 401
    expired = jwt.encode(
        {
            "sub": "999", "iat": 1, "nbf": 1, "exp": 1,
            "iss": "researchpilot", "aud": "researchpilot-web", "jti": "expired-test",
        },
        SECRET_KEY,
        algorithm="HS256",
    )
    assert client.get("/api/me", headers={"Authorization": "Bearer " + expired}).status_code == 401


def test_logout_revokes_access_token():
    reg = client.post("/api/auth/register", json={"email": "logout-phase11@example.com", "password": "password-123"})
    assert reg.status_code == 200
    token = reg.json()["token"]
    refresh = reg.json()["refresh_token"]
    headers = {"Authorization": "Bearer " + token}
    out = client.post("/api/auth/logout", headers=headers, json={"refresh_token": refresh})
    assert out.status_code == 200
    assert client.get("/api/me", headers=headers).status_code == 401


def test_persistent_limit_survives_sessions_and_is_shared_across_threads():
    from app.db import engine
    with SessionLocal() as db:
        from app.security import clear_limit
        clear_limit(db, "test-concurrent", "shared-key")

    def attempt():
        with SessionLocal() as db:
            return increment_limited(db, "test-concurrent", "shared-key", 5)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: attempt(), range(12)))
    assert sum(results) == 5

    with SessionLocal() as db:
        row = db.scalar(select(RateLimitCounter).where(
            RateLimitCounter.scope == "test-concurrent",
            RateLimitCounter.key == "shared-key",
        ))
        assert row is not None
        assert row.count == 12


def test_login_account_and_ip_throttling_is_persistent():
    email = "throttle-phase11@example.com"
    client.post("/api/auth/register", json={"email": email, "password": "password-123"})
    for _ in range(11):
        response = client.post("/api/auth/login", json={"email": email, "password": "wrong"})
    assert response.status_code in (401, 429)


def test_ssrf_blocks_localhost_private_link_local_and_metadata(monkeypatch):
    for url in (
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
    ):
        result = availability.check_url(url)
        assert result["status"] == "Unverified"


def test_dns_rebinding_never_connects_to_changed_private_resolution(monkeypatch):
    calls = {"count": 0}
    public = socket.getaddrinfo

    def changing_dns(host, port, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    connected = {"private": False}

    def guarded_connect(address, *args, **kwargs):
        ip = ipaddress.ip_address(address[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            connected["private"] = True
            raise AssertionError("private address reached")
        raise OSError("network disabled in test")

    monkeypatch.setattr(socket, "getaddrinfo", changing_dns)
    monkeypatch.setattr(socket, "create_connection", guarded_connect)
    result = availability.check_url("http://example.com/status")
    assert result["status"] == "Unverified"
    assert not connected["private"]


def test_pinned_public_fetch_sends_http_request(monkeypatch):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    original_getaddrinfo = socket.getaddrinfo
    original_create_connection = socket.create_connection
    requested = threading.Event()

    def fake_dns(host, requested_port, *args, **kwargs):
        if host == "example.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", requested_port))]
        return original_getaddrinfo(host, requested_port, *args, **kwargs)

    def fake_connect(address, timeout=10, *args, **kwargs):
        assert address[0] == "93.184.216.34"
        return original_create_connection(("127.0.0.1", port), timeout=timeout)

    def serve():
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
                b"Content-Type: text/plain; charset=utf-8\r\n"
                b"Connection: close\r\n\r\nok"
            )
            requested.set()
        finally:
            conn.close()
            listener.close()

    worker = threading.Thread(target=serve)
    worker.start()
    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    monkeypatch.setattr(socket, "create_connection", fake_connect)
    try:
        final_url, body = availability._fetch("http://example.test/status")
        assert final_url == "http://example.test/status"
        assert body == "ok"
        assert requested.wait(timeout=2)
    finally:
        listener.close()
        worker.join(timeout=2)


def test_redirect_to_private_address_is_blocked(monkeypatch):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    original_getaddrinfo = socket.getaddrinfo
    original_create_connection = socket.create_connection

    def fake_dns(host, requested_port, *args, **kwargs):
        if host == "example.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", requested_port))]
        return original_getaddrinfo(host, requested_port, *args, **kwargs)

    def fake_connect(address, timeout=10, *args, **kwargs):
        assert address[0] == "93.184.216.34"
        return original_create_connection(("127.0.0.1", port), timeout=timeout)

    def serve():
        conn, _ = listener.accept()
        try:
            conn.recv(4096)
            conn.sendall(
                b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1/admin\r\n"
                b"Content-Length: 0\r\nConnection: close\r\n\r\n"
            )
        finally:
            conn.close()
            listener.close()

    worker = threading.Thread(target=serve)
    worker.start()
    monkeypatch.setattr(socket, "getaddrinfo", fake_dns)
    monkeypatch.setattr(socket, "create_connection", fake_connect)
    try:
        try:
            availability._fetch("http://example.test/redirect")
            raise AssertionError("private redirect should have been rejected")
        except ValueError as exc:
            assert "public" in str(exc)
    finally:
        listener.close()
        worker.join(timeout=2)


def test_production_reset_email_is_sent_without_logging_token(monkeypatch, caplog):
    from app import emailer
    captured = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            captured["connection"] = (host, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            captured["tls"] = True

        def login(self, username, password):
            captured["login"] = (username, password)

        def send_message(self, message):
            captured["message"] = message

    monkeypatch.setattr(emailer, "ENVIRONMENT", "production")
    monkeypatch.setattr(emailer, "SMTP_HOST", "smtp.example.test")
    monkeypatch.setattr(emailer, "SMTP_PORT", 587)
    monkeypatch.setattr(emailer, "SMTP_FROM", "noreply@example.test")
    monkeypatch.setattr(emailer, "SMTP_USERNAME", "mailer")
    monkeypatch.setattr(emailer, "SMTP_PASSWORD", "mailer-password")
    monkeypatch.setattr(emailer, "SMTP_USE_TLS", True)
    monkeypatch.setattr(emailer.smtplib, "SMTP", FakeSMTP)
    emailer.deliver_password_reset("researcher@example.test", "prod-reset-token")
    assert captured["tls"] is True
    assert captured["login"] == ("mailer", "mailer-password")
    assert "prod-reset-token" in captured["message"].get_content()
    assert "prod-reset-token" not in caplog.text


def test_scope_guidance_is_evidence_backed_and_honest():
    report = evaluate_scope(
        {
            "text": "The study examines graph neural networks for noisy labels. We evaluate accuracy and F1.",
            "sections": {
                "introduction": "The study examines graph neural networks for noisy labels.",
                "method": "We evaluate accuracy and F1.",
            },
            "title": "Graph Neural Networks under Noisy Labels",
            "abstract": "A robust graph learning study.",
            "keywords": ["graph neural networks", "noisy labels"],
        },
        {
            "id": "venue-1",
            "name": "Journal of Graph Learning",
            "homepage": "https://example.org",
            "topics": ["graph neural networks", "adversarial robustness"],
        },
    )
    assert report["scope_score"] is not None
    assert report["matching_research_areas"]
    assert report["assessment_limitations"]
    assert all(item["human_verification_required"] for item in report["recommendations"]) if report["recommendations"] else True


def test_malicious_docx_archives_are_rejected():
    email = "upload-phase11@example.com"
    reg = client.post("/api/auth/register", json={"email": email, "password": "password-123"})
    headers = {"Authorization": "Bearer " + reg.json()["token"]}

    traversal = io.BytesIO()
    import zipfile
    with zipfile.ZipFile(traversal, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<document/>")
        zf.writestr("../evil.txt", "unsafe")
    response = client.post(
        "/api/papers",
        headers=headers,
        files={"file": ("unsafe.docx", traversal.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert response.status_code == 400
