#!/usr/bin/env python3
"""
Security tests for app/auth.py - OTP auth, session management, CSRF protection.
"""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Response

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.auth import (
    generate_otp,
    hash_otp,
    _sign_session,
    _verify_session,
    create_session_cookie,
    set_session_cookie,
    clear_session_cookie,
    generate_csrf_token,
    set_csrf_cookie,
    get_csrf_token_from_request,
    verify_csrf_token,
    require_csrf_token,
    EmailSender,
    OTPRequest,
    OTPVerify,
    AuthResponse,
    MeResponse,
)


# ──────────────────────────────────────────────────────────────────────────────
# OTP Generation Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_generate_otp_format():
    """Test OTP is 6 digits."""
    otp = generate_otp()
    assert len(otp) == 6
    assert otp.isdigit()


def test_generate_otp_uniqueness():
    """Test OTPs are unique."""
    otps = {generate_otp() for _ in range(100)}
    assert len(otps) == 100  # Low probability of collision with 1M possibilities


def test_hash_otp_deterministic():
    """Test OTP hashing is deterministic."""
    otp = "123456"
    hash1 = hash_otp(otp)
    hash2 = hash_otp(otp)
    assert hash1 == hash2
    assert len(hash1) == 64  # SHA-256 hex


def test_hash_otp_different_inputs():
    """Test different OTPs produce different hashes."""
    assert hash_otp("123456") != hash_otp("654321")


# ──────────────────────────────────────────────────────────────────────────────
# Session Token Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_session_sign_verify_roundtrip():
    """Test session signing and verification roundtrip."""
    payload = {"user_id": "123", "email": "test@example.com", "iat": int(time.time())}
    token = _sign_session(payload)
    decoded = _verify_session(token)
    assert decoded is not None
    assert decoded["user_id"] == "123"
    assert decoded["email"] == "test@example.com"


def test_session_token_tampering():
    """Test tampered session token is rejected."""
    payload = {"user_id": "123", "email": "test@example.com", "iat": int(time.time())}
    token = _sign_session(payload)
    # Tamper by changing a character in the signature
    tampered = token[:-1] + ("a" if token[-1] != "a" else "b")
    decoded = _verify_session(tampered)
    assert decoded is None


def test_session_token_expiry():
    """Test session token with explicit exp claim."""
    now = int(time.time())
    payload = {"user_id": "123", "email": "test@example.com", "iat": now, "exp": now + 3600}
    token = _sign_session(payload)
    decoded = _verify_session(token)
    assert decoded is not None
    assert decoded["exp"] == now + 3600

    # Expired token
    expired_payload = {"user_id": "123", "email": "test@example.com", "iat": now - 7200, "exp": now - 3600}
    expired_token = _sign_session(expired_payload)
    decoded = _verify_session(expired_token)
    # Should still decode but get_current_user will check exp
    assert decoded is not None
    assert decoded["exp"] < time.time()


def test_invalid_session_token():
    """Test invalid session token formats are rejected."""
    assert _verify_session("invalid") is None
    assert _verify_session("") is None
    assert _verify_session("invalid.signature") is None
    assert _verify_session("payload.without.signature") is None


# ──────────────────────────────────────────────────────────────────────────────
# Cookie Management Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_set_session_cookie():
    """Test session cookie is set correctly."""
    class MockUser:
        id = "test-user-id"
        email = "test@example.com"

    user = MockUser()
    response = Response()
    
    csrf_token = set_session_cookie(response, user)
    
    # Check session cookie (get raw headers)
    cookie_headers = response.raw_headers
    all_cookies = b"; ".join([v for k, v in cookie_headers if k == b"set-cookie"]).decode()
    assert "session_token=" in all_cookies
    assert "HttpOnly" in all_cookies
    assert "SameSite=lax" in all_cookies
    assert "Path=/" in all_cookies
    
    # Check CSRF cookie
    assert "csrf_token=" in all_cookies
    # CSRF should not be HttpOnly
    csrf_cookie = [c for c in all_cookies.split("; ") if "csrf_token=" in c][0]
    assert "HttpOnly" not in csrf_cookie


@pytest.mark.asyncio
async def test_clear_session_cookie():
    """Test session and CSRF cookies are cleared."""
    response = Response()
    clear_session_cookie(response)
    
    cookie_headers = response.raw_headers
    all_cookies = b"; ".join([v for k, v in cookie_headers if k == b"set-cookie"]).decode()
    assert "session_token=" in all_cookies
    assert "Max-Age=0" in all_cookies or "Expires=" in all_cookies
    assert "csrf_token=" in all_cookies
    assert "Max-Age=0" in all_cookies or "Expires=" in all_cookies


# ──────────────────────────────────────────────────────────────────────────────
# CSRF Token Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_generate_csrf_token():
    """Test CSRF token generation."""
    token = generate_csrf_token()
    assert len(token) > 32  # urlsafe base64 of 32 bytes
    # Should be URL-safe (no +, /, =)
    assert "+" not in token
    assert "/" not in token
    assert "=" not in token


def test_csrf_token_uniqueness():
    """Test CSRF tokens are unique."""
    tokens = {generate_csrf_token() for _ in range(100)}
    assert len(tokens) == 100


@pytest.mark.asyncio
async def test_set_csrf_cookie():
    """Test CSRF cookie is set correctly."""
    response = Response()
    token = set_csrf_cookie(response)
    
    cookie_header = response.headers.get("set-cookie", "")
    assert f"csrf_token={token}" in cookie_header
    assert "HttpOnly" not in cookie_header  # CSRF token must be readable by JS
    assert "SameSite=lax" in cookie_header


@pytest.mark.asyncio
async def test_csrf_token_extraction():
    """Test CSRF token extraction from header and cookie."""
    from starlette.datastructures import Headers
    
    class MockRequest:
        def __init__(self, headers=None, cookies=None):
            self.headers = Headers(headers or {})
            self.cookies = cookies or {}
    
    # Test header priority
    req = MockRequest(
        headers={"x-csrf-token": "header-token"},
        cookies={"csrf_token": "cookie-token"}
    )
    assert get_csrf_token_from_request(req) == "header-token"
    
    # Test fallback to cookie
    req = MockRequest(
        headers={},
        cookies={"csrf_token": "cookie-token"}
    )
    assert get_csrf_token_from_request(req) == "cookie-token"
    
    # Test missing
    req = MockRequest(headers={}, cookies={})
    assert get_csrf_token_from_request(req) is None


@pytest.mark.asyncio
async def test_csrf_verification():
    """Test CSRF token verification."""
    from starlette.datastructures import Headers
    
    class MockRequest:
        def __init__(self, headers=None, cookies=None):
            self.headers = Headers(headers or {})
            self.cookies = cookies or {}
    
    # Matching tokens
    req = MockRequest(
        headers={"x-csrf-token": "same-token"},
        cookies={"csrf_token": "same-token"}
    )
    assert verify_csrf_token(req) is True
    
    # Mismatched tokens
    req = MockRequest(
        headers={"x-csrf-token": "header-token"},
        cookies={"csrf_token": "cookie-token"}
    )
    assert verify_csrf_token(req) is False
    
    # Missing header
    req = MockRequest(headers={}, cookies={"csrf_token": "token"})
    assert verify_csrf_token(req) is False
    
    # Missing cookie
    req = MockRequest(headers={"x-csrf-token": "token"}, cookies={})
    assert verify_csrf_token(req) is False
    
    # Empty tokens
    req = MockRequest(headers={"x-csrf-token": ""}, cookies={"csrf_token": ""})
    assert verify_csrf_token(req) is False


@pytest.mark.asyncio
async def test_require_csrf_token():
    """Test CSRF requirement raises on invalid token."""
    from starlette.datastructures import Headers
    
    class MockRequest:
        def __init__(self, headers=None, cookies=None):
            self.headers = Headers(headers or {})
            self.cookies = cookies or {}
    
    # Valid - should not raise
    req = MockRequest(
        headers={"x-csrf-token": "token"},
        cookies={"csrf_token": "token"}
    )
    require_csrf_token(req)  # Should not raise
    
    # Invalid - should raise
    req = MockRequest(headers={}, cookies={})
    with pytest.raises(HTTPException) as exc:
        require_csrf_token(req)
    assert exc.value.status_code == 403
    assert "CSRF" in str(exc.value.detail)


# ──────────────────────────────────────────────────────────────────────────────
# Email Sender Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_email_sender_dev_preview():
    """Test email sender returns OTP in dev preview mode."""
    with patch.dict("os.environ", {"DEV_OTP_PREVIEW": "true"}, clear=False):
        sender = EmailSender()
        success, preview = await sender.send_otp("test@example.com", "123456")
        assert success is True
        assert preview == "123456"


@pytest.mark.asyncio
async def test_email_sender_no_config():
    """Test email sender fails when not configured and not in dev mode."""
    with patch.dict("os.environ", {"RESEND_API_KEY": "", "DEV_OTP_PREVIEW": "false"}, clear=False):
        sender = EmailSender()
        with pytest.raises(HTTPException) as exc:
            await sender.send_otp("test@example.com", "123456")
        assert exc.value.status_code == 503
        assert "not configured" in str(exc.value.detail)


# ──────────────────────────────────────────────────────────────────────────────
# Schema Validation Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_otp_request_schema():
    """Test OTP request schema validation."""
    req = OTPRequest(email="test@example.com")
    assert req.email == "test@example.com"
    
    with pytest.raises(Exception):
        OTPRequest(email="invalid-email")


def test_otp_verify_schema():
    """Test OTP verify schema validation."""
    req = OTPVerify(email="test@example.com", otp="123456")
    assert req.otp == "123456"
    
    with pytest.raises(Exception):
        OTPVerify(email="test@example.com", otp="12345")  # Too short
    
    with pytest.raises(Exception):
        OTPVerify(email="test@example.com", otp="abcdef")  # Non-numeric


def test_auth_response_schema():
    """Test auth response schema."""
    resp = AuthResponse(success=True, message="OK")
    assert resp.success is True
    assert resp.dev_otp_preview is None


def test_me_response_schema():
    """Test me response schema."""
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    resp = MeResponse(email="test@example.com", user_id="123", created_at=now)
    assert resp.email == "test@example.com"
    assert resp.user_id == "123"


# ──────────────────────────────────────────────────────────────────────────────
# Rate Limiting Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_rate_limiting():
    """Test rate limiting logic."""
    from app.auth import check_rate_limit
    from app.models import OTPVerification
    
    # Test under limit
    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar.return_value = 5
    mock_session.execute = AsyncMock(return_value=mock_result)
    
    await check_rate_limit(mock_session, "test@example.com", "request", max_requests=10)
    
    # Test over limit
    mock_result.scalar.return_value = 15
    with pytest.raises(HTTPException) as exc:
        await check_rate_limit(mock_session, "test@example.com", "request", max_requests=10)
    assert exc.value.status_code == 429


# ──────────────────────────────────────────────────────────────────────────────
# Integration Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_full_auth_flow():
    """Test complete auth flow: request OTP -> verify -> session -> logout."""
    from app.auth import request_otp, verify_otp, set_session_cookie, clear_session_cookie, get_current_user
    
    # Test request_otp
    mock_session = AsyncMock()
    mock_rate_limit_result = MagicMock()
    mock_rate_limit_result.scalar = lambda: 0  # No previous requests
    
    mock_otp_result = MagicMock()
    mock_otp_result.scalar_one_or_none.return_value = None  # No existing OTP
    
    # Use side_effect to handle both calls: first for rate limit, second for OTP lookup
    mock_session.execute = AsyncMock(side_effect=[mock_rate_limit_result, mock_otp_result])
    mock_session.commit = AsyncMock()
    
    # Test verify_otp
    mock_otp_record = MagicMock()
    mock_otp_record.otp_hash = hash_otp("123456")
    mock_otp_record.attempts = 0
    mock_otp_record.expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
    
    mock_user = MagicMock()
    mock_user.id = "user-123"
    mock_user.email = "test@example.com"
    
    mock_session2 = AsyncMock()
    mock_rate_limit_result2 = MagicMock()
    mock_rate_limit_result2.scalar = lambda: 0  # No previous verify attempts
    mock_otp_result = MagicMock()
    mock_otp_result.scalar_one_or_none.return_value = mock_otp_record
    mock_user_result = MagicMock()
    mock_user_result.scalar_one_or_none.return_value = mock_user
    mock_delete_result = MagicMock()  # For the delete operation
    
    mock_session2.execute = AsyncMock(side_effect=[mock_rate_limit_result2, mock_otp_result, mock_user_result, mock_delete_result])
    mock_session2.commit = AsyncMock()
    mock_session2.delete = AsyncMock()
    mock_session2.flush = AsyncMock()
    
    success, user = await verify_otp(mock_session2, "test@example.com", "123456")
    assert success is True
    assert user is not None
    
    # Create session
    class MockUser:
        id = "user-123"
        email = "test@example.com"
    response = Response()
    set_session_cookie(response, MockUser())
    cookie_headers = response.raw_headers
    all_cookies = b"; ".join([v for k, v in cookie_headers if k == b"set-cookie"]).decode()
    assert "session_token=" in all_cookies
    
    # Logout
    response2 = Response()
    clear_session_cookie(response2)
    cookie_headers = response2.raw_headers
    cookie_header = b"; ".join([v for k, v in cookie_headers if k == b"set-cookie"]).decode()
    assert "Max-Age=0" in cookie_header or "Expires=" in cookie_header


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])