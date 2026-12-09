"""
Email + OTP Authentication System

Features:
- Cryptographically secure 6-digit OTP generation
- Hashed OTP storage with 10-minute expiry
- Rate limiting on requests and verification attempts
- HttpOnly, SameSite=Lax signed session cookies
- Email sender abstraction (Resend HTTPS API)
- Dev OTP preview (controlled by DEV_OTP_PREVIEW env var)
"""

import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import httpx
from fastapi import HTTPException, Request, Response, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import get_db
from app.models import User, OTPVerification


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

OTP_LENGTH = 6
OTP_EXPIRY_MINUTES = 10
MAX_VERIFY_ATTEMPTS = 3
RATE_LIMIT_REQUESTS_PER_HOUR = 10
RATE_LIMIT_VERIFY_PER_HOUR = 20
SESSION_COOKIE_NAME = "session_token"
CSRF_COOKIE_NAME = "csrf_token"
SESSION_MAX_AGE = 60 * 60 * 24 * 30  # 30 days
SESSION_COOKIE_PATH = "/"
CSRF_HEADER_NAME = "X-CSRF-Token"


def _get_secret_key() -> bytes:
    """Get secret key for signing session cookies."""
    return settings.secret_key.get_secret_value().encode()


def _sign_session(data: dict) -> str:
    """Sign session data with HMAC-SHA256."""
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True)
    signature = hmac.new(_get_secret_key(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def _verify_session(token: str) -> Optional[dict]:
    """Verify and decode session token."""
    try:
        payload_str, signature = token.rsplit(".", 1)
        expected = hmac.new(_get_secret_key(), payload_str.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        return json.loads(payload_str)
    except (ValueError, json.JSONDecodeError):
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ──────────────────────────────────────────────────────────────────────────────

class OTPRequest(BaseModel):
    """Request to send OTP."""
    email: EmailStr = Field(..., description="User's email address")


class OTPVerify(BaseModel):
    """Request to verify OTP."""
    email: EmailStr = Field(..., description="User's email address")
    otp: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$", description="6-digit OTP")


class AuthResponse(BaseModel):
    """Authentication response."""
    success: bool
    message: str
    dev_otp_preview: Optional[str] = None  # Only in dev mode with DEV_OTP_PREVIEW=true


class MeResponse(BaseModel):
    """Current user info."""
    email: str
    user_id: str
    created_at: datetime


# ──────────────────────────────────────────────────────────────────────────────
# Email Sender Abstraction
# ──────────────────────────────────────────────────────────────────────────────

class EmailSender:
    """Email sender supporting Resend HTTPS API with graceful fallback."""

    def __init__(self):
        self.api_key = os.getenv("RESEND_API_KEY")
        self.from_email = os.getenv("EMAIL_FROM", "noreply@internshipmatcher.app")
        self.dev_preview = os.getenv("DEV_OTP_PREVIEW", "false").lower() == "true"
        self._enabled = bool(self.api_key)

    async def send_otp(self, email: str, otp: str) -> Tuple[bool, Optional[str]]:
        """
        Send OTP email via Resend API.
        Returns (success, dev_preview_code_or_none).
        """
        subject = "Your Internship Matcher Verification Code"
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
        </head>
        <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; color: #1e293b; max-width: 600px; margin: 0 auto; padding: 20px;">
            <div style="background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%); padding: 32px; border-radius: 12px 12px 0 0; text-align: center;">
                <h1 style="color: white; margin: 0; font-size: 24px; font-weight: 600;">Internship Matcher</h1>
            </div>
            <div style="background: #ffffff; padding: 32px; border: 1px solid #e2e8f0; border-top: none; border-radius: 0 0 12px 12px;">
                <h2 style="color: #1e293b; margin-top: 0; font-size: 20px;">Your Verification Code</h2>
                <p style="color: #64748b; font-size: 16px;">Enter this 6-digit code to sign in to your Internship Matcher account:</p>
                <div style="background: #f1f5f9; border-radius: 8px; padding: 24px; text-align: center; margin: 24px 0; letter-spacing: 8px; font-family: 'SF Mono', 'Fira Code', monospace; font-size: 32px; font-weight: 700; color: #1e293b;">
                    {otp}
                </div>
                <p style="color: #94a3b8; font-size: 14px;">This code expires in <strong>10 minutes</strong>. If you didn't request this, please ignore this email.</p>
                <hr style="border: none; border-top: 1px solid #e2e8f0; margin: 24px 0;">
                <p style="color: #94a3b8; font-size: 12px;">Sent by Internship Matcher • <a href="https://github.com/SRanjan18-star/internship-matcher" style="color: #2563eb;">Open Source</a></p>
            </div>
        </body>
        </html>
        """

        if not self._enabled:
            if self.dev_preview:
                return True, otp
            raise HTTPException(
                status_code=503,
                detail="Email service not configured. Set RESEND_API_KEY and EMAIL_FROM environment variables."
            )

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    "https://api.resend.com/emails",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "from": self.from_email,
                        "to": [email],
                        "subject": subject,
                        "html": html,
                    },
                )
                response.raise_for_status()
                return True, otp if self.dev_preview else None
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Email provider error: {e.response.status_code} - {e.response.text}"
            )
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Email service unavailable: {str(e)}"
            )


email_sender = EmailSender()


# ──────────────────────────────────────────────────────────────────────────────
# OTP Generation & Verification
# ──────────────────────────────────────────────────────────────────────────────

def generate_otp() -> str:
    """Generate cryptographically secure 6-digit OTP."""
    return f"{secrets.randbelow(10**OTP_LENGTH):0{OTP_LENGTH}d}"


def hash_otp(otp: str) -> str:
    """Hash OTP for storage using SHA-256."""
    return hashlib.sha256(otp.encode()).hexdigest()


async def check_rate_limit(
    session: AsyncSession,
    email: str,
    action: str,  # "request" or "verify"
    window_hours: int = 1,
    max_requests: int = RATE_LIMIT_REQUESTS_PER_HOUR
) -> None:
    """Check rate limit for OTP actions."""
    from sqlalchemy import func
    from app.models import OTPVerification

    since = datetime.now(timezone.utc) - timedelta(hours=window_hours)
    stmt = select(func.count()).select_from(OTPVerification).where(
        OTPVerification.email == email,
        OTPVerification.action == action,
        OTPVerification.created_at >= since,
    )
    result = await session.execute(stmt)
    count = result.scalar() or 0

    if count >= max_requests:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Maximum {max_requests} {action} requests per hour."
        )


async def request_otp(session: AsyncSession, email: str) -> Tuple[bool, Optional[str]]:
    """
    Request OTP for email.
    Returns (success, dev_preview_code_or_none).
    """
    # Rate limit check
    await check_rate_limit(session, email, "request", max_requests=RATE_LIMIT_REQUESTS_PER_HOUR)

    # Generate OTP
    otp = generate_otp()
    otp_hash = hash_otp(otp)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=OTP_EXPIRY_MINUTES)

    # Invalidate any existing OTPs for this email
    await session.execute(
        delete(OTPVerification).where(OTPVerification.email == email)
    )

    # Store new OTP
    otp_record = OTPVerification(
        email=email,
        otp_hash=otp_hash,
        expires_at=expires_at,
        attempts=0,
        action="request",
    )
    session.add(otp_record)
    await session.commit()

    # Send email
    return await email_sender.send_otp(email, otp)


async def verify_otp(session: AsyncSession, email: str, otp: str) -> Tuple[bool, Optional[User]]:
    """
    Verify OTP and return (success, user_or_none).
    """
    # Rate limit check
    await check_rate_limit(session, email, "verify", max_requests=RATE_LIMIT_VERIFY_PER_HOUR)

    # Find valid OTP record
    stmt = select(OTPVerification).where(
        OTPVerification.email == email,
        OTPVerification.expires_at > datetime.now(timezone.utc),
    ).order_by(OTPVerification.created_at.desc())
    result = await session.execute(stmt)
    otp_record = result.scalar_one_or_none()

    if not otp_record:
        # Log failed attempt
        await session.execute(
            delete(OTPVerification).where(OTPVerification.email == email)
        )
        await session.commit()
        raise HTTPException(
            status_code=400,
            detail="Invalid or expired OTP. Please request a new one."
        )

    # Check attempts
    if otp_record.attempts >= MAX_VERIFY_ATTEMPTS:
        await session.delete(otp_record)
        await session.commit()
        raise HTTPException(
            status_code=429,
            detail="Too many failed attempts. Please request a new OTP."
        )

    # Verify OTP
    if not hmac.compare_digest(hash_otp(otp), otp_record.otp_hash):
        otp_record.attempts += 1
        await session.commit()
        raise HTTPException(
            status_code=400,
            detail=f"Invalid OTP. {MAX_VERIFY_ATTEMPTS - otp_record.attempts} attempts remaining."
        )

    # OTP valid - get or create user
    stmt = select(User).where(User.email == email)
    result = await session.execute(stmt)
    user = result.scalar_one_or_none()

    if not user:
        user = User(email=email)
        session.add(user)
        await session.flush()

    # Invalidate all OTPs for this email
    await session.execute(
        delete(OTPVerification).where(OTPVerification.email == email)
    )
    await session.commit()

    return True, user


# ──────────────────────────────────────────────────────────────────────────────
# Session Management
# ──────────────────────────────────────────────────────────────────────────────

def create_session_cookie(user: User) -> str:
    """Create signed session cookie value with explicit expiration."""
    now = int(time.time())
    payload = {
        "user_id": str(user.id),
        "email": user.email,
        "iat": now,
        "exp": now + SESSION_MAX_AGE,
    }
    return _sign_session(payload)


def set_session_cookie(response: Response, user: User) -> str:
    """Set session cookie and CSRF token on response."""
    token = create_session_cookie(user)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE,
        path=SESSION_COOKIE_PATH,
        httponly=True,
        secure=not settings.is_development,
        samesite="lax",
    )
    # Set CSRF token cookie (non-HttpOnly so JS can read it)
    csrf_token = set_csrf_cookie(response)
    return csrf_token


def clear_session_cookie(response: Response) -> None:
    """Clear session cookie."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path=SESSION_COOKIE_PATH,
        httponly=True,
        secure=not settings.is_development,
        samesite="lax",
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        path=SESSION_COOKIE_PATH,
        httponly=False,  # JavaScript needs to read CSRF token
        secure=not settings.is_development,
        samesite="lax",
    )


def generate_csrf_token() -> str:
    """Generate cryptographically secure CSRF token."""
    return secrets.token_urlsafe(32)


def set_csrf_cookie(response: Response) -> str:
    """Set CSRF token cookie (non-HttpOnly so JS can read it)."""
    token = generate_csrf_token()
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE,
        path=SESSION_COOKIE_PATH,
        httponly=False,  # JavaScript needs to read this
        secure=not settings.is_development,
        samesite="lax",
    )
    return token


def get_csrf_token_from_request(request: Request) -> Optional[str]:
    """Extract CSRF token from header or cookie."""
    # Check header first (preferred)
    token = request.headers.get(CSRF_HEADER_NAME)
    if token:
        return token
    # Fallback to cookie
    return request.cookies.get(CSRF_COOKIE_NAME)


def verify_csrf_token(request: Request) -> bool:
    """Verify CSRF token from header matches cookie."""
    header_token = request.headers.get(CSRF_HEADER_NAME)
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
    if not header_token or not cookie_token:
        return False
    return hmac.compare_digest(header_token, cookie_token)


def require_csrf_token(request: Request) -> None:
    """Raise 403 if CSRF token is missing or invalid."""
    if not verify_csrf_token(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token. Please refresh the page and try again.",
        )


async def get_current_user(request: Request, session: AsyncSession) -> Optional[User]:
    """Get current user from session cookie."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None

    payload = _verify_session(token)
    if not payload:
        return None

    # Check explicit expiration
    exp = payload.get("exp")
    if exp and exp < time.time():
        return None

    user_id = payload.get("user_id")
    if not user_id:
        return None

    stmt = select(User).where(User.id == user_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


def require_user(user: Optional[User]) -> User:
    """Raise 401 if user not authenticated."""
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in.",
        )
    return user


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI Dependencies
# ──────────────────────────────────────────────────────────────────────────────

from fastapi import Depends

async def get_current_user_dep(
    request: Request,
    session: AsyncSession = Depends(get_db)
) -> User:
    """FastAPI dependency to get current authenticated user."""
    user = await get_current_user(request, session)
    return require_user(user)


async def get_optional_user(
    request: Request,
    session: AsyncSession = Depends(get_db)
) -> Optional[User]:
    """FastAPI dependency to get current user if authenticated."""
    return await get_current_user(request, session)