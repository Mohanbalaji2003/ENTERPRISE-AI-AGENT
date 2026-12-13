"""HMAC-SHA256 webhook signing and replay-resistant verification."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time


def generate_webhook_secret() -> str:
    """Generate a cryptographically random shared secret for webhook HMAC signing."""
    return f"whsec_{secrets.token_hex(24)}"


def sign_payload(secret: str, timestamp: str, body_bytes: bytes) -> str:
    """Compute v1=<hex_hmac_sha256> signature over '<timestamp>.<body>'."""
    signed_content = timestamp.encode("utf-8") + b"." + body_bytes
    digest = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"v1={digest}"


def verify_signature(
    secret: str,
    timestamp: str,
    body_bytes: bytes,
    signature: str,
    max_age_seconds: int = 300,
    now: float | None = None,
) -> bool:
    """Verify HMAC-SHA256 signature and enforce timestamp freshness against replay attacks."""
    if not secret or not timestamp or not signature:
        return False

    try:
        ts_val = int(timestamp)
    except ValueError:
        return False

    current_ts = time.time() if now is None else now
    if abs(current_ts - ts_val) > max_age_seconds:
        return False

    expected = sign_payload(secret, timestamp, body_bytes)
    return hmac.compare_digest(expected, signature.strip())
