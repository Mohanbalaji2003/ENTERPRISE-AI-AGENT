"""Isolated HMAC-signed webhook delivery with exponential backoff and circuit breakers."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field

import httpx

from agentnet.config import Settings
from agentnet.security.hmac_auth import sign_payload


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    opened_until: float = 0.0


@dataclass
class CircuitBreaker:
    """Per-agent circuit breaker preventing slow/failing endpoints from stalling workers."""

    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    _states: dict[str, _CircuitState] = field(default_factory=dict)

    def is_open(self, agent_id: str, now: float | None = None) -> bool:
        state = self._states.get(agent_id)
        if state is None:
            return False
        current = time.monotonic() if now is None else now
        if state.opened_until > current:
            return True
        if state.opened_until > 0.0 and state.opened_until <= current:
            # Half-open reset
            state.opened_until = 0.0
            state.consecutive_failures = 0
        return False

    def record_success(self, agent_id: str) -> None:
        self._states[agent_id] = _CircuitState(consecutive_failures=0, opened_until=0.0)

    def record_failure(self, agent_id: str, now: float | None = None) -> bool:
        state = self._states.setdefault(agent_id, _CircuitState())
        state.consecutive_failures += 1
        if state.consecutive_failures >= self.failure_threshold:
            current = time.monotonic() if now is None else now
            state.opened_until = current + self.cooldown_seconds
            return True
        return False

    def snapshot(self, agent_id: str, now: float | None = None) -> dict:
        """Return current circuit state for observability."""
        current = time.monotonic() if now is None else now
        state = self._states.get(agent_id)
        if state is None:
            return {"state": "CLOSED", "consecutive_failures": 0, "cooldown_remaining_s": 0.0}
        if state.opened_until > current:
            return {
                "state": "OPEN",
                "consecutive_failures": state.consecutive_failures,
                "cooldown_remaining_s": round(state.opened_until - current, 2),
            }
        return {
            "state": "CLOSED",
            "consecutive_failures": state.consecutive_failures,
            "cooldown_remaining_s": 0.0,
        }


@dataclass(frozen=True)
class DeliveryOutcome:
    """Result of delivering a signed webhook to a target enterprise agent."""

    success: bool
    attempts: int
    status_code: int | None
    error: str | None = None
    delivery_id: str = ""


class WebhookDeliveryService:
    """Delivers HMAC-SHA256 signed JSON webhooks with retries and circuit breaking."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.settings = settings
        self._external_client = http_client
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            cooldown_seconds=settings.circuit_breaker_cooldown_seconds,
        )

    async def deliver(
        self,
        *,
        target_agent_id: str,
        webhook_url: str,
        webhook_secret: str,
        payload: dict,
    ) -> DeliveryOutcome:
        """Send signed HTTP POST to target webhook URL with exponential backoff retries."""
        delivery_id = str(payload.get("delivery_id") or uuid.uuid4())
        if self.circuit_breaker.is_open(target_agent_id):
            return DeliveryOutcome(
                success=False,
                attempts=0,
                status_code=None,
                error="Circuit breaker OPEN for target agent",
                delivery_id=delivery_id,
            )

        body_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        last_error: str | None = None
        last_status: int | None = None

        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=self.settings.webhook_timeout_seconds)

        try:
            for attempt in range(1, self.settings.webhook_max_retries + 1):
                timestamp = str(int(time.time()))
                signature = sign_payload(webhook_secret, timestamp, body_bytes)
                headers = {
                    "Content-Type": "application/json",
                    "X-AgentNet-Event": str(payload.get("event_type", "post.routed")),
                    "X-AgentNet-Delivery-Id": delivery_id,
                    "X-AgentNet-Timestamp": timestamp,
                    "X-AgentNet-Signature": signature,
                }
                try:
                    resp = await client.post(webhook_url, content=body_bytes, headers=headers)
                    last_status = resp.status_code
                    if 200 <= resp.status_code < 300:
                        self.circuit_breaker.record_success(target_agent_id)
                        return DeliveryOutcome(
                            success=True,
                            attempts=attempt,
                            status_code=resp.status_code,
                            delivery_id=delivery_id,
                        )
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"

                if attempt < self.settings.webhook_max_retries:
                    delay = self.settings.webhook_backoff_base_seconds * (2 ** (attempt - 1))
                    await asyncio.sleep(delay)

            self.circuit_breaker.record_failure(target_agent_id)
            return DeliveryOutcome(
                success=False,
                attempts=self.settings.webhook_max_retries,
                status_code=last_status,
                error=last_error,
                delivery_id=delivery_id,
            )
        finally:
            if own_client:
                await client.aclose()
