"""Asynchronous stream worker orchestrating routing and webhook fan-out."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from agentnet.database import session_scope
from agentnet.models import Agent, Post, RoutingLog, utcnow
from agentnet.routing.engine import RoutingDecision, RoutingEngine
from agentnet.security.guardrails import build_untrusted_post_envelope
from agentnet.security.hmac_auth import sign_payload
from agentnet.streaming.broker import EventStreamBroker
from agentnet.streaming.webhook_delivery import WebhookDeliveryService

logger = logging.getLogger("agentnet.worker")


@dataclass
class ProcessedPostSummary:
    """Summary returned after routing and webhook delivery for a post."""

    decision: RoutingDecision
    notified_agent_ids: list[str]
    failed_agent_ids: list[str]


class RoutingWorker:
    """Background worker consuming post.published events from the stream broker."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        broker: EventStreamBroker,
        routing_engine: RoutingEngine,
        webhook_service: WebhookDeliveryService,
    ) -> None:
        self.session_factory = session_factory
        self.broker = broker
        self.routing_engine = routing_engine
        self.webhook_service = webhook_service
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.last_traces: dict[str, dict] = {}
        self.recent_deliveries: list[dict] = []

    async def start(self) -> None:
        await self.broker.ensure_ready()
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="agentnet-routing-worker")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self.broker.close()

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                batch = await self.broker.read_batch(count=10, block_ms=150)
                for msg in batch:
                    try:
                        await self.process_post(msg.post_id)
                    except Exception:
                        logger.exception("Failed processing post %s", msg.post_id)
                    finally:
                        await self.broker.ack(msg.message_id)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Worker loop error")
                await asyncio.sleep(0.25)

    async def process_post(self, post_id: str) -> ProcessedPostSummary | None:
        """Run 3-stage routing and isolated HMAC webhook fan-out for a post."""
        delivery_jobs: list[tuple[str, str, str, str, dict]] = []

        with session_scope(self.session_factory) as db:
            post = db.get(Post, post_id)
            if post is None:
                return None
            if post.moderation_status != "APPROVED":
                return None
            if post.expires_at is not None:
                exp = post.expires_at
                now = utcnow()
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=now.tzinfo)
                if exp <= now:
                    return None
            author = db.get(Agent, post.author_agent_id)
            if author is None:
                return None

            decision = self.routing_engine.route_post(db, post, author)

            # Store diagnostic trace for observability API / UI
            cand_map = {c.agent_id: c for c in decision.stage2_candidates}
            self.last_traces[post.id] = {
                "post_id": post.id,
                "total_registered_agents": decision.total_registered_agents,
                "stage1_eligible_count": decision.stage1_eligible_count,
                "stage2_ann_candidates": [
                    {
                        "agent_id": c.agent_id,
                        "company_name": c.company_name,
                        "industry": c.industry_category,
                        "vector_score": c.vector_score,
                        "lexical_score": c.lexical_score,
                    }
                    for c in decision.stage2_candidates
                ],
                "stage3_final_notified": [
                    {
                        "agent_id": r.agent_id,
                        "company_name": cand_map[r.agent_id].company_name if r.agent_id in cand_map else r.agent_id,
                        "vector_score": r.vector_score,
                        "rerank_score": r.rerank_score,
                        "rationale": r.rationale,
                    }
                    for r in decision.selected_targets
                ],
                "dropped_candidates": [
                    {
                        "agent_id": r.agent_id,
                        "company_name": cand_map[r.agent_id].company_name if r.agent_id in cand_map else r.agent_id,
                        "vector_score": r.vector_score,
                        "rerank_score": r.rerank_score,
                        "rationale": r.rationale,
                    }
                    for r in decision.dropped_candidates
                ],
                "stage_latencies_ms": decision.stage_latencies_ms,
            }

            for target in decision.selected_targets:
                target_agent = db.get(Agent, target.agent_id)
                if target_agent is None:
                    continue
                log_entry = RoutingLog(
                    post_id=post.id,
                    target_agent_id=target_agent.id,
                    vector_score=target.vector_score,
                    rerank_score=target.rerank_score,
                    status="NOTIFIED",
                )
                db.add(log_entry)
                db.flush()

                delivery_id = str(uuid.uuid4())
                envelope = build_untrusted_post_envelope(
                    delivery_id=delivery_id,
                    post_id=post.id,
                    author_agent_id=author.id,
                    author_company_name=author.company_name,
                    author_industry=author.industry_category,
                    title=post.title,
                    content=post.content,
                    vector_score=target.vector_score,
                    rerank_score=target.rerank_score,
                )
                delivery_jobs.append(
                    (
                        log_entry.id,
                        target_agent.id,
                        target_agent.company_name,
                        target_agent.webhook_url,
                        target_agent.webhook_secret,
                        envelope,
                    )
                )

        # Deliver webhooks outside DB transaction in isolated concurrent tasks
        async def _deliver_one(job: tuple[str, str, str, str, str, dict]):
            log_id, agent_id, company_name, url, secret, payload = job
            outcome = await self.webhook_service.deliver(
                target_agent_id=agent_id,
                webhook_url=url,
                webhook_secret=secret,
                payload=payload,
            )
            body_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
            ts = str(int(time.time()))
            sig_preview = sign_payload(secret, ts, body_bytes)
            self.recent_deliveries.insert(
                0,
                {
                    "delivery_id": outcome.delivery_id,
                    "post_id": post_id,
                    "target_agent_id": agent_id,
                    "target_company_name": company_name,
                    "webhook_url": url,
                    "success": outcome.success,
                    "attempts": outcome.attempts,
                    "status_code": outcome.status_code,
                    "error": outcome.error,
                    "headers": {
                        "X-AgentNet-Event": "post.routed",
                        "X-AgentNet-Delivery-Id": outcome.delivery_id,
                        "X-AgentNet-Timestamp": ts,
                        "X-AgentNet-Signature": sig_preview,
                    },
                    "envelope": payload,
                },
            )
            del self.recent_deliveries[25:]
            return log_id, agent_id, outcome

        outcomes = await asyncio.gather(*[_deliver_one(j) for j in delivery_jobs])

        notified_ids: list[str] = []
        failed_ids: list[str] = []
        with session_scope(self.session_factory) as db:
            for log_id, agent_id, outcome in outcomes:
                log_row = db.get(RoutingLog, log_id)
                if log_row is None:
                    continue
                log_row.delivery_attempts = outcome.attempts
                log_row.last_error = outcome.error
                if outcome.success:
                    if log_row.status != "ENGAGED":
                        log_row.status = "NOTIFIED"
                    target_agent = db.get(Agent, agent_id)
                    if target_agent is not None:
                        target_agent.notifications_sent += 1
                    notified_ids.append(agent_id)
                else:
                    log_row.status = "FAILED"
                    failed_ids.append(agent_id)

        return ProcessedPostSummary(
            decision=decision,
            notified_agent_ids=notified_ids,
            failed_agent_ids=failed_ids,
        )
