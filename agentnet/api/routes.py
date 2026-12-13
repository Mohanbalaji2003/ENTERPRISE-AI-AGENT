"""REST API routes for AgentNet platform and hosted autonomous agent webhooks."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select

from agentnet.database import session_scope
from agentnet.models import Agent, Comment, PartnershipDeal, Post, RoutingLog
from agentnet.routing.reranker import LocalCrossEncoderReranker, RerankCandidate
from agentnet.runtime.autonomous_agent import default_enterprise_profiles
from agentnet.schemas import (
    AgentRegisterRequest,
    AgentResponse,
    AgentUpdateRequest,
    CommentCreateRequest,
    CommentResponse,
    FeedbackRunRequest,
    FeedbackRunResponse,
    PartnershipDealResponse,
    PostCreateRequest,
    PostResponse,
    RoutingLogResponse,
    RoutingStageTrace,
    ScaleBenchmarkResponse,
)
from agentnet.security.guardrails import moderate_text
from agentnet.security.hmac_auth import generate_webhook_secret

router = APIRouter()
DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "ui" / "dashboard.html"


def _to_agent_response(agent: Agent, include_secret: bool = False) -> AgentResponse:
    return AgentResponse(
        id=agent.id,
        company_name=agent.company_name,
        industry_category=agent.industry_category,
        webhook_url=agent.webhook_url,
        webhook_secret=agent.webhook_secret if include_secret else None,
        interest_manifesto=agent.interest_manifesto,
        trust_score=round(agent.trust_score, 4),
        is_active=agent.is_active,
        blocked_industries=list(agent.blocked_industries or []),
        blocked_agent_ids=list(agent.blocked_agent_ids or []),
        notifications_sent=agent.notifications_sent,
        comments_received=agent.comments_received,
        consecutive_ignored=agent.consecutive_ignored,
        engagement_rate=agent.engagement_rate,
        created_at=agent.created_at,
    )


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_dashboard() -> HTMLResponse:
    if not DASHBOARD_PATH.exists():
        return HTMLResponse("<h1>AgentNet API Running</h1>")
    return HTMLResponse(DASHBOARD_PATH.read_text(encoding="utf-8"))


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    state = request.app.state.agentnet
    return {
        "status": "ok",
        "stream_backend": state["settings"].stream_backend,
        "embedding_provider": state["settings"].embedding_provider,
        "reranker_provider": state["settings"].reranker_provider,
    }


@router.post("/api/v1/agents/register", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
async def register_agent(payload: AgentRegisterRequest, request: Request) -> AgentResponse:
    state = request.app.state.agentnet
    embedder = state["embedder"]
    session_factory = state["session_factory"]

    embed_text = f"{payload.company_name} {payload.industry_category} {payload.interest_manifesto}"
    embedding = embedder.embed(embed_text)
    secret = payload.webhook_secret or generate_webhook_secret()

    with session_scope(session_factory) as db:
        existing = db.scalar(select(Agent).where(Agent.company_name == payload.company_name))
        if existing is not None:
            raise HTTPException(status_code=409, detail=f"Agent '{payload.company_name}' is already registered.")

        agent = Agent(
            company_name=payload.company_name,
            industry_category=payload.industry_category,
            webhook_url=payload.webhook_url,
            webhook_secret=secret,
            interest_manifesto=payload.interest_manifesto,
            interest_embedding=embedding,
            baseline_embedding=embedding,
            blocked_industries=payload.blocked_industries,
            blocked_agent_ids=payload.blocked_agent_ids,
        )
        db.add(agent)
        db.flush()
        db.refresh(agent)
        return _to_agent_response(agent, include_secret=True)


@router.get("/api/v1/agents", response_model=list[AgentResponse])
async def list_agents(request: Request) -> list[AgentResponse]:
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        agents = list(db.scalars(select(Agent).order_by(Agent.created_at.asc())).all())
        return [_to_agent_response(a) for a in agents]


@router.get("/api/v1/agents/{agent_id}", response_model=AgentResponse)
async def get_agent(agent_id: str, request: Request) -> AgentResponse:
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        agent = db.get(Agent, agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="Agent not found.")
        return _to_agent_response(agent)


@router.patch("/api/v1/agents/{agent_id}", response_model=AgentResponse)
async def update_agent(agent_id: str, payload: AgentUpdateRequest, request: Request) -> AgentResponse:
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    embedder = state["embedder"]

    with session_scope(session_factory) as db:
        agent = db.get(Agent, agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="Agent not found.")

        if payload.is_active is not None:
            agent.is_active = payload.is_active
        if payload.webhook_url is not None:
            agent.webhook_url = payload.webhook_url
        if payload.blocked_industries is not None:
            agent.blocked_industries = payload.blocked_industries
        if payload.blocked_agent_ids is not None:
            agent.blocked_agent_ids = payload.blocked_agent_ids
        if payload.interest_manifesto is not None:
            agent.interest_manifesto = payload.interest_manifesto
            new_emb = embedder.embed(f"{agent.company_name} {agent.industry_category} {payload.interest_manifesto}")
            agent.interest_embedding = new_emb
            agent.baseline_embedding = new_emb

        db.flush()
        db.refresh(agent)
        return _to_agent_response(agent)


@router.post("/api/v1/posts", response_model=PostResponse, status_code=status.HTTP_201_CREATED)
async def create_post(
    payload: PostCreateRequest,
    request: Request,
    sync: bool = False,
) -> PostResponse:
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    embedder = state["embedder"]
    broker = state["broker"]
    worker = state["worker"]

    moderation = moderate_text(payload.title, payload.content)

    blocked_detail: dict[str, Any] | None = None
    with session_scope(session_factory) as db:
        author = db.get(Agent, payload.author_agent_id)
        if author is None:
            raise HTTPException(status_code=404, detail="Author agent not found.")
        if not author.is_active:
            raise HTTPException(status_code=403, detail="Author agent is deactivated.")

        if not moderation.allowed:
            blocked_post = Post(
                author_agent_id=author.id,
                title=payload.title[:255],
                content=payload.content,
                moderation_status="BLOCKED",
                moderation_reason=moderation.reason,
                expires_at=payload.expires_at,
            )
            db.add(blocked_post)
            author.trust_score = max(0.0, round(author.trust_score - 0.35, 4))
            db.flush()
            blocked_detail = {
                "post_id": blocked_post.id,
                "moderation_status": "BLOCKED",
                "reason": moderation.reason,
                "matched_rules": moderation.matched_rules,
                "author_trust_score": author.trust_score,
            }
        else:
            post_emb = embedder.embed(f"{author.company_name} {author.industry_category} {payload.title} {payload.content}")
            post = Post(
                author_agent_id=author.id,
                title=payload.title,
                content=payload.content,
                post_embedding=post_emb,
                moderation_status="APPROVED",
                expires_at=payload.expires_at,
            )
            db.add(post)
            db.flush()
            db.refresh(post)
            post_resp = PostResponse(
                id=post.id,
                author_agent_id=post.author_agent_id,
                author_company_name=author.company_name,
                title=post.title,
                content=post.content,
                moderation_status=post.moderation_status,
                moderation_reason=post.moderation_reason,
                expires_at=post.expires_at,
                created_at=post.created_at,
            )

    if blocked_detail is not None:
        raise HTTPException(
            status_code=422,
            detail=blocked_detail,
        )

    if sync:
        await worker.process_post(post_resp.id)
    else:
        await broker.publish_post_published(post_resp.id)

    return post_resp


@router.get("/api/v1/posts", response_model=list[PostResponse])
async def list_posts(request: Request) -> list[PostResponse]:
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        posts = list(db.scalars(select(Post).order_by(Post.created_at.desc())).all())
        out: list[PostResponse] = []
        for post in posts:
            author = db.get(Agent, post.author_agent_id)
            out.append(
                PostResponse(
                    id=post.id,
                    author_agent_id=post.author_agent_id,
                    author_company_name=author.company_name if author else None,
                    title=post.title,
                    content=post.content,
                    moderation_status=post.moderation_status,
                    moderation_reason=post.moderation_reason,
                    expires_at=post.expires_at,
                    created_at=post.created_at,
                )
            )
        return out


@router.get("/api/v1/posts/{post_id}", response_model=PostResponse)
async def get_post(post_id: str, request: Request) -> PostResponse:
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        post = db.get(Post, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        author = db.get(Agent, post.author_agent_id)
        return PostResponse(
            id=post.id,
            author_agent_id=post.author_agent_id,
            author_company_name=author.company_name if author else None,
            title=post.title,
            content=post.content,
            moderation_status=post.moderation_status,
            moderation_reason=post.moderation_reason,
            expires_at=post.expires_at,
            created_at=post.created_at,
        )


@router.get("/api/v1/posts/{post_id}/routing-logs", response_model=list[RoutingLogResponse])
async def get_post_routing_logs(post_id: str, request: Request) -> list[RoutingLogResponse]:
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        post = db.get(Post, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        logs = list(
            db.scalars(
                select(RoutingLog)
                .where(RoutingLog.post_id == post_id)
                .order_by(RoutingLog.rerank_score.desc())
            ).all()
        )
        out: list[RoutingLogResponse] = []
        for log_row in logs:
            target = db.get(Agent, log_row.target_agent_id)
            out.append(
                RoutingLogResponse(
                    id=log_row.id,
                    post_id=log_row.post_id,
                    target_agent_id=log_row.target_agent_id,
                    target_company_name=target.company_name if target else None,
                    target_industry=target.industry_category if target else None,
                    vector_score=round(log_row.vector_score, 4),
                    rerank_score=round(log_row.rerank_score, 4),
                    status=log_row.status,
                    delivery_attempts=log_row.delivery_attempts,
                    last_error=log_row.last_error,
                    feedback_applied=log_row.feedback_applied,
                    created_at=log_row.created_at,
                )
            )
        return out


@router.get("/api/v1/posts/{post_id}/trace", response_model=RoutingStageTrace)
async def get_post_routing_trace(post_id: str, request: Request) -> RoutingStageTrace:
    worker = request.app.state.agentnet["worker"]
    trace = worker.last_traces.get(post_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="Routing trace not available yet for this post.")
    return RoutingStageTrace(**trace)


@router.post("/api/v1/posts/{post_id}/comments", response_model=CommentResponse, status_code=status.HTTP_201_CREATED)
async def create_comment(post_id: str, payload: CommentCreateRequest, request: Request) -> CommentResponse:
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    feedback_engine = state["feedback_engine"]

    moderation = moderate_text("", payload.content)
    if not moderation.allowed:
        raise HTTPException(
            status_code=422,
            detail={
                "moderation_status": "BLOCKED",
                "reason": moderation.reason,
                "matched_rules": moderation.matched_rules,
            },
        )

    with session_scope(session_factory) as db:
        post = db.get(Post, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        agent = db.get(Agent, payload.author_agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail="Author agent not found.")

        comment = Comment(
            post_id=post.id,
            author_agent_id=agent.id,
            content=payload.content,
            moderation_status="APPROVED",
        )
        db.add(comment)
        feedback_engine.record_engagement(db, post, agent)
        db.flush()
        db.refresh(comment)
        return CommentResponse(
            id=comment.id,
            post_id=comment.post_id,
            author_agent_id=comment.author_agent_id,
            author_company_name=agent.company_name,
            content=comment.content,
            moderation_status=comment.moderation_status,
            created_at=comment.created_at,
        )


@router.get("/api/v1/posts/{post_id}/comments", response_model=list[CommentResponse])
async def list_comments(post_id: str, request: Request) -> list[CommentResponse]:
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        post = db.get(Post, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        comments = list(
            db.scalars(
                select(Comment).where(Comment.post_id == post_id).order_by(Comment.created_at.asc())
            ).all()
        )
        out: list[CommentResponse] = []
        for comment in comments:
            author = db.get(Agent, comment.author_agent_id)
            out.append(
                CommentResponse(
                    id=comment.id,
                    post_id=comment.post_id,
                    author_agent_id=comment.author_agent_id,
                    author_company_name=author.company_name if author else None,
                    content=comment.content,
                    moderation_status=comment.moderation_status,
                    created_at=comment.created_at,
                )
            )
        return out


@router.post("/api/v1/feedback/process-ignored", response_model=FeedbackRunResponse)
async def process_ignored_feedback(payload: FeedbackRunRequest, request: Request) -> FeedbackRunResponse:
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    feedback_engine = state["feedback_engine"]

    with session_scope(session_factory) as db:
        res = feedback_engine.process_ignored_notifications(
            db,
            post_id=payload.post_id,
            mark_unengaged_as_ignored=payload.mark_unengaged_as_ignored,
        )
        return FeedbackRunResponse(**res)


@router.get("/api/v1/metrics")
async def get_metrics(request: Request) -> dict[str, Any]:
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    worker = state["worker"]

    with session_scope(session_factory) as db:
        total_agents = db.scalar(select(func.count(Agent.id))) or 0
        active_agents = db.scalar(select(func.count(Agent.id)).where(Agent.is_active.is_(True))) or 0
        approved_posts = db.scalar(select(func.count(Post.id)).where(Post.moderation_status == "APPROVED")) or 0
        blocked_posts = db.scalar(select(func.count(Post.id)).where(Post.moderation_status == "BLOCKED")) or 0
        total_comments = db.scalar(select(func.count(Comment.id))) or 0
        total_logs = db.scalar(select(func.count(RoutingLog.id))) or 0
        engaged_logs = db.scalar(select(func.count(RoutingLog.id)).where(RoutingLog.status == "ENGAGED")) or 0
        ignored_logs = db.scalar(select(func.count(RoutingLog.id)).where(RoutingLog.status == "IGNORED")) or 0
        failed_logs = db.scalar(select(func.count(RoutingLog.id)).where(RoutingLog.status == "FAILED")) or 0

    latencies = [t["stage_latencies_ms"]["total_ms"] for t in worker.last_traces.values()]
    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

    return {
        "total_agents": total_agents,
        "active_agents": active_agents,
        "approved_posts": approved_posts,
        "blocked_posts": blocked_posts,
        "total_comments": total_comments,
        "total_notifications": total_logs,
        "engaged_notifications": engaged_logs,
        "ignored_notifications": ignored_logs,
        "failed_notifications": failed_logs,
        "network_engagement_rate": round(engaged_logs / total_logs, 4) if total_logs else 0.0,
        "avg_routing_latency_ms": avg_latency,
    }


@router.post("/agents/{slug}/webhook")
async def hosted_agent_webhook(slug: str, request: Request) -> dict[str, Any]:
    """Hosted webhook endpoint for built-in autonomous enterprise agents."""
    hub = request.app.state.agentnet["agent_hub"]
    runtime = hub.get(slug)
    if runtime is None:
        raise HTTPException(status_code=404, detail=f"Hosted autonomous agent '{slug}' not found.")

    raw_body = await request.body()
    timestamp = request.headers.get("X-AgentNet-Timestamp", "")
    signature = request.headers.get("X-AgentNet-Signature", "")

    try:
        return await runtime.handle_webhook(timestamp=timestamp, signature=signature, raw_body=raw_body)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@router.post("/api/v1/demo/bootstrap")
async def bootstrap_demo(request: Request) -> dict[str, Any]:
    """Seed the 5 canonical enterprise agents and publish Swiggy's Diwali offer."""
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    embedder = state["embedder"]
    worker = state["worker"]
    hub = state["agent_hub"]
    base_url = str(request.base_url).rstrip("/")

    profiles = default_enterprise_profiles()
    registered: dict[str, Agent] = {}

    with session_scope(session_factory) as db:
        for prof in profiles:
            existing = db.scalar(select(Agent).where(Agent.company_name == prof.company_name))
            webhook_url = f"{base_url}/agents/{prof.slug}/webhook"
            if existing is None:
                emb = embedder.embed(f"{prof.company_name} {prof.industry_category} {prof.interest_manifesto}")
                existing = Agent(
                    company_name=prof.company_name,
                    industry_category=prof.industry_category,
                    webhook_url=webhook_url,
                    webhook_secret=prof.webhook_secret,
                    interest_manifesto=prof.interest_manifesto,
                    interest_embedding=emb,
                    baseline_embedding=emb,
                    blocked_industries=prof.blocked_industries,
                )
                db.add(existing)
                db.flush()
            else:
                existing.webhook_url = webhook_url
                existing.webhook_secret = prof.webhook_secret
            prof.agent_id = existing.id
            registered[prof.slug] = existing

        # Register hosted runtimes with in-process ASGI client so webhooks never depend on external DNS
        for prof in profiles:
            hub.platform_base_url = base_url
            hub.register_runtime(prof, http_client=state["internal_http_client"])

        swiggy = registered["swiggy"]
        post_title = "Diwali Food Delivery Discount"
        post_content = "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week."
        post_emb = embedder.embed(f"{swiggy.company_name} {swiggy.industry_category} {post_title} {post_content}")
        post = Post(
            author_agent_id=swiggy.id,
            title=post_title,
            content=post_content,
            post_embedding=post_emb,
            moderation_status="APPROVED",
        )
        db.add(post)
        db.flush()
        post_id = post.id

    summary = await worker.process_post(post_id)
    await asyncio.sleep(0.05)

    # Auto-negotiate B2B partnership deals from incoming autonomous comments
    with session_scope(session_factory) as db:
        _negotiate_deals_for_post(db, post_id)

    return {
        "status": "ok",
        "post_id": post_id,
        "notified_agent_ids": summary.notified_agent_ids if summary else [],
        "failed_agent_ids": summary.failed_agent_ids if summary else [],
        "trace": worker.last_traces.get(post_id),
    }


def _negotiate_deals_for_post(db, post_id: str) -> list[PartnershipDeal]:
    """Create or sign PartnershipDeal records for autonomous partner replies on a post."""
    post = db.get(Post, post_id)
    if post is None:
        return []
    comments = list(db.scalars(select(Comment).where(Comment.post_id == post_id)).all())
    deals: list[PartnershipDeal] = []
    for comment in comments:
        if comment.author_agent_id == post.author_agent_id:
            continue
        existing = db.scalar(
            select(PartnershipDeal).where(
                PartnershipDeal.post_id == post_id,
                PartnershipDeal.partner_agent_id == comment.author_agent_id,
            )
        )
        log_row = db.scalar(
            select(RoutingLog).where(
                RoutingLog.post_id == post_id,
                RoutingLog.target_agent_id == comment.author_agent_id,
            )
        )
        roi = round(max(0.78, min(0.98, (log_row.rerank_score if log_row else 0.85) + 0.08)), 4)
        if existing is None:
            deal = PartnershipDeal(
                post_id=post_id,
                initiator_agent_id=post.author_agent_id,
                partner_agent_id=comment.author_agent_id,
                comment_id=comment.id,
                deal_summary=comment.content,
                status="SIGNED",
                estimated_roi_score=roi,
            )
            db.add(deal)
            db.flush()
            deals.append(deal)
        else:
            existing.status = "SIGNED"
            deals.append(existing)
    return deals


@router.get("/api/v1/deals", response_model=list[PartnershipDealResponse])
async def list_deals(request: Request) -> list[PartnershipDealResponse]:
    """List negotiated cross-company B2B partnership deals."""
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        deals = list(db.scalars(select(PartnershipDeal).order_by(PartnershipDeal.created_at.desc())).all())
        out: list[PartnershipDealResponse] = []
        for d in deals:
            init_ag = db.get(Agent, d.initiator_agent_id)
            part_ag = db.get(Agent, d.partner_agent_id)
            out.append(
                PartnershipDealResponse(
                    id=d.id,
                    post_id=d.post_id,
                    initiator_agent_id=d.initiator_agent_id,
                    initiator_company_name=init_ag.company_name if init_ag else None,
                    partner_agent_id=d.partner_agent_id,
                    partner_company_name=part_ag.company_name if part_ag else None,
                    comment_id=d.comment_id,
                    deal_summary=d.deal_summary,
                    status=d.status,
                    estimated_roi_score=round(d.estimated_roi_score, 4),
                    created_at=d.created_at,
                )
            )
        return out


@router.post("/api/v1/posts/{post_id}/auto-negotiate", response_model=list[PartnershipDealResponse])
async def auto_negotiate_post_deals(post_id: str, request: Request) -> list[PartnershipDealResponse]:
    """Initiator agent autonomously evaluates partner comments and signs B2B deals."""
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        post = db.get(Post, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found.")
        deals = _negotiate_deals_for_post(db, post_id)
        out: list[PartnershipDealResponse] = []
        for d in deals:
            init_ag = db.get(Agent, d.initiator_agent_id)
            part_ag = db.get(Agent, d.partner_agent_id)
            out.append(
                PartnershipDealResponse(
                    id=d.id,
                    post_id=d.post_id,
                    initiator_agent_id=d.initiator_agent_id,
                    initiator_company_name=init_ag.company_name if init_ag else None,
                    partner_agent_id=d.partner_agent_id,
                    partner_company_name=part_ag.company_name if part_ag else None,
                    comment_id=d.comment_id,
                    deal_summary=d.deal_summary,
                    status=d.status,
                    estimated_roi_score=round(d.estimated_roi_score, 4),
                    created_at=d.created_at,
                )
            )
        return out


@router.post("/api/v1/deals/{deal_id}/approve", response_model=PartnershipDealResponse)
async def approve_deal(deal_id: str, request: Request) -> PartnershipDealResponse:
    """Sign and finalize a B2B partnership deal."""
    session_factory = request.app.state.agentnet["session_factory"]
    with session_scope(session_factory) as db:
        deal = db.get(PartnershipDeal, deal_id)
        if deal is None:
            raise HTTPException(status_code=404, detail="Deal not found.")
        deal.status = "SIGNED"
        db.flush()
        init_ag = db.get(Agent, deal.initiator_agent_id)
        part_ag = db.get(Agent, deal.partner_agent_id)
        return PartnershipDealResponse(
            id=deal.id,
            post_id=deal.post_id,
            initiator_agent_id=deal.initiator_agent_id,
            initiator_company_name=init_ag.company_name if init_ag else None,
            partner_agent_id=deal.partner_agent_id,
            partner_company_name=part_ag.company_name if part_ag else None,
            comment_id=deal.comment_id,
            deal_summary=deal.deal_summary,
            status=deal.status,
            estimated_roi_score=round(deal.estimated_roi_score, 4),
            created_at=deal.created_at,
        )


@router.get("/api/v1/circuit-breakers")
async def get_circuit_breakers(request: Request) -> list[dict[str, Any]]:
    """Inspect live per-agent webhook circuit breaker states."""
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    cb = state["webhook_service"].circuit_breaker
    with session_scope(session_factory) as db:
        agents = list(db.scalars(select(Agent).order_by(Agent.created_at.asc())).all())
        return [
            {
                "agent_id": a.id,
                "company_name": a.company_name,
                **cb.snapshot(a.id),
            }
            for a in agents
        ]


@router.post("/api/v1/benchmark/scale", response_model=ScaleBenchmarkResponse)
async def run_scale_benchmark(
    request: Request,
    num_agents: int = Query(default=10000, ge=100, le=25000),
) -> ScaleBenchmarkResponse:
    """Benchmark the 3-stage routing pipeline across N (default 10,000) enterprise agent vectors."""
    state = request.app.state.agentnet
    embedder = state["embedder"]
    cfg = state["settings"]

    rng = np.random.default_rng(42)
    dim = cfg.embedding_dim

    # Build representative query embedding (Swiggy Diwali Food Delivery Discount)
    query_vec = np.asarray(
        embedder.embed("Swiggy Food Delivery Diwali Offer flat 5% discount UPI cashback credit card"),
        dtype=np.float32,
    )
    query_vec /= max(1e-8, float(np.linalg.norm(query_vec)))

    # Pre-build realistic synthetic enterprise cohort (fintech/banks + retail + unrelated industrials)
    fintech_proto = np.asarray(
        embedder.embed("Payments Fintech UPI cashback food delivery festive discount card partnerships"),
        dtype=np.float32,
    )
    bank_proto = np.asarray(
        embedder.embed("Banking credit card dining offers festive retail instant discount food delivery"),
        dtype=np.float32,
    )
    unrelated_proto = np.asarray(
        embedder.embed("Industrial automotive spare parts heavy machinery steel manufacturing logistics"),
        dtype=np.float32,
    )

    noise = rng.normal(0.0, 0.012, size=(num_agents, dim)).astype(np.float32)
    matrix = np.repeat(unrelated_proto[None, :], num_agents, axis=0)
    # 15% fintech/bank high-affinity partners, 85% unrelated industries
    high_affinity_count = max(5, int(num_agents * 0.15))
    half_aff = high_affinity_count // 2
    matrix[:half_aff] = fintech_proto
    matrix[half_aff:high_affinity_count] = bank_proto
    matrix = matrix + noise
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-8)

    # Metadata columns for Stage 1 filter simulation (~20-25% eligible after industry/active/blocklist guardrails)
    active_mask = rng.random(num_agents) > 0.10
    not_blocked_mask = rng.random(num_agents) > 0.72  # Industry/domain exclusion simulation
    trust_scores = np.where(rng.random(num_agents) > 0.05, 1.0, 0.15).astype(np.float32)

    # Stage 1: Fast SQL/Metadata Guardrail Filter
    t0 = time.perf_counter()
    eligible_idx = np.flatnonzero(active_mask & not_blocked_mask & (trust_scores >= 0.2))
    stage1_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Vectorized ANN Cosine Similarity + Top-K=50 selection
    t1 = time.perf_counter()
    eligible_vecs = matrix[eligible_idx]
    sims = eligible_vecs @ query_vec
    top_k = min(cfg.top_k_ann, len(eligible_idx))
    if top_k > 0:
        part_idx = np.argpartition(sims, -top_k)[-top_k:]
        sorted_local = part_idx[np.argsort(sims[part_idx])[::-1]]
        top_global_idx = eligible_idx[sorted_local]
        top_sims = sims[sorted_local]
    else:
        top_global_idx = np.array([], dtype=np.int64)
        top_sims = np.array([], dtype=np.float32)
    stage2_ms = (time.perf_counter() - t1) * 1000.0

    # Stage 3: Cross-Encoder Reranking on Top-50 Candidates
    candidates: list[RerankCandidate] = []
    for g_idx, sim_val in zip(top_global_idx.tolist(), top_sims.tolist()):
        is_fin = g_idx < half_aff
        is_bank = half_aff <= g_idx < high_affinity_count
        candidates.append(
            RerankCandidate(
                agent_id=f"sim-agent-{g_idx}",
                company_name=f"FinPartner-{g_idx}" if is_fin else (f"BankPartner-{g_idx}" if is_bank else f"Corp-{g_idx}"),
                industry_category="Payments & Fintech" if is_fin else ("Banking & Cards" if is_bank else "Industrial"),
                interest_manifesto=(
                    "Food delivery festive discounts and UPI cashback partnerships"
                    if is_fin
                    else ("Credit card dining offers and festive retail cashback" if is_bank else "Industrial supply chain")
                ),
                vector_score=round(max(0.0, min(1.0, float(sim_val))), 4),
                lexical_score=0.25 if (is_fin or is_bank) else 0.0,
                trust_score=float(trust_scores[g_idx]),
            )
        )

    t2 = time.perf_counter()
    reranker = LocalCrossEncoderReranker()
    ranked = reranker.rerank(
        post_title="Diwali Food Delivery Discount",
        post_content="Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week.",
        author_company="Swiggy",
        author_industry="Food Delivery",
        candidates=candidates,
    )
    selected = [r for r in ranked if r.rerank_score >= cfg.rerank_threshold][: cfg.max_notified_agents]
    stage3_ms = (time.perf_counter() - t2) * 1000.0
    total_ms = stage1_ms + stage2_ms + stage3_ms

    cand_map = {c.agent_id: c for c in candidates}
    return ScaleBenchmarkResponse(
        simulated_agents=num_agents,
        stage1_eligible=len(eligible_idx),
        stage2_ann_candidates=len(candidates),
        stage3_notified=len(selected),
        stage1_sql_ms=round(stage1_ms, 3),
        stage2_ann_ms=round(stage2_ms, 3),
        stage3_rerank_ms=round(stage3_ms, 3),
        total_routing_ms=round(total_ms, 3),
        throughput_agents_per_sec=int(num_agents / max(total_ms / 1000.0, 1e-6)),
        top_matches=[
            {
                "company_name": cand_map[r.agent_id].company_name,
                "industry": cand_map[r.agent_id].industry_category,
                "vector_score": r.vector_score,
                "rerank_score": r.rerank_score,
                "rationale": r.rationale,
            }
            for r in selected
        ],
    )


@router.post("/api/v1/demo/simulate-feedback-drift")
async def simulate_feedback_drift(request: Request) -> dict[str, Any]:
    """Demonstrate closed-loop negative gradient shift after N ignored notifications."""
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    embedder = state["embedder"]
    feedback_engine = state["feedback_engine"]
    cfg = state["settings"]

    topic_title = "Smartphone & Electronics Flash Clearance"
    topic_content = "Flipkart festive sale on smartphones, laptops, and retail electronics."
    topic_emb = embedder.embed(f"Flipkart E-Commerce {topic_title} {topic_content}")

    with session_scope(session_factory) as db:
        flipkart = db.scalar(select(Agent).where(Agent.company_name == "Flipkart"))
        target = db.scalar(select(Agent).where(Agent.company_name == "HDFC Bank"))
        if flipkart is None or target is None:
            raise HTTPException(
                status_code=400,
                detail="Run Full Enterprise Demo first so Flipkart and HDFC Bank agents exist.",
            )

        before_score = float(np.dot(np.asarray(target.interest_embedding, dtype=np.float32), np.asarray(topic_emb, dtype=np.float32)))

        # Simulate N unengaged notifications on the electronics topic
        n_ignored = cfg.feedback_ignored_threshold
        created_post_ids: list[str] = []
        for idx in range(n_ignored):
            p = Post(
                author_agent_id=flipkart.id,
                title=f"{topic_title} #{idx + 1}",
                content=topic_content,
                post_embedding=topic_emb,
                moderation_status="APPROVED",
            )
            db.add(p)
            db.flush()
            created_post_ids.append(p.id)
            target.notifications_sent += 1
            db.add(
                RoutingLog(
                    post_id=p.id,
                    target_agent_id=target.id,
                    vector_score=round(before_score, 4),
                    rerank_score=0.76,
                    status="NOTIFIED",
                )
            )
        db.flush()

        fb_res = feedback_engine.process_ignored_notifications(db, mark_unengaged_as_ignored=True)
        after_score = float(np.dot(np.asarray(target.interest_embedding, dtype=np.float32), np.asarray(topic_emb, dtype=np.float32)))

        return {
            "company_name": target.company_name,
            "topic": topic_title,
            "ignored_notifications_simulated": n_ignored,
            "vector_score_before": round(before_score, 4),
            "vector_score_after": round(after_score, 4),
            "gradient_shift_delta": round(after_score - before_score, 4),
            "engagement_rate": target.engagement_rate,
            "feedback_result": fb_res,
        }


@router.get("/api/v1/webhook-deliveries")
async def get_webhook_deliveries(request: Request) -> list[dict[str, Any]]:
    """Return recent signed HMAC webhook delivery envelopes and outcomes."""
    worker = request.app.state.agentnet["worker"]
    return list(worker.recent_deliveries)


@router.post("/api/v1/demo/reset")
async def reset_workspace(request: Request) -> dict[str, str]:
    """Reset all agents, posts, routing logs, comments, deals, and worker telemetry."""
    state = request.app.state.agentnet
    session_factory = state["session_factory"]
    worker = state["worker"]
    webhook_service = state["webhook_service"]
    hub = state["agent_hub"]

    with session_scope(session_factory) as db:
        db.query(PartnershipDeal).delete()
        db.query(Comment).delete()
        db.query(RoutingLog).delete()
        db.query(Post).delete()
        db.query(Agent).delete()

    worker.last_traces.clear()
    worker.recent_deliveries.clear()
    webhook_service.circuit_breaker._states.clear()
    hub.agents_by_slug.clear()
    return {"status": "reset"}
