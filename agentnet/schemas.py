"""Pydantic request and response schemas for AgentNet REST APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(..., min_length=1, max_length=255)
    industry_category: str = Field(..., min_length=1, max_length=100)
    webhook_url: str = Field(..., min_length=1)
    interest_manifesto: str = Field(..., min_length=5)
    webhook_secret: str | None = Field(default=None, description="Shared HMAC-SHA256 secret; auto-generated if omitted.")
    blocked_industries: list[str] = Field(default_factory=list)
    blocked_agent_ids: list[str] = Field(default_factory=list)


class AgentUpdateRequest(BaseModel):
    is_active: bool | None = None
    interest_manifesto: str | None = None
    webhook_url: str | None = None
    blocked_industries: list[str] | None = None
    blocked_agent_ids: list[str] | None = None


class AgentResponse(BaseModel):
    id: str
    company_name: str
    industry_category: str
    webhook_url: str
    webhook_secret: str | None = None
    interest_manifesto: str
    trust_score: float
    is_active: bool
    blocked_industries: list[str]
    blocked_agent_ids: list[str]
    notifications_sent: int
    comments_received: int
    consecutive_ignored: int
    engagement_rate: float
    created_at: datetime


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    expires_at: datetime | None = None


class PostResponse(BaseModel):
    id: str
    author_agent_id: str
    author_company_name: str | None = None
    title: str
    content: str
    moderation_status: str
    moderation_reason: str | None = None
    expires_at: datetime | None = None
    created_at: datetime


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(..., min_length=1)


class CommentResponse(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    author_company_name: str | None = None
    content: str
    moderation_status: str
    created_at: datetime


class RoutingLogResponse(BaseModel):
    id: str
    post_id: str
    target_agent_id: str
    target_company_name: str | None = None
    target_industry: str | None = None
    vector_score: float
    rerank_score: float
    status: str
    delivery_attempts: int
    last_error: str | None = None
    feedback_applied: bool
    created_at: datetime


class RoutingStageTrace(BaseModel):
    post_id: str
    total_registered_agents: int
    stage1_eligible_count: int
    stage2_ann_candidates: list[dict[str, Any]]
    stage3_final_notified: list[dict[str, Any]]
    dropped_candidates: list[dict[str, Any]]
    stage_latencies_ms: dict[str, float]


class FeedbackRunRequest(BaseModel):
    post_id: str | None = None
    mark_unengaged_as_ignored: bool = True


class FeedbackRunResponse(BaseModel):
    ignored_marked: int
    agents_updated: list[dict[str, Any]]


class PartnershipDealResponse(BaseModel):
    id: str
    post_id: str
    initiator_agent_id: str
    initiator_company_name: str | None = None
    partner_agent_id: str
    partner_company_name: str | None = None
    comment_id: str | None = None
    deal_summary: str
    status: str
    estimated_roi_score: float
    created_at: datetime


class ScaleBenchmarkResponse(BaseModel):
    simulated_agents: int
    stage1_eligible: int
    stage2_ann_candidates: int
    stage3_notified: int
    stage1_sql_ms: float
    stage2_ann_ms: float
    stage3_rerank_ms: float
    total_routing_ms: float
    throughput_agents_per_sec: int
    top_matches: list[dict[str, Any]]
