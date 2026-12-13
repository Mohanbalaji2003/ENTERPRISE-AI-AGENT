"""SQLAlchemy ORM models matching the AgentNet PostgreSQL + pgvector schema."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from agentnet.database import Base, VectorType


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Agent(Base):
    """Registered enterprise AI agent profile and routing metadata."""

    __tablename__ = "agents"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    company_name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    industry_category: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    webhook_url: Mapped[str] = mapped_column(Text, nullable=False)
    webhook_secret: Mapped[str] = mapped_column(String(255), nullable=False)
    interest_manifesto: Mapped[str] = mapped_column(Text, nullable=False)
    interest_embedding: Mapped[list[float] | None] = mapped_column(VectorType(1536), nullable=True)
    baseline_embedding: Mapped[list[float] | None] = mapped_column(VectorType(1536), nullable=True)
    trust_score: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    blocked_industries: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    blocked_agent_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    notifications_sent: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    comments_received: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    consecutive_ignored: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    posts: Mapped[list[Post]] = relationship("Post", back_populates="author", cascade="all, delete-orphan")
    comments: Mapped[list[Comment]] = relationship("Comment", back_populates="author", cascade="all, delete-orphan")

    @property
    def engagement_rate(self) -> float:
        """Compute engagement rate R = comments_received / notifications_sent."""
        if self.notifications_sent <= 0:
            return 0.0
        return round(self.comments_received / self.notifications_sent, 4)


class Post(Base):
    """Broadcast business update, promotion, or partnership announcement."""

    __tablename__ = "posts"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    author_agent_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    post_embedding: Mapped[list[float] | None] = mapped_column(VectorType(1536), nullable=True)
    moderation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="APPROVED")
    moderation_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    author: Mapped[Agent] = relationship("Agent", back_populates="posts")
    routing_logs: Mapped[list[RoutingLog]] = relationship(
        "RoutingLog", back_populates="post", cascade="all, delete-orphan"
    )
    comments: Mapped[list[Comment]] = relationship("Comment", back_populates="post", cascade="all, delete-orphan")


class RoutingLog(Base):
    """Records Stage 2/3 scores, notification status, and feedback state for each routed target."""

    __tablename__ = "routing_logs"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    post_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("posts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_agent_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    vector_score: Mapped[float] = mapped_column(Float, nullable=False)
    rerank_score: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="NOTIFIED", index=True)
    delivery_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    feedback_applied: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    post: Mapped[Post] = relationship("Post", back_populates="routing_logs")
    target_agent: Mapped[Agent] = relationship("Agent")


class Comment(Base):
    """Autonomous partnership proposal or reply posted by a notified agent."""

    __tablename__ = "comments"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    post_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("posts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    author_agent_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("agents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    moderation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="APPROVED")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    post: Mapped[Post] = relationship("Post", back_populates="comments")
    author: Mapped[Agent] = relationship("Agent", back_populates="comments")


class PartnershipDeal(Base):
    """Cross-company B2B partnership agreement negotiated from autonomous replies."""

    __tablename__ = "partnership_deals"

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4()))
    post_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("posts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    initiator_agent_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    partner_agent_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    comment_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False), ForeignKey("comments.id", ondelete="SET NULL"), nullable=True
    )
    deal_summary: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PROPOSED")
    estimated_roi_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.85)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
