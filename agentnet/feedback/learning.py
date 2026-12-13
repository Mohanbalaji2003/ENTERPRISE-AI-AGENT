"""Closed-loop feedback engine adjusting dynamic agent preference embeddings."""

from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentnet.config import Settings
from agentnet.models import Agent, Post, RoutingLog


def _normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.astype(np.float32).tolist()


class FeedbackEngine:
    """Updates agent dynamic interest vectors based on engagement and ignored history."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def record_engagement(self, db: Session, post: Post, agent: Agent) -> None:
        """Mark routing log ENGAGED and gently reinforce agent vector toward engaged post."""
        log_row = db.scalar(
            select(RoutingLog).where(
                RoutingLog.post_id == post.id,
                RoutingLog.target_agent_id == agent.id,
            )
        )
        if log_row is not None and log_row.status != "ENGAGED":
            log_row.status = "ENGAGED"
            log_row.feedback_applied = True
            agent.comments_received += 1
            agent.consecutive_ignored = 0

            if agent.interest_embedding is not None and post.post_embedding is not None:
                curr = np.asarray(agent.interest_embedding, dtype=np.float32)
                p_vec = np.asarray(post.post_embedding, dtype=np.float32)
                updated = curr + self.settings.feedback_positive_rate * p_vec
                agent.interest_embedding = _normalize(updated)

    def process_ignored_notifications(
        self,
        db: Session,
        *,
        post_id: str | None = None,
        mark_unengaged_as_ignored: bool = True,
    ) -> dict:
        """Mark unengaged notifications as IGNORED and apply negative gradient shifts."""
        stmt = select(RoutingLog).where(RoutingLog.status == "NOTIFIED")
        if post_id is not None:
            stmt = stmt.where(RoutingLog.post_id == post_id)

        unengaged_logs = list(db.scalars(stmt).all())
        ignored_marked = 0
        if mark_unengaged_as_ignored:
            for log_row in unengaged_logs:
                log_row.status = "IGNORED"
                ignored_marked += 1
                agent = db.get(Agent, log_row.target_agent_id)
                if agent is not None:
                    agent.consecutive_ignored += 1
            db.flush()

        # Gather all IGNORED logs that haven't had feedback applied yet
        pending_stmt = select(RoutingLog).where(
            RoutingLog.status == "IGNORED",
            RoutingLog.feedback_applied.is_(False),
        )
        if post_id is not None:
            pending_stmt = pending_stmt.where(RoutingLog.post_id == post_id)

        pending_logs = list(db.scalars(pending_stmt).all())
        by_agent: dict[str, list[RoutingLog]] = {}
        for log_row in pending_logs:
            by_agent.setdefault(log_row.target_agent_id, []).append(log_row)

        agents_updated: list[dict] = []
        for agent_id, logs in by_agent.items():
            agent = db.get(Agent, agent_id)
            if agent is None:
                continue

            if max(agent.consecutive_ignored, len(logs)) < self.settings.feedback_ignored_threshold:
                # Wait until N ignored instances accumulate before shifting vector
                continue

            post_vecs: list[np.ndarray] = []
            for log_row in logs:
                post = db.get(Post, log_row.post_id)
                if post is not None and post.post_embedding is not None:
                    post_vecs.append(np.asarray(post.post_embedding, dtype=np.float32))
                log_row.feedback_applied = True

            if post_vecs and agent.interest_embedding is not None:
                curr = np.asarray(agent.interest_embedding, dtype=np.float32)
                mean_ignored = np.mean(np.vstack(post_vecs), axis=0)
                # Negative gradient shift away from unengaged topics + slight baseline regularization
                shifted = curr - self.settings.feedback_learning_rate * mean_ignored
                if agent.baseline_embedding is not None:
                    base = np.asarray(agent.baseline_embedding, dtype=np.float32)
                    shifted = 0.95 * shifted + 0.05 * base
                agent.interest_embedding = _normalize(shifted)
                applied_streak = max(agent.consecutive_ignored, len(logs))
                agent.consecutive_ignored = 0

                agents_updated.append(
                    {
                        "agent_id": agent.id,
                        "company_name": agent.company_name,
                        "ignored_count_applied": len(logs),
                        "consecutive_ignored_before_update": applied_streak,
                        "engagement_rate": agent.engagement_rate,
                    }
                )

        return {
            "ignored_marked": ignored_marked,
            "agents_updated": agents_updated,
        }
