"""3-Stage Multi-Tier Semantic Relevance Routing Engine."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentnet.config import Settings
from agentnet.models import Agent, Post
from agentnet.routing.embeddings import EmbeddingProvider
from agentnet.routing.reranker import RerankCandidate, RerankedResult, Reranker

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RoutingDecision:
    """Full 3-stage trace and final notification selections for a post."""

    post_id: str
    total_registered_agents: int
    stage1_eligible_count: int
    stage2_candidates: list[RerankCandidate]
    stage3_ranked: list[RerankedResult]
    selected_targets: list[RerankedResult]
    dropped_candidates: list[RerankedResult]
    stage_latencies_ms: dict[str, float]


class RoutingEngine:
    """Executes Stage 1 SQL filters, Stage 2 Dense+Lexical ANN search, and Stage 3 Reranking."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        reranker: Reranker,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker

    @staticmethod
    def _lexical_overlap(post_text: str, manifesto: str) -> float:
        p_tokens = {t for t in _TOKEN_RE.findall(post_text.lower()) if len(t) > 2}
        m_tokens = {t for t in _TOKEN_RE.findall(manifesto.lower()) if len(t) > 2}
        if not p_tokens or not m_tokens:
            return 0.0
        return len(p_tokens & m_tokens) / max(1, min(len(p_tokens), len(m_tokens)))

    def _stage1_sql_filter(self, db: Session, post: Post, author: Agent) -> tuple[int, list[Agent]]:
        """Stage 1: Fast SQL metadata guardrails (active flag, self-exclusion, industry/ID blocklists)."""
        total_count = len(db.scalars(select(Agent.id)).all())

        # SQL-level filtering for active status and self-exclusion
        stmt = select(Agent).where(
            Agent.is_active.is_(True),
            Agent.id != author.id,
            Agent.trust_score >= 0.2,
        )
        candidates = list(db.scalars(stmt).all())

        # Enforce bidirectional industry and agent ID blocklists
        author_blocked_industries = {ind.lower() for ind in (author.blocked_industries or [])}
        author_blocked_ids = set(author.blocked_agent_ids or [])

        eligible: list[Agent] = []
        for agent in candidates:
            agent_blocked_industries = {ind.lower() for ind in (agent.blocked_industries or [])}
            agent_blocked_ids = set(agent.blocked_agent_ids or [])

            if agent.id in author_blocked_ids or author.id in agent_blocked_ids:
                continue
            if agent.industry_category.lower() in author_blocked_industries:
                continue
            if author.industry_category.lower() in agent_blocked_industries:
                continue
            eligible.append(agent)

        return total_count, eligible

    def _stage2_ann_retrieval(
        self,
        db: Session,
        post: Post,
        post_vec: np.ndarray,
        eligible_agents: list[Agent],
    ) -> list[RerankCandidate]:
        """Stage 2: Hybrid Dense Vector (pgvector HNSW or vectorized Cosine ANN) + Lexical retrieval."""
        if not eligible_agents:
            return []

        post_text = f"{post.title} {post.content}"
        eligible_map = {a.id: a for a in eligible_agents}

        # Use native pgvector HNSW cosine distance when running on PostgreSQL
        dense_scores: dict[str, float] = {}
        if db.bind is not None and db.bind.dialect.name == "postgresql":
            eligible_ids = list(eligible_map.keys())
            vec_literal = "[" + ",".join(f"{float(x):.6f}" for x in post_vec) + "]"
            sql = text(
                """
                SELECT id::text, 1 - (interest_embedding <=> CAST(:qvec AS vector)) AS cosine_sim
                FROM agents
                WHERE id::text = ANY(:ids) AND interest_embedding IS NOT NULL
                ORDER BY interest_embedding <=> CAST(:qvec AS vector)
                LIMIT :top_k
                """
            )
            rows = db.execute(
                sql,
                {"qvec": vec_literal, "ids": eligible_ids, "top_k": self.settings.top_k_ann},
            ).fetchall()
            for row in rows:
                dense_scores[str(row[0])] = float(row[1])
        else:
            # Vectorized cosine similarity over eligible agents
            vecs = []
            ids = []
            for agent in eligible_agents:
                emb = agent.interest_embedding
                if emb is None:
                    emb = self.embedder.embed(f"{agent.company_name} {agent.industry_category} {agent.interest_manifesto}")
                arr = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                vecs.append(arr)
                ids.append(agent.id)

            matrix = np.vstack(vecs)
            sims = matrix @ post_vec
            for idx, agent_id in enumerate(ids):
                dense_scores[agent_id] = float(sims[idx])

        # Hybrid combine dense cosine similarity + lexical overlap bonus
        candidates: list[RerankCandidate] = []
        for agent_id, dense in dense_scores.items():
            agent = eligible_map[agent_id]
            lex = self._lexical_overlap(post_text, agent.interest_manifesto)
            hybrid_vector_score = max(0.0, min(1.0, 0.88 * max(0.0, dense) + 0.12 * lex))
            candidates.append(
                RerankCandidate(
                    agent_id=agent.id,
                    company_name=agent.company_name,
                    industry_category=agent.industry_category,
                    interest_manifesto=agent.interest_manifesto,
                    vector_score=round(hybrid_vector_score, 4),
                    lexical_score=round(lex, 4),
                    trust_score=agent.trust_score,
                )
            )

        candidates.sort(key=lambda c: c.vector_score, reverse=True)
        return candidates[: self.settings.top_k_ann]

    def route_post(self, db: Session, post: Post, author: Agent) -> RoutingDecision:
        """Execute full 3-tier routing pipeline for a published post."""
        # Ensure post embedding exists
        if post.post_embedding is None:
            post_emb = self.embedder.embed(f"{author.company_name} {author.industry_category} {post.title} {post.content}")
            post.post_embedding = post_emb
        else:
            post_emb = post.post_embedding

        post_vec = np.asarray(post_emb, dtype=np.float32)
        p_norm = float(np.linalg.norm(post_vec))
        if p_norm > 0:
            post_vec = post_vec / p_norm

        # Stage 1: Fast SQL Metadata Guardrails
        t0 = time.perf_counter()
        total_agents, eligible_agents = self._stage1_sql_filter(db, post, author)
        stage1_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Dense Vector ANN Search (Top K = 50)
        t1 = time.perf_counter()
        stage2_candidates = self._stage2_ann_retrieval(db, post, post_vec, eligible_agents)
        stage2_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: High-Precision Reranker / LLM Judge
        t2 = time.perf_counter()
        stage3_ranked = self.reranker.rerank(
            post_title=post.title,
            post_content=post.content,
            author_company=author.company_name,
            author_industry=author.industry_category,
            candidates=stage2_candidates,
        )
        stage3_ms = (time.perf_counter() - t2) * 1000.0

        selected: list[RerankedResult] = []
        dropped: list[RerankedResult] = []
        for item in stage3_ranked:
            if item.rerank_score >= self.settings.rerank_threshold and len(selected) < self.settings.max_notified_agents:
                selected.append(item)
            else:
                dropped.append(item)

        return RoutingDecision(
            post_id=post.id,
            total_registered_agents=total_agents,
            stage1_eligible_count=len(eligible_agents),
            stage2_candidates=stage2_candidates,
            stage3_ranked=stage3_ranked,
            selected_targets=selected,
            dropped_candidates=dropped,
            stage_latencies_ms={
                "stage1_sql_ms": round(stage1_ms, 3),
                "stage2_ann_ms": round(stage2_ms, 3),
                "stage3_rerank_ms": round(stage3_ms, 3),
                "total_ms": round(stage1_ms + stage2_ms + stage3_ms, 3),
            },
        )
