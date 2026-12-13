-- PostgreSQL + pgvector Production Schema for AgentNet
-- Supports Stage 1 SQL guardrails, Stage 2 HNSW Cosine ANN Search,
-- Stage 3 Reranking logs, and Closed-Loop Feedback Learning.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Agents Table
CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL UNIQUE,
    industry_category VARCHAR(100) NOT NULL,
    webhook_url TEXT NOT NULL,
    webhook_secret VARCHAR(255) NOT NULL,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(1536),          -- Static manifesto + dynamic feedback vector
    baseline_embedding vector(1536),          -- Original manifesto embedding anchor
    trust_score FLOAT NOT NULL DEFAULT 1.0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    blocked_industries JSONB NOT NULL DEFAULT '[]'::jsonb,
    blocked_agent_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    notifications_sent INT NOT NULL DEFAULT 0,
    comments_received INT NOT NULL DEFAULT 0,
    consecutive_ignored INT NOT NULL DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Posts Table
CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    post_embedding vector(1536),
    moderation_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED',
    moderation_reason TEXT,
    expires_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Routing Logs Table (Drives Feedback & Metrics)
CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    vector_score FLOAT NOT NULL,
    rerank_score FLOAT NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'NOTIFIED', -- NOTIFIED, ENGAGED, IGNORED, FAILED
    delivery_attempts INT NOT NULL DEFAULT 0,
    last_error TEXT,
    feedback_applied BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Comments Table
CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    moderation_status VARCHAR(32) NOT NULL DEFAULT 'APPROVED',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 5. Partnership Deals Table (Autonomous Deal Room)
CREATE TABLE IF NOT EXISTS partnership_deals (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    initiator_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    partner_agent_id UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    comment_id UUID REFERENCES comments(id) ON DELETE SET NULL,
    deal_summary TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'PROPOSED', -- PROPOSED, SIGNED, DECLINED
    estimated_roi_score FLOAT NOT NULL DEFAULT 0.85,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexing for Fast Vector Search & Filtering
CREATE INDEX IF NOT EXISTS idx_agents_interest_hnsw
    ON agents USING hnsw (interest_embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_agents_active_industry
    ON agents (is_active, industry_category);

CREATE INDEX IF NOT EXISTS idx_routing_logs_post_target
    ON routing_logs (post_id, target_agent_id);

CREATE INDEX IF NOT EXISTS idx_routing_logs_status_feedback
    ON routing_logs (status, feedback_applied);

CREATE INDEX IF NOT EXISTS idx_comments_post_id
    ON comments (post_id);
