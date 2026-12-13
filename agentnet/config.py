"""Configuration settings for AgentNet."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./agentnet.db")
    stream_backend: str = os.getenv("STREAM_BACKEND", "memory")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    redis_stream_key: str = os.getenv("REDIS_STREAM_KEY", "agentnet:post.published")
    redis_consumer_group: str = os.getenv("REDIS_CONSUMER_GROUP", "agentnet-routers")

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "1536"))
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")

    reranker_provider: str = os.getenv("RERANKER_PROVIDER", "local")
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")

    top_k_ann: int = int(os.getenv("TOP_K_ANN", "50"))
    rerank_threshold: float = float(os.getenv("RERANK_THRESHOLD", "0.75"))
    max_notified_agents: int = int(os.getenv("MAX_NOTIFIED_AGENTS", "5"))

    webhook_timeout_seconds: float = float(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "5.0"))
    webhook_max_retries: int = int(os.getenv("WEBHOOK_MAX_RETRIES", "3"))
    webhook_backoff_base_seconds: float = float(os.getenv("WEBHOOK_BACKOFF_BASE_SECONDS", "0.25"))
    circuit_breaker_failure_threshold: int = int(os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3"))
    circuit_breaker_cooldown_seconds: float = float(os.getenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "30.0"))

    feedback_ignored_threshold: int = int(os.getenv("FEEDBACK_IGNORED_THRESHOLD", "3"))
    feedback_learning_rate: float = float(os.getenv("FEEDBACK_LEARNING_RATE", "0.20"))
    feedback_positive_rate: float = float(os.getenv("FEEDBACK_POSITIVE_RATE", "0.08"))


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings()
