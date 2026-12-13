"""Shared pytest fixtures for AgentNet test suite."""

from __future__ import annotations

from pathlib import Path
import pytest

from agentnet.config import Settings


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    db_file = tmp_path / "test_agentnet.db"
    return Settings(
        database_url=f"sqlite:///{db_file}",
        stream_backend="memory",
        embedding_provider="local",
        reranker_provider="local",
        rerank_threshold=0.75,
        max_notified_agents=5,
        webhook_max_retries=2,
        webhook_backoff_base_seconds=0.01,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_cooldown_seconds=10.0,
        feedback_ignored_threshold=2,
        feedback_learning_rate=0.35,
        feedback_positive_rate=0.08,
    )
