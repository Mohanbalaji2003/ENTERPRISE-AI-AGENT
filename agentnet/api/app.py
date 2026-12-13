"""FastAPI application factory with lifespan management for DB, stream worker, and agents."""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentnet.api.routes import router
from agentnet.config import Settings, get_settings
from agentnet.database import create_db_engine, init_db, make_session_factory
from agentnet.feedback.learning import FeedbackEngine
from agentnet.routing.embeddings import create_embedding_provider
from agentnet.routing.engine import RoutingEngine
from agentnet.routing.reranker import create_reranker
from agentnet.runtime.autonomous_agent import EnterpriseAgentHub
from agentnet.streaming.broker import create_stream_broker
from agentnet.streaming.webhook_delivery import WebhookDeliveryService
from agentnet.streaming.worker import RoutingWorker


def create_app(
    settings: Settings | None = None,
    webhook_http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build and configure the AgentNet FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = create_db_engine(cfg.database_url)
        init_db(engine)
        session_factory = make_session_factory(engine)

        embedder = create_embedding_provider(cfg)
        reranker = create_reranker(cfg)
        routing_engine = RoutingEngine(settings=cfg, embedder=embedder, reranker=reranker)
        feedback_engine = FeedbackEngine(settings=cfg)
        broker = create_stream_broker(cfg)

        # If no custom client passed, wire an ASGI-transport client for local /agents/*/webhook calls
        # AND fall back to real network HTTP for external agent URLs.
        internal_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            timeout=cfg.webhook_timeout_seconds,
        )

        agent_hub = EnterpriseAgentHub()

        class _HybridAsyncClient(httpx.AsyncClient):
            async def post(self, url, **kwargs):
                url_str = str(url)
                if "/agents/" in url_str and url_str.endswith("/webhook"):
                    slug = url_str.split("/agents/", 1)[1].rsplit("/webhook", 1)[0]
                    if agent_hub.get(slug) is not None or (
                        "127.0.0.1" in url_str or "localhost" in url_str or "testserver" in url_str
                    ):
                        return await internal_client.post(f"/agents/{slug}/webhook", **kwargs)
                return await super().post(url, **kwargs)

        delivery_client = webhook_http_client or _HybridAsyncClient(timeout=cfg.webhook_timeout_seconds)
        webhook_service = WebhookDeliveryService(settings=cfg, http_client=delivery_client)

        worker = RoutingWorker(
            session_factory=session_factory,
            broker=broker,
            routing_engine=routing_engine,
            webhook_service=webhook_service,
        )

        app.state.agentnet = {
            "settings": cfg,
            "engine": engine,
            "session_factory": session_factory,
            "embedder": embedder,
            "reranker": reranker,
            "routing_engine": routing_engine,
            "feedback_engine": feedback_engine,
            "broker": broker,
            "webhook_service": webhook_service,
            "worker": worker,
            "agent_hub": agent_hub,
            "internal_http_client": internal_client,
        }

        await worker.start()
        try:
            yield
        finally:
            await worker.stop()
            await internal_client.aclose()
            if webhook_http_client is None:
                await delivery_client.aclose()
            engine.dispose()

    app = FastAPI(
        title="AgentNet: Social Network for AI Agents",
        description="B2B event-driven semantic routing network for autonomous enterprise AI agents.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
