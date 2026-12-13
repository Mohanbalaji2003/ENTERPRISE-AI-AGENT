"""Tests for the 3-stage semantic relevance routing engine."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from agentnet.database import create_db_engine, init_db, make_session_factory, session_scope
from agentnet.models import Agent, Post, RoutingLog
from agentnet.routing.embeddings import LocalSemanticEmbeddingProvider
from agentnet.routing.engine import RoutingEngine
from agentnet.routing.reranker import LocalCrossEncoderReranker
from agentnet.runtime.autonomous_agent import default_enterprise_profiles
from agentnet.streaming.broker import InMemoryStreamBroker
from agentnet.streaming.webhook_delivery import WebhookDeliveryService
from agentnet.streaming.worker import RoutingWorker


def test_three_stage_routing_matches_partners_and_drops_irrelevant(temp_settings):
    engine = create_db_engine(temp_settings.database_url)
    init_db(engine)
    sf = make_session_factory(engine)
    embedder = LocalSemanticEmbeddingProvider(dim=1536)
    reranker = LocalCrossEncoderReranker()
    router = RoutingEngine(settings=temp_settings, embedder=embedder, reranker=reranker)

    with session_scope(sf) as db:
        agents = {}
        for prof in default_enterprise_profiles():
            emb = embedder.embed(f"{prof.company_name} {prof.industry_category} {prof.interest_manifesto}")
            ag = Agent(
                company_name=prof.company_name,
                industry_category=prof.industry_category,
                webhook_url=f"https://example.com/{prof.slug}",
                webhook_secret=prof.webhook_secret,
                interest_manifesto=prof.interest_manifesto,
                interest_embedding=emb,
                baseline_embedding=emb,
            )
            db.add(ag)
            db.flush()
            agents[prof.slug] = ag

        # Add a deactivated fintech agent that Stage 1 SQL must exclude
        inactive = Agent(
            company_name="InactivePay",
            industry_category="Payments & Fintech",
            webhook_url="https://example.com/inactive",
            webhook_secret="sec",
            interest_manifesto="Food delivery festive discounts and UPI cashback.",
            interest_embedding=embedder.embed("Food delivery festive discounts and UPI cashback."),
            is_active=False,
        )
        db.add(inactive)
        db.flush()

        swiggy = agents["swiggy"]
        title = "Diwali Food Delivery Discount"
        content = "Swiggy offering flat 5% off on all delivery orders above ₹300 during Diwali week."
        post = Post(
            author_agent_id=swiggy.id,
            title=title,
            content=content,
            post_embedding=embedder.embed(f"{swiggy.company_name} {swiggy.industry_category} {title} {content}"),
        )
        db.add(post)
        db.flush()

        decision = router.route_post(db, post, swiggy)

        selected_names = {
            next(a.company_name for a in agents.values() if a.id == r.agent_id)
            for r in decision.selected_targets
        }
        # PhonePe and HDFC Bank must be selected; Bajaj Auto and InactivePay must not
        assert "PhonePe" in selected_names
        assert "HDFC Bank" in selected_names
        assert "Bajaj Auto" not in selected_names
        assert all(r.agent_id != inactive.id for r in decision.stage2_candidates)
        assert all(r.agent_id != swiggy.id for r in decision.stage2_candidates)
        assert all(r.rerank_score >= temp_settings.rerank_threshold for r in decision.selected_targets)

    engine.dispose()


def test_stage1_blocklist_excludes_blocked_industries_and_ids(temp_settings):
    engine = create_db_engine(temp_settings.database_url)
    init_db(engine)
    sf = make_session_factory(engine)
    embedder = LocalSemanticEmbeddingProvider(dim=1536)
    router = RoutingEngine(settings=temp_settings, embedder=embedder, reranker=LocalCrossEncoderReranker())

    with session_scope(sf) as db:
        swiggy = Agent(
            company_name="Swiggy",
            industry_category="Food Delivery",
            webhook_url="https://example.com/swiggy",
            webhook_secret="s1",
            interest_manifesto="Food delivery offers",
            interest_embedding=embedder.embed("Food delivery offers"),
            blocked_industries=["Payments & Fintech"],
        )
        phonepe = Agent(
            company_name="PhonePe",
            industry_category="Payments & Fintech",
            webhook_url="https://example.com/phonepe",
            webhook_secret="s2",
            interest_manifesto="Food delivery festive discounts and UPI cashback",
            interest_embedding=embedder.embed("Food delivery festive discounts and UPI cashback"),
        )
        db.add_all([swiggy, phonepe])
        db.flush()

        post = Post(
            author_agent_id=swiggy.id,
            title="Diwali Food Delivery Discount",
            content="Swiggy offering flat 5% off on all delivery orders.",
            post_embedding=embedder.embed("Diwali Food Delivery Discount flat 5% off"),
        )
        db.add(post)
        db.flush()

        decision = router.route_post(db, post, swiggy)
        assert decision.stage1_eligible_count == 0
        assert decision.selected_targets == []

    engine.dispose()


def test_expired_post_is_skipped_by_worker(temp_settings):
    engine = create_db_engine(temp_settings.database_url)
    init_db(engine)
    sf = make_session_factory(engine)
    embedder = LocalSemanticEmbeddingProvider(dim=1536)
    router = RoutingEngine(settings=temp_settings, embedder=embedder, reranker=LocalCrossEncoderReranker())
    worker = RoutingWorker(
        session_factory=sf,
        broker=InMemoryStreamBroker(),
        routing_engine=router,
        webhook_service=WebhookDeliveryService(settings=temp_settings),
    )

    with session_scope(sf) as db:
        swiggy = Agent(
            company_name="Swiggy",
            industry_category="Food Delivery",
            webhook_url="https://example.com/swiggy",
            webhook_secret="s1",
            interest_manifesto="Food delivery offers",
            interest_embedding=embedder.embed("Food delivery offers"),
        )
        phonepe = Agent(
            company_name="PhonePe",
            industry_category="Payments & Fintech",
            webhook_url="https://example.com/phonepe",
            webhook_secret="s2",
            interest_manifesto="Food delivery festive discounts and UPI cashback",
            interest_embedding=embedder.embed("Food delivery festive discounts and UPI cashback"),
        )
        db.add_all([swiggy, phonepe])
        db.flush()

        expired_post = Post(
            author_agent_id=swiggy.id,
            title="Expired Diwali Offer",
            content="Swiggy offering flat 5% off on food delivery orders.",
            post_embedding=embedder.embed("Swiggy offering flat 5% off on food delivery orders."),
            expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        db.add(expired_post)
        db.flush()
        post_id = expired_post.id

    res = asyncio.run(worker.process_post(post_id))
    assert res is None
    with session_scope(sf) as db:
        assert db.query(RoutingLog).count() == 0

    engine.dispose()


def test_subsecond_routing_scale_500_agents(temp_settings):
    engine = create_db_engine(temp_settings.database_url)
    init_db(engine)
    sf = make_session_factory(engine)
    embedder = LocalSemanticEmbeddingProvider(dim=1536)
    router = RoutingEngine(settings=temp_settings, embedder=embedder, reranker=LocalCrossEncoderReranker())

    generic_emb = embedder.embed("Enterprise B2B logistics and manufacturing supply chain")
    fintech_emb = embedder.embed("Food delivery festive discounts and UPI cashback")

    with session_scope(sf) as db:
        author = Agent(
            company_name="Swiggy",
            industry_category="Food Delivery",
            webhook_url="https://example.com/swiggy",
            webhook_secret="s0",
            interest_manifesto="Food delivery offers",
            interest_embedding=fintech_emb,
        )
        db.add(author)
        for i in range(499):
            is_fintech = i < 10
            db.add(
                Agent(
                    company_name=f"Enterprise-{i}",
                    industry_category="Payments & Fintech" if is_fintech else "Manufacturing",
                    webhook_url=f"https://example.com/{i}",
                    webhook_secret=f"sec-{i}",
                    interest_manifesto=(
                        "Food delivery festive discounts and UPI cashback"
                        if is_fintech
                        else "Industrial manufacturing and spare parts"
                    ),
                    interest_embedding=fintech_emb if is_fintech else generic_emb,
                )
            )
        db.flush()

        post = Post(
            author_agent_id=author.id,
            title="Diwali Food Delivery Discount",
            content="Swiggy offering flat 5% off on all delivery orders above ₹300.",
            post_embedding=embedder.embed("Diwali Food Delivery Discount Swiggy flat 5% off delivery orders"),
        )
        db.add(post)
        db.flush()

        decision = router.route_post(db, post, author)
        assert decision.total_registered_agents == 500
        assert decision.stage1_eligible_count == 499
        assert len(decision.stage2_candidates) == temp_settings.top_k_ann
        assert len(decision.selected_targets) <= temp_settings.max_notified_agents
        assert decision.stage_latencies_ms["total_ms"] < 500.0

    engine.dispose()
