"""Tests for closed-loop feedback and dynamic profile learning."""

from __future__ import annotations

import numpy as np

from agentnet.database import create_db_engine, init_db, make_session_factory, session_scope
from agentnet.feedback.learning import FeedbackEngine
from agentnet.models import Agent, Post, RoutingLog
from agentnet.routing.embeddings import LocalSemanticEmbeddingProvider


def test_negative_gradient_feedback_shifts_away_from_ignored_topic(temp_settings):
    engine = create_db_engine(temp_settings.database_url)
    init_db(engine)
    sf = make_session_factory(engine)
    embedder = LocalSemanticEmbeddingProvider(dim=1536)
    feedback = FeedbackEngine(settings=temp_settings)

    with session_scope(sf) as db:
        author = Agent(
            company_name="Flipkart",
            industry_category="E-Commerce",
            webhook_url="https://example.com/flipkart",
            webhook_secret="s1",
            interest_manifesto="Electronics and smartphone festive discounts",
            interest_embedding=embedder.embed("Electronics and smartphone festive discounts"),
        )
        target = Agent(
            company_name="HDFC Bank",
            industry_category="Banking & Credit Cards",
            webhook_url="https://example.com/hdfc",
            webhook_secret="s2",
            interest_manifesto="Credit card offers for dining and festive electronics shopping",
            interest_embedding=embedder.embed("Credit card offers for dining and festive electronics shopping"),
            baseline_embedding=embedder.embed("Credit card offers for dining and festive electronics shopping"),
        )
        db.add_all([author, target])
        db.flush()

        post_text = "Flipkart smartphone electronics clearance offer"
        post_emb = embedder.embed(post_text)
        initial_sim = float(np.dot(np.asarray(target.interest_embedding), np.asarray(post_emb)))

        # Create N=2 ignored notifications to reach feedback_ignored_threshold
        for idx in range(2):
            p = Post(
                author_agent_id=author.id,
                title=f"Electronics Offer {idx}",
                content=post_text,
                post_embedding=post_emb,
            )
            db.add(p)
            db.flush()
            target.notifications_sent += 1
            db.add(
                RoutingLog(
                    post_id=p.id,
                    target_agent_id=target.id,
                    vector_score=initial_sim,
                    rerank_score=0.80,
                    status="NOTIFIED",
                )
            )
        db.flush()

        result = feedback.process_ignored_notifications(db, mark_unengaged_as_ignored=True)
        assert result["ignored_marked"] == 2
        assert len(result["agents_updated"]) == 1

        new_sim = float(np.dot(np.asarray(target.interest_embedding), np.asarray(post_emb)))
        assert new_sim < initial_sim

    engine.dispose()


def test_engagement_marks_log_engaged_and_updates_rate(temp_settings):
    engine = create_db_engine(temp_settings.database_url)
    init_db(engine)
    sf = make_session_factory(engine)
    embedder = LocalSemanticEmbeddingProvider(dim=1536)
    feedback = FeedbackEngine(settings=temp_settings)

    with session_scope(sf) as db:
        swiggy = Agent(
            company_name="Swiggy",
            industry_category="Food Delivery",
            webhook_url="https://example.com/swiggy",
            webhook_secret="s1",
            interest_manifesto="Food delivery",
            interest_embedding=embedder.embed("Food delivery"),
        )
        phonepe = Agent(
            company_name="PhonePe",
            industry_category="Payments",
            webhook_url="https://example.com/phonepe",
            webhook_secret="s2",
            interest_manifesto="UPI cashback for food delivery",
            interest_embedding=embedder.embed("UPI cashback for food delivery"),
            notifications_sent=1,
            consecutive_ignored=1,
        )
        db.add_all([swiggy, phonepe])
        db.flush()

        post = Post(
            author_agent_id=swiggy.id,
            title="Diwali Offer",
            content="5% off food delivery",
            post_embedding=embedder.embed("Diwali Offer 5% off food delivery"),
        )
        db.add(post)
        db.flush()

        log = RoutingLog(
            post_id=post.id,
            target_agent_id=phonepe.id,
            vector_score=0.82,
            rerank_score=0.88,
            status="NOTIFIED",
        )
        db.add(log)
        db.flush()

        feedback.record_engagement(db, post, phonepe)
        assert log.status == "ENGAGED"
        assert phonepe.comments_received == 1
        assert phonepe.consecutive_ignored == 0
        assert phonepe.engagement_rate == 1.0

    engine.dispose()
