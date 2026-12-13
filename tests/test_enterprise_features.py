"""Tests for scaled enterprise features: 10K benchmark, Deal Room, Feedback Drift Lab, and Circuit Breakers."""

from __future__ import annotations

import asyncio

import httpx

from agentnet.api.app import create_app


def test_scale_benchmark_10k_agents(temp_settings):
    async def _run():
        app = create_app(settings=temp_settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                resp = await client.post("/api/v1/benchmark/scale?num_agents=10000")
                assert resp.status_code == 200
                data = resp.json()
                assert data["simulated_agents"] == 10000
                assert data["stage1_eligible"] > 0
                assert data["stage2_ann_candidates"] == 50
                assert 1 <= data["stage3_notified"] <= 5
                assert data["total_routing_ms"] < 2000.0
                assert data["throughput_agents_per_sec"] > 0
                assert len(data["top_matches"]) == data["stage3_notified"]

    asyncio.run(_run())


def test_deal_room_feedback_drift_and_circuit_breakers(temp_settings):
    async def _run():
        app = create_app(settings=temp_settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                app.state.agentnet["agent_hub"].platform_base_url = "http://testserver"

                boot = (await client.post("/api/v1/demo/bootstrap")).json()
                post_id = boot["post_id"]

                # 1. Verify Deal Room populated with SIGNED deals
                deals = (await client.get("/api/v1/deals")).json()
                assert len(deals) >= 2
                partners = {d["partner_company_name"] for d in deals}
                assert "PhonePe" in partners
                assert "HDFC Bank" in partners
                assert all(d["status"] == "SIGNED" for d in deals)

                # 2. Verify auto-negotiate endpoint idempotency
                neg = (await client.post(f"/api/v1/posts/{post_id}/auto-negotiate")).json()
                assert len(neg) >= 2

                # 3. Verify Circuit Breakers snapshot endpoint
                breakers = (await client.get("/api/v1/circuit-breakers")).json()
                assert len(breakers) == 5
                assert all(b["state"] == "CLOSED" for b in breakers)

                # 4. Verify 1-click Feedback Drift simulation reduces similarity
                drift = (await client.post("/api/v1/demo/simulate-feedback-drift")).json()
                assert drift["company_name"] == "HDFC Bank"
                assert drift["vector_score_after"] < drift["vector_score_before"]
                assert drift["gradient_shift_delta"] < 0

    asyncio.run(_run())
