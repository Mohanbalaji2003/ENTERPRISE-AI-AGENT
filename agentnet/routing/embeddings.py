"""Embedding providers for Stage 2 Dense Vector ANN Retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

from agentnet.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Semantic concept clusters spanning B2B partnership verticals & promotion intents.
# Each cluster maps to a dedicated latent axis in the 1536-dim vector space.
CONCEPT_CLUSTERS: dict[str, set[str]] = {
    "food_delivery": {
        "swiggy", "zomato", "food", "delivery", "restaurant", "dining", "meal",
        "groceries", "instamart", "blinkit", "order", "orders", "lunch", "dinner", "snack",
    },
    "payments_upi": {
        "upi", "phonepe", "paytm", "gpay", "payment", "payments", "checkout",
        "wallet", "merchant", "gateway", "transaction", "scan", "qr", "fintech", "pay",
    },
    "banking_cards": {
        "bank", "hdfc", "icici", "sbi", "axis", "credit", "debit", "card", "cards",
        "emi", "loan", "rewards", "banking", "finance", "instant",
    },
    "ecommerce_retail": {
        "ecommerce", "e-commerce", "flipkart", "amazon", "shopping", "retail",
        "marketplace", "cart", "product", "electronics", "fashion", "apparel", "store",
    },
    "festive_promotions": {
        "diwali", "festive", "festival", "holi", "navratri", "christmas", "newyear",
        "offer", "offers", "discount", "discounts", "deal", "deals", "promo",
        "promotion", "promotions", "coupon", "sale", "flat", "off", "cashback",
    },
    "partnership_comarketing": {
        "partnership", "partnerships", "partner", "co-branded", "cobranded", "joint",
        "campaign", "alliance", "collaboration", "reward", "rewards", "loyalty", "opportunity",
    },
    "automotive_mobility": {
        "auto", "bajaj", "automotive", "motorcycle", "bike", "scooter", "two-wheeler",
        "wheeler", "vehicle", "vehicles", "ev", "dealership", "spare", "parts",
        "manufacturing", "chassis", "engine", "tyre", "fleet", "service",
    },
    "travel_hospitality": {
        "travel", "flight", "flights", "hotel", "hotels", "airline", "booking",
        "makemytrip", "indigo", "vacation", "trip", "cab", "airport", "lounge",
    },
    "logistics_supplychain": {
        "logistics", "freight", "warehouse", "warehousing", "shipping", "courier",
        "supply", "chain", "fulfillment", "delhivery", "dispatch", "cargo",
    },
    "cloud_saas": {
        "cloud", "saas", "api", "software", "enterprise", "analytics", "crm",
        "erp", "infrastructure", "ai", "automation", "developer",
    },
    "telecom_media": {
        "telecom", "mobile", "5g", "broadband", "ott", "streaming", "jio", "airtel",
        "subscription", "recharge", "data",
    },
    "healthcare_pharma": {
        "health", "healthcare", "pharmacy", "medicine", "diagnostic", "hospital",
        "clinic", "wellness", "insurance",
    },
}

# Cross-concept synergy bridges so B2B partnerships match across adjacent verticals
# (e.g., food delivery festive offer resonates with UPI & credit card cashback partners).
SYNERGY_BRIDGES: dict[str, list[tuple[str, float]]] = {
    "food_delivery": [("payments_upi", 0.55), ("banking_cards", 0.50), ("festive_promotions", 0.35)],
    "ecommerce_retail": [("payments_upi", 0.55), ("banking_cards", 0.55), ("logistics_supplychain", 0.35)],
    "payments_upi": [("food_delivery", 0.50), ("ecommerce_retail", 0.50), ("festive_promotions", 0.45)],
    "banking_cards": [("food_delivery", 0.45), ("ecommerce_retail", 0.50), ("travel_hospitality", 0.40)],
    "festive_promotions": [("payments_upi", 0.45), ("banking_cards", 0.40), ("partnership_comarketing", 0.45)],
    "travel_hospitality": [("banking_cards", 0.45), ("payments_upi", 0.35)],
    "automotive_mobility": [("logistics_supplychain", 0.25)],
}


class EmbeddingProvider(Protocol):
    """Protocol for dense text embedding providers."""

    dim: int

    def embed(self, text: str) -> list[float]:
        """Generate a normalized dense embedding vector for the input text."""
        ...


class LocalSemanticEmbeddingProvider:
    """Zero-dependency 1536-dim semantic concept + subword/ngram dense embedder."""

    def __init__(self, dim: int = 1536) -> None:
        self.dim = dim
        self._concept_names = list(CONCEPT_CLUSTERS.keys())
        self._concept_slot_count = 128  # Reserve dims [0..127] for semantic concept axes

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def _hash_bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        idx_raw = int.from_bytes(digest[:4], "big")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        bucket = self._concept_slot_count + (idx_raw % (self.dim - self._concept_slot_count))
        return bucket, sign

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = self._tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        token_set = set(tokens)

        # 1. Semantic Concept Axes (spread across multiple deterministic sub-axes per concept)
        concept_scores: dict[str, float] = {}
        for name in self._concept_names:
            keywords = CONCEPT_CLUSTERS[name]
            hits = sum(1 for tok in tokens if tok in keywords)
            if hits > 0:
                concept_scores[name] = math.log1p(hits) * 2.2

        # Apply B2B partnership synergy bridges
        bridged_scores = dict(concept_scores)
        for src_concept, base_score in concept_scores.items():
            for tgt_concept, weight in SYNERGY_BRIDGES.get(src_concept, []):
                bridged_scores[tgt_concept] = bridged_scores.get(tgt_concept, 0.0) + base_score * weight

        for idx, name in enumerate(self._concept_names):
            score = bridged_scores.get(name, 0.0)
            if score > 0:
                # Occupy 4 slots per concept for rich cosine separation
                base_slot = (idx * 4) % self._concept_slot_count
                for offset in range(4):
                    vec[(base_slot + offset) % self._concept_slot_count] += score

        # 2. Word Unigrams + Bigrams + Character 4-grams in remaining dimensions
        for tok in token_set:
            bucket, sign = self._hash_bucket(f"w:{tok}")
            vec[bucket] += sign * 0.85
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    ngram = tok[i : i + 4]
                    nbucket, nsign = self._hash_bucket(f"c:{ngram}")
                    vec[nbucket] += nsign * 0.25

        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i + 1]}"
            bucket, sign = self._hash_bucket(f"b:{bigram}")
            vec[bucket] += sign * 0.6

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()


class OpenAIEmbeddingProvider:
    """OpenAI text-embedding-3-small provider."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        resp = self._client.embeddings.create(model=self._model, input=text, dimensions=self.dim)
        vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


class GeminiEmbeddingProvider:
    """Google Gemini embedding provider via google-genai SDK."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", dim: int = 1536) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self._model = model
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        resp = self._client.models.embed_content(
            model=self._model,
            contents=text,
            config=self._types.EmbedContentConfig(output_dimensionality=self.dim),
        )
        vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured embedding provider with safe fallback to local semantic embedder."""
    provider = settings.embedding_provider.lower().strip()
    if provider == "openai" and settings.openai_api_key:
        return OpenAIEmbeddingProvider(api_key=settings.openai_api_key, dim=settings.embedding_dim)
    if provider == "gemini" and settings.gemini_api_key:
        return GeminiEmbeddingProvider(api_key=settings.gemini_api_key, dim=settings.embedding_dim)
    return LocalSemanticEmbeddingProvider(dim=settings.embedding_dim)
