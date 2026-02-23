"""
Centralized application settings.

All configuration is loaded from environment variables (via .env)
with sensible defaults for local development.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Load .env from project root ─────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")


class Settings:
    """Immutable application settings read once at import time."""

    # ── LLM provider (Fireworks.ai) ──────────────────────────────────
    FIREWORKS_API_KEY: str = os.getenv("FIREWORKS_API_KEY", "")
    FIREWORKS_BASE_URL: str = "https://api.fireworks.ai/inference/v1"
    FIREWORKS_MODEL: str = os.getenv(
        "FIREWORKS_MODEL",
        "accounts/fireworks/models/deepseek-v3p1",
    )
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    # ── Synthetic data generation ────────────────────────────────────
    NUM_USERS: int = int(os.getenv("NUM_USERS", "20"))
    MIN_ORDERS_PER_USER: int = int(os.getenv("MIN_ORDERS_PER_USER", "5"))
    MAX_ORDERS_PER_USER: int = int(os.getenv("MAX_ORDERS_PER_USER", "25"))
    MIN_ITEMS_PER_ORDER: int = int(os.getenv("MIN_ITEMS_PER_ORDER", "1"))
    MAX_ITEMS_PER_ORDER: int = int(os.getenv("MAX_ITEMS_PER_ORDER", "5"))

    # ── Pinecone vector store ────────────────────────────────────────
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "llm-shopping-grocery")
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "nomic-ai/nomic-embed-text-v1.5",
    )
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "30"))

    # ── API server ───────────────────────────────────────────────────
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # ── Streamlit UI ─────────────────────────────────────────────────
    STREAMLIT_PORT: int = int(os.getenv("STREAMLIT_PORT", "8501"))


settings = Settings()
