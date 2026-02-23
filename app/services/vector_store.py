"""
Vector Store — Pinecone-backed product embedding index.

Embeds every grocery product from the taxonomy into Pinecone so that
at query time we can do semantic similarity search between a user's
preference profile and the product catalogue.

Each product vector carries rich metadata (department, category,
subcategory, product name, and a descriptive text) so the retrieval
results are immediately usable without a second lookup.

Usage:
    python main.py index      # one-time: embed & upsert all products
"""

from __future__ import annotations

import logging
import time
import unicodedata
from typing import Any

from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec

from app.core.config import settings
from app.data.taxonomy import GROCERY_TAXONOMY

logger = logging.getLogger(__name__)

# ── Singleton clients ────────────────────────────────────────────────

_pc: Pinecone | None = None
_index: Any = None
_embed_client: OpenAI | None = None


def _get_pinecone() -> Pinecone:
    """Lazy-init Pinecone client."""
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return _pc


def _get_index():
    """Lazy-init the Pinecone index handle."""
    global _index
    if _index is None:
        pc = _get_pinecone()
        _index = pc.Index(settings.PINECONE_INDEX_NAME)
    return _index


def _get_embed_client() -> OpenAI:
    """Lazy-init the OpenAI client used only for embeddings."""
    global _embed_client
    if _embed_client is None:
        _embed_client = OpenAI(
            api_key=settings.FIREWORKS_API_KEY,
            base_url=settings.FIREWORKS_BASE_URL,
        )
    return _embed_client


# ── Embedding helper ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a batch of texts via Fireworks/OpenAI API.

    Uses the embedding model configured in settings (default:
    text-embedding-3-small served through Fireworks).
    """
    client = _get_embed_client()
    response = client.embeddings.create(
        model=settings.EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def embed_single(text: str) -> list[float]:
    """Embed a single text string."""
    return embed_texts([text])[0]


# ── Product text builder ─────────────────────────────────────────────

def _build_product_text(
    department: str,
    category: str,
    subcategory: str,
    product: str,
) -> str:
    """Build a rich descriptive string for a product.

    This text is what gets embedded — it captures the full taxonomy
    context so that semantic search can match against user preference
    descriptions like "loves spicy Thai food" → Sriracha, Curry Paste, etc.
    """
    return (
        f"{product}. "
        f"A {subcategory.lower()} product in the {category.lower()} section "
        f"of the {department.lower()} department. "
        f"Grocery category: {department} > {category} > {subcategory}."
    )


def _build_all_product_records() -> list[dict]:
    """Flatten the taxonomy into embeddable records with metadata."""
    records: list[dict] = []
    for dept, categories in GROCERY_TAXONOMY.items():
        for category, subcategories in categories.items():
            for subcategory, products in subcategories.items():
                for product in products:
                    # Pinecone requires ASCII-only vector IDs, so
                    # transliterate unicode chars (e.g. ñ → n, é → e)
                    raw_id = (
                        f"{dept}|{category}|{subcategory}|{product}"
                        .lower()
                        .replace(" ", "_")
                        .replace("&", "and")
                    )
                    record_id = (
                        unicodedata.normalize("NFKD", raw_id)
                        .encode("ascii", "ignore")
                        .decode("ascii")
                    )
                    records.append({
                        "id": record_id,
                        "text": _build_product_text(dept, category, subcategory, product),
                        "metadata": {
                            "department": dept,
                            "category": category,
                            "subcategory": subcategory,
                            "product_name": product,
                            "full_path": f"{dept} > {category} > {subcategory} > {product}",
                        },
                    })
    return records


# ── Index creation & population ──────────────────────────────────────

def create_index_if_needed() -> None:
    """Create the Pinecone serverless index if it doesn't already exist."""
    pc = _get_pinecone()
    existing = [idx.name for idx in pc.list_indexes()]

    if settings.PINECONE_INDEX_NAME in existing:
        logger.info(
            "Index '%s' already exists — skipping creation.",
            settings.PINECONE_INDEX_NAME,
        )
        return

    logger.info(
        "Creating Pinecone index '%s' (dim=%d, metric=cosine) …",
        settings.PINECONE_INDEX_NAME,
        settings.EMBEDDING_DIMENSION,
    )
    pc.create_index(
        name=settings.PINECONE_INDEX_NAME,
        dimension=settings.EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

    # Wait for index to be ready
    while not pc.describe_index(settings.PINECONE_INDEX_NAME).status["ready"]:
        logger.info("  Waiting for index to be ready …")
        time.sleep(2)

    logger.info("  ✓ Index ready.")


def populate_index() -> int:
    """Embed all grocery products and upsert them into Pinecone.

    Returns the number of vectors upserted.
    """
    records = _build_all_product_records()
    logger.info("Built %d product records from taxonomy.", len(records))

    # Embed in batches of 50
    BATCH_SIZE = 50
    index = _get_index()
    total_upserted = 0

    for i in range(0, len(records), BATCH_SIZE):
        batch = records[i : i + BATCH_SIZE]
        texts = [r["text"] for r in batch]

        logger.info(
            "  Embedding batch %d–%d of %d …",
            i + 1,
            min(i + BATCH_SIZE, len(records)),
            len(records),
        )
        embeddings = embed_texts(texts)

        # Build Pinecone upsert vectors
        vectors = [
            {
                "id": rec["id"],
                "values": emb,
                "metadata": rec["metadata"],
            }
            for rec, emb in zip(batch, embeddings)
        ]

        index.upsert(vectors=vectors)
        total_upserted += len(vectors)

    logger.info("✓ Upserted %d product vectors into Pinecone.", total_upserted)
    return total_upserted


def index_stats() -> dict:
    """Return basic stats about the Pinecone index."""
    index = _get_index()
    stats = index.describe_index_stats()
    return {
        "total_vectors": stats.total_vector_count,
        "dimension": stats.dimension,
        "index_name": settings.PINECONE_INDEX_NAME,
    }


# ── Similarity search ────────────────────────────────────────────────

def search_similar_products(
    query_text: str,
    top_k: int | None = None,
    filter_dict: dict | None = None,
) -> list[dict]:
    """Semantic search against the product index.

    Parameters
    ----------
    query_text : str
        Natural-language description of what we're looking for
        (e.g. a user preference summary).
    top_k : int, optional
        Number of results to return (defaults to settings.RAG_TOP_K).
    filter_dict : dict, optional
        Pinecone metadata filter (e.g. {"department": "Produce"}).

    Returns
    -------
    list[dict]
        Ranked list of products with scores and metadata.
    """
    k = top_k or settings.RAG_TOP_K
    query_embedding = embed_single(query_text)
    index = _get_index()

    kwargs: dict[str, Any] = {
        "vector": query_embedding,
        "top_k": k,
        "include_metadata": True,
    }
    if filter_dict:
        kwargs["filter"] = filter_dict

    results = index.query(**kwargs)

    return [
        {
            "product_name": match.metadata.get("product_name", ""),
            "department": match.metadata.get("department", ""),
            "category": match.metadata.get("category", ""),
            "subcategory": match.metadata.get("subcategory", ""),
            "full_path": match.metadata.get("full_path", ""),
            "similarity_score": round(match.score, 4),
        }
        for match in results.matches
    ]
