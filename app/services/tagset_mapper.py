"""
RAG-based Tagset-to-Taxonomy Mapper (DoorDash approach).

This module implements the core mapping strategy described in DoorDash's blog:
1. Embed everything: Create embeddings for tagsets and taxonomy nodes
2. K-NN narrowing: Find top-K (~200) candidates via cosine similarity
3. Constrained LLM mapping: Use prompt engineering with few-shot examples,
   explicit rubrics, and strict I/O formats to map tagsets to taxonomies

This drastically reduces context size and prevents hallucinations.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

from app.core.llm_client import complete_json
from app.data.taxonomy import GROCERY_TAXONOMY, get_taxonomy_flat
from app.models.tagsets import (
    TagSet,
    TagSetScore,
    TagsetTaxonomyMapping,
    TaxonomyCandidate,
    UserTaggedOrderHistory,
    UserTaxonomyRecommendations,
)
from app.services.vector_store import embed_single, embed_texts

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# STEP 1: Embed Everything
# ══════════════════════════════════════════════════════════════════════


def _build_taxonomy_embedding_text(dept: str, cat: str, subcat: str) -> str:
    """Build rich text for taxonomy node embedding."""
    # Get sample products from this subcategory
    products = GROCERY_TAXONOMY[dept][cat][subcat]
    sample_products = ", ".join(products[:5])
    
    return (
        f"Grocery category: {subcat} in {cat} department ({dept}). "
        f"Contains products like: {sample_products}. "
        f"Taxonomy path: {dept} > {cat} > {subcat}"
    )


def _build_tagset_embedding_text(tagset: TagSet) -> str:
    """Build rich text for tagset embedding."""
    parts = []
    
    if tagset.dish_tag:
        parts.append(f"dish type: {tagset.dish_tag}")
    if tagset.cuisine_tag:
        parts.append(f"cuisine: {tagset.cuisine_tag}")
    if tagset.dietary_tag:
        parts.append(f"dietary preference: {tagset.dietary_tag}")
    
    if not parts:
        return "general food preference"
    
    return "Restaurant order preference - " + ", ".join(parts)


class TagsetTaxonomyEmbeddings:
    """In-memory store for tagset and taxonomy embeddings."""
    
    def __init__(self):
        self.taxonomy_embeddings: dict[str, tuple[list[float], dict]] = {}
        self.tagset_embeddings: dict[str, list[float]] = {}
        self._initialized = False
    
    def initialize_taxonomy_embeddings(self):
        """One-time: Embed all taxonomy subcategories."""
        if self._initialized:
            logger.info("Taxonomy embeddings already initialized.")
            return
        
        logger.info("Embedding all taxonomy subcategories for RAG...")
        flat_taxonomy = get_taxonomy_flat()
        
        # Group by subcategory (some may appear in multiple places)
        taxonomy_nodes = {}
        for item in flat_taxonomy:
            key = f"{item['department']}|{item['category']}|{item['subcategory']}"
            if key not in taxonomy_nodes:
                taxonomy_nodes[key] = item
        
        logger.info(f"Found {len(taxonomy_nodes)} unique taxonomy nodes to embed.")
        
        # Batch embed
        texts = []
        keys = []
        metadata = []
        
        for key, node in taxonomy_nodes.items():
            text = _build_taxonomy_embedding_text(
                node['department'],
                node['category'],
                node['subcategory']
            )
            texts.append(text)
            keys.append(key)
            metadata.append(node)
        
        # Embed in batches
        embeddings = embed_texts(texts)
        
        for key, emb, meta in zip(keys, embeddings, metadata):
            self.taxonomy_embeddings[key] = (emb, meta)
        
        self._initialized = True
        logger.info(f"✓ Embedded {len(self.taxonomy_embeddings)} taxonomy nodes.")
    
    def embed_tagset(self, tagset: TagSet) -> list[float]:
        """Embed a tagset (cached)."""
        key = str(tagset.to_tuple())
        
        if key not in self.tagset_embeddings:
            text = _build_tagset_embedding_text(tagset)
            self.tagset_embeddings[key] = embed_single(text)
        
        return self.tagset_embeddings[key]
    
    def find_top_k_candidates(
        self,
        tagset: TagSet,
        k: int = 200
    ) -> list[TaxonomyCandidate]:
        """K-NN search: Find top K taxonomy candidates by cosine similarity."""
        if not self._initialized:
            self.initialize_taxonomy_embeddings()
        
        tagset_emb = self.embed_tagset(tagset)
        
        # Compute cosine similarity with all taxonomy embeddings
        similarities = []
        for key, (tax_emb, metadata) in self.taxonomy_embeddings.items():
            # Cosine similarity
            dot_product = sum(a * b for a, b in zip(tagset_emb, tax_emb))
            norm_a = math.sqrt(sum(a * a for a in tagset_emb))
            norm_b = math.sqrt(sum(b * b for b in tax_emb))
            
            if norm_a > 0 and norm_b > 0:
                similarity = dot_product / (norm_a * norm_b)
            else:
                similarity = 0.0
            
            similarities.append((key, similarity, metadata))
        
        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Take top K
        candidates = []
        for key, sim, metadata in similarities[:k]:
            candidates.append(
                TaxonomyCandidate(
                    department=metadata['department'],
                    category=metadata['category'],
                    subcategory=metadata['subcategory'],
                    similarity_score=round(sim, 4),
                    embedding_id=key
                )
            )
        
        return candidates


# Global singleton
_embeddings_store = TagsetTaxonomyEmbeddings()


# ══════════════════════════════════════════════════════════════════════
# STEP 2: Constrained LLM Mapping with Prompt Engineering
# ══════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """\
You are a cross-vertical recommendation mapping specialist.

Your task: Given a TAGSET (dish/cuisine/dietary preference from restaurant orders)
and a list of TOP CANDIDATE grocery taxonomies, select the most relevant taxonomies
and assign relevance scores.

RUBRIC for Relevance Scores (1-5):
5 = Perfect match - user would definitely buy this to recreate the restaurant dish
4 = Strong match - highly relevant ingredient or cooking supply
3 = Moderate match - related but not essential
2 = Weak match - tangentially related
1 = Poor match - barely relevant

RULES:
1. Only select taxonomies with scores >= 3
2. Respect dietary restrictions (vegetarian → no meat products)
3. Focus on ingredients/products needed to cook similar food at home
4. Return EXACTLY the JSON format specified
5. Consider cultural/regional authenticity
"""

_FEW_SHOT_EXAMPLES = """
EXAMPLE 1:
Tagset: {"dish_tag": "Yellowtail Scallion Roll", "cuisine_tag": null, "dietary_tag": null}
Top candidates: ["Seafood Sides", "Prepared Fish", "Sushi Rice", "Soy Sauce", "Wasabi", "Nori"]
Output: {
  "selected_taxonomies": ["Sushi Rice", "Soy Sauce", "Prepared Fish", "Seafood Sides"],
  "relevance_scores": [5, 4, 4, 3]
}

EXAMPLE 2:
Tagset: {"dish_tag": "Sesame Chicken", "cuisine_tag": "Chinese", "dietary_tag": null}
Top candidates: ["Fresh Rice", "Frozen Chicken Dinners", "Sesame Oil", "Soy Sauce", "Rice Vinegar"]
Output: {
  "selected_taxonomies": ["Sesame Oil", "Soy Sauce", "Fresh Rice", "Frozen Chicken Dinners"],
  "relevance_scores": [5, 4, 3, 3]
}

EXAMPLE 3:
Tagset: {"dish_tag": "Mixed Green Salad", "cuisine_tag": "Mediterranean", "dietary_tag": "Vegetarian"}
Top candidates: ["Leafy Greens", "Feta", "Olive Oil", "Pita Bread", "Hummus", "Chicken Breast"]
Output: {
  "selected_taxonomies": ["Leafy Greens", "Feta", "Olive Oil", "Hummus", "Pita Bread"],
  "relevance_scores": [5, 4, 4, 3, 3]
}
Note: Excluded "Chicken Breast" due to vegetarian dietary tag.
"""

_USER_PROMPT_TEMPLATE = """\
Map the following tagset to relevant grocery taxonomies from the candidate list.

## Tagset
{tagset_json}

## Top {k} Candidate Taxonomies (from vector similarity search)
{candidates_json}

## Required Output Format
Return a JSON object with:
{{
  "selected_taxonomies": ["list of subcategory names, ranked by relevance"],
  "relevance_scores": [5, 4, 4, 3, ...]
}}

Rules:
- Only include taxonomies with scores >= 3
- Maximum 10 taxonomies
- Scores must be integers 1-5
- Respect dietary restrictions in the tagset

{few_shot}

Now map the tagset above. Return ONLY valid JSON.
"""


def map_tagset_to_taxonomy(
    tagset: TagSet,
    top_k: int = 200,
    max_results: int = 10,
    use_few_shot: bool = True
) -> TagsetTaxonomyMapping:
    """Map a single tagset to grocery taxonomies using RAG + LLM.
    
    Steps:
    1. Embed the tagset
    2. Find top-K taxonomy candidates via K-NN
    3. Send tagset + candidates to LLM for scoring
    4. Return mapping with relevance scores
    """
    logger.info(f"Mapping tagset: {tagset.to_string()}")
    
    # Step 1 & 2: K-NN search
    candidates = _embeddings_store.find_top_k_candidates(tagset, k=top_k)
    logger.info(f"  Found {len(candidates)} candidates, top similarity: {candidates[0].similarity_score:.3f}")
    
    # Prepare LLM input
    tagset_json = json.dumps({
        "dish_tag": tagset.dish_tag,
        "cuisine_tag": tagset.cuisine_tag,
        "dietary_tag": tagset.dietary_tag
    }, indent=2)
    
    # Format candidates as structured list
    candidates_list = []
    for c in candidates[:top_k]:  # Limit to top_k
        candidates_list.append({
            "subcategory": c.subcategory,
            "category": c.category,
            "department": c.department,
            "similarity": c.similarity_score
        })
    
    candidates_json = json.dumps(candidates_list[:50], indent=2)  # Show top 50 to LLM
    
    few_shot = _FEW_SHOT_EXAMPLES if use_few_shot else ""
    
    prompt = _USER_PROMPT_TEMPLATE.format(
        tagset_json=tagset_json,
        k=min(50, top_k),
        candidates_json=candidates_json,
        few_shot=few_shot
    )
    
    # Step 3: LLM mapping
    try:
        raw: dict[str, Any] = complete_json(
            prompt,
            system_prompt=_SYSTEM_PROMPT,
            max_tokens=1500
        )
        
        selected = raw.get("selected_taxonomies", [])[:max_results]
        scores = raw.get("relevance_scores", [])[:len(selected)]
        
        # Ensure scores are valid
        scores = [int(s) for s in scores if isinstance(s, (int, float)) and 1 <= s <= 5]
        if len(scores) < len(selected):
            scores.extend([3] * (len(selected) - len(scores)))
        
        logger.info(f"  ✓ Mapped to {len(selected)} taxonomies, scores: {scores}")
        
        return TagsetTaxonomyMapping(
            tagset=tagset,
            candidates=candidates,
            selected_taxonomies=selected,
            relevance_scores=scores
        )
    
    except Exception as e:
        logger.error(f"  ✗ Failed to map tagset: {e}")
        # Return empty mapping
        return TagsetTaxonomyMapping(
            tagset=tagset,
            candidates=candidates,
            selected_taxonomies=[],
            relevance_scores=[]
        )


# ══════════════════════════════════════════════════════════════════════
# STEP 3: Scoring with Recency & Frequency
# ══════════════════════════════════════════════════════════════════════


def compute_tagset_scores(
    user_history: UserTaggedOrderHistory,
    half_life_days: int = 30,
    alpha: float = 0.5,
    use_product: bool = True
) -> list[TagSetScore]:
    """Score tagsets from user history using recency and frequency.
    
    Parameters
    ----------
    user_history : UserTaggedOrderHistory
        User's tagged order history
    half_life_days : int
        Half-life for exponential decay (default 30 days)
    alpha : float
        Weight for frequency in weighted sum (ignored if use_product=True)
    use_product : bool
        If True, use s = f * r, else s = alpha*f + (1-alpha)*r
    
    Returns
    -------
    list[TagSetScore]
        Scored tagsets, sorted by combined_score descending
    """
    tagsets_with_recency = user_history.get_tagsets()
    
    # Count frequencies and track most recent occurrence
    tagset_counts: Counter = Counter()
    tagset_most_recent: dict[TagSet, int] = {}
    
    for tagset, days_ago in tagsets_with_recency:
        tagset_counts[tagset] += 1
        if tagset not in tagset_most_recent:
            tagset_most_recent[tagset] = days_ago
        else:
            tagset_most_recent[tagset] = min(tagset_most_recent[tagset], days_ago)
    
    # Compute scores
    lambda_param = math.log(2) / half_life_days
    scored_tagsets = []
    
    for tagset, count in tagset_counts.items():
        days_ago = tagset_most_recent[tagset]
        
        # Recency score: r = e^(-λ * d_recent)
        recency_score = math.exp(-lambda_param * days_ago)
        
        # Frequency score: f = count / (1 + count)
        frequency_score = count / (1 + count)
        
        # Combined score
        if use_product:
            combined_score = frequency_score * recency_score
        else:
            combined_score = alpha * frequency_score + (1 - alpha) * recency_score
        
        scored_tagsets.append(
            TagSetScore(
                tagset=tagset,
                frequency_score=round(frequency_score, 4),
                recency_score=round(recency_score, 4),
                combined_score=round(combined_score, 4),
                count=count,
                most_recent_days_ago=days_ago
            )
        )
    
    # Sort by combined score descending
    scored_tagsets.sort(key=lambda x: x.combined_score, reverse=True)
    
    return scored_tagsets


# ══════════════════════════════════════════════════════════════════════
# STEP 4: Final Scoring & Recommendations
# ══════════════════════════════════════════════════════════════════════


def generate_user_recommendations(
    user_history: UserTaggedOrderHistory,
    tagset_mappings: dict[str, TagsetTaxonomyMapping],
    top_k_tagsets: int = 10,
    top_n_taxonomies: int = 25,
    half_life_days: int = 30
) -> UserTaxonomyRecommendations:
    """Generate final taxonomy recommendations for a user.
    
    Algorithm:
    1. Score all user's tagsets by recency + frequency
    2. Take top-K tagsets
    3. For each tagset, get mapped taxonomies with LLM relevance scores
    4. Compute taxonomy score = tagset_score * llm_relevance_score
    5. Aggregate across all tagsets (keep max score per taxonomy)
    6. Return top-N taxonomies
    """
    logger.info(f"Generating recommendations for {user_history.user_id}")
    
    # Step 1: Score tagsets
    scored_tagsets = compute_tagset_scores(
        user_history,
        half_life_days=half_life_days
    )
    
    logger.info(f"  Computed {len(scored_tagsets)} scored tagsets")
    
    # Step 2: Take top K
    top_tagsets = scored_tagsets[:top_k_tagsets]
    
    # Step 3 & 4: Aggregate taxonomy scores
    taxonomy_scores: dict[str, float] = {}
    
    for tagset_score in top_tagsets:
        tagset_key = str(tagset_score.tagset.to_tuple())
        
        if tagset_key not in tagset_mappings:
            logger.warning(f"  No mapping found for tagset: {tagset_key}")
            continue
        
        mapping = tagset_mappings[tagset_key]
        
        for taxonomy, llm_score in zip(
            mapping.selected_taxonomies,
            mapping.relevance_scores
        ):
            # Compute score = tagset_combined_score * llm_relevance_score
            score = tagset_score.combined_score * llm_score
            
            # Keep maximum score if taxonomy appears in multiple tagsets
            if taxonomy not in taxonomy_scores:
                taxonomy_scores[taxonomy] = score
            else:
                taxonomy_scores[taxonomy] = max(taxonomy_scores[taxonomy], score)
    
    # Step 5: Sort and take top N
    sorted_taxonomies = sorted(
        taxonomy_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n_taxonomies]
    
    recommended_taxonomies = [tax for tax, score in sorted_taxonomies]
    
    logger.info(f"  ✓ Generated {len(recommended_taxonomies)} taxonomy recommendations")
    
    return UserTaxonomyRecommendations(
        user_id=user_history.user_id,
        user_name=user_history.user_name,
        top_tagsets=top_tagsets,
        recommended_taxonomies=recommended_taxonomies,
        taxonomy_scores=dict(sorted_taxonomies)
    )


# ══════════════════════════════════════════════════════════════════════
# Batch Processing & Persistence
# ══════════════════════════════════════════════════════════════════════


def initialize_embeddings():
    """Initialize taxonomy embeddings (one-time setup)."""
    _embeddings_store.initialize_taxonomy_embeddings()


def map_all_tagsets(
    user_histories: list[UserTaggedOrderHistory],
    top_k: int = 200
) -> dict[str, TagsetTaxonomyMapping]:
    """Map all unique tagsets from user histories to taxonomies.
    
    This creates reusable mappings that can be applied to any user.
    """
    logger.info("Collecting all unique tagsets...")
    
    # Collect all unique tagsets
    all_tagsets: set[TagSet] = set()
    for history in user_histories:
        tagsets_with_recency = history.get_tagsets()
        for tagset, _ in tagsets_with_recency:
            all_tagsets.add(tagset)
    
    logger.info(f"Found {len(all_tagsets)} unique tagsets to map")
    
    # Initialize embeddings
    initialize_embeddings()
    
    # Map each tagset
    mappings: dict[str, TagsetTaxonomyMapping] = {}
    for i, tagset in enumerate(all_tagsets, 1):
        logger.info(f"Mapping tagset {i}/{len(all_tagsets)}")
        mapping = map_tagset_to_taxonomy(tagset, top_k=top_k)
        mappings[str(tagset.to_tuple())] = mapping
    
    logger.info(f"✓ Completed mapping of {len(mappings)} tagsets")
    return mappings


def save_tagset_mappings(
    mappings: dict[str, TagsetTaxonomyMapping],
    path: str | Path = "tagset_mappings.json"
):
    """Save tagset mappings to JSON."""
    data = {}
    for key, mapping in mappings.items():
        data[key] = {
            "tagset": mapping.tagset.model_dump(),
            "selected_taxonomies": mapping.selected_taxonomies,
            "relevance_scores": mapping.relevance_scores,
            "top_candidates": [
                c.model_dump() for c in mapping.candidates[:10]
            ]  # Save top 10 for inspection
        }
    
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved {len(mappings)} tagset mappings → {path}")


def load_tagset_mappings(
    path: str | Path = "tagset_mappings.json"
) -> dict[str, TagsetTaxonomyMapping]:
    """Load tagset mappings from JSON."""
    with open(path) as f:
        data = json.load(f)
    
    mappings = {}
    for key, item in data.items():
        mapping = TagsetTaxonomyMapping(
            tagset=TagSet(**item["tagset"]),
            candidates=[],  # Don't reload all candidates
            selected_taxonomies=item["selected_taxonomies"],
            relevance_scores=item["relevance_scores"]
        )
        mappings[key] = mapping
    
    logger.info(f"Loaded {len(mappings)} tagset mappings from {path}")
    return mappings


def save_user_recommendations(
    recommendations: list[UserTaxonomyRecommendations],
    path: str | Path = "tagset_recommendations.json"
):
    """Save user recommendations to JSON."""
    data = {}
    for rec in recommendations:
        data[rec.user_id] = {
            "user_name": rec.user_name,
            "top_tagsets": [
                {
                    "tagset": ts.tagset.to_string(),
                    "frequency_score": ts.frequency_score,
                    "recency_score": ts.recency_score,
                    "combined_score": ts.combined_score,
                    "count": ts.count
                }
                for ts in rec.top_tagsets
            ],
            "recommended_taxonomies": rec.recommended_taxonomies,
            "taxonomy_scores": rec.taxonomy_scores
        }
    
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved recommendations for {len(recommendations)} users → {path}")
