"""
Infer Grocery Preferences from Restaurant Orders — Tagset-Based Recommendation Pipeline.

Implements the DoorDash cross-vertical recommendation approach using RAG + K-NN.

Usage:
    # DoorDash Tagset-based Approach:
    python main.py tagset-extract   # Extract tags from orders
    python main.py tagset-map       # Map tagsets → taxonomies (RAG + K-NN)
    python main.py tagset-recommend # Generate recommendations from tagsets
    python main.py tagset-evaluate  # Evaluate with LLM judge
    python main.py tagset-pipeline  # Run complete tagset pipeline (all steps)
    
    # Utilities:
    python main.py generate         # Generate synthetic restaurant order data
    python main.py index            # Index grocery products into Pinecone
"""

from __future__ import annotations

import json
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ── Phase 1: Synthetic data generation ───────────────────────────────

def cmd_generate() -> None:
    """Generate synthetic restaurant order data and print a summary."""
    from app.data.synthetic import generate_all_users, get_persona_label

    logger.info("Generating synthetic user data …")
    users = generate_all_users()

    print(f"\n{'=' * 60}")
    print(f"  Generated {len(users)} users")
    print(f"{'=' * 60}\n")

    for i, user in enumerate(users):
        total_items = sum(len(o.items) for o in user.orders)
        persona = get_persona_label(i)
        print(
            f"  {user.user_id}  {user.user_name:<22s}  "
            f"{len(user.orders):>2d} orders  {total_items:>3d} items  "
            f"[{persona}]"
        )

    print()


# ── Pinecone indexing ────────────────────────────────────────────────

def cmd_index() -> None:
    """Index all grocery products into Pinecone vector store.
    
    Creates embeddings for each product (name + department + category) and
    uploads them to Pinecone for semantic search.
    """
    from app.services.vector_store import index_all_products, index_stats

    logger.info("Indexing grocery products into Pinecone …")
    
    stats_before = index_stats()
    logger.info("Index stats before: %s", stats_before)
    
    # Index all products
    index_all_products()
    
    stats_after = index_stats()
    logger.info("Index stats after: %s", stats_after)

    print(f"\n{'=' * 60}")
    print(f"  ✓ Pinecone indexing complete")
    print(f"{'=' * 60}\n")
    print(f"  Index: {stats_after['index_name']}")
    print(f"  Dimension: {stats_after['dimension']}")
    print(f"  Total vectors: {stats_after['total_vector_count']}")
    print()


# ══════════════════════════════════════════════════════════════════════
# DOORDASHTAG SET APPROACH (Production-Grade RAG Pipeline)
# ══════════════════════════════════════════════════════════════════════

def cmd_tagset_extract() -> None:
    """Extract tags from restaurant orders (Step 1 of tagset pipeline).
    
    For each user:
    - Looks at orders from last 6 months
    - Sends ALL order items to LLM in one call
    - Extracts dish tags, dietary tags, cuisine tags
    - Saves tagged histories to tagged_order_histories.json
    """
    from app.data.synthetic import generate_all_users
    from app.services.tag_extractor import extract_tags_batch, save_tagged_histories
    
    logger.info("Tagset Pipeline Step 1 → Extracting tags from orders …")
    
    # Generate synthetic users
    users = generate_all_users()
    
    # Extract tags for all users
    tagged_histories = extract_tags_batch(users, lookback_days=180)
    
    # Display summary
    print(f"\n{'=' * 70}")
    print(f"  Tagset Tag Extraction — {len(tagged_histories)} users")
    print(f"{'=' * 70}\n")
    
    for history in tagged_histories[:5]:  # Show first 5
        print(f"  {history.user_id}  {history.user_name}")
        print(f"    Tagged items: {len(history.tagged_items)}")
        
        if history.tagged_items:
            # Show sample
            sample = history.tagged_items[0]
            print(f"    Sample: {sample.item_name}")
            print(f"      Dish: {sample.dish_tags}")
            print(f"      Dietary: {sample.dietary_tags}")
            print(f"      Cuisine: {sample.store_cuisine_tags}")
            print()
    
    if len(tagged_histories) > 5:
        print(f"  ... and {len(tagged_histories) - 5} more users\n")
    
    # Save
    save_tagged_histories(tagged_histories, "tagged_order_histories.json")


def cmd_tagset_map() -> None:
    """Map tagsets to taxonomies using RAG + K-NN (Step 2 of tagset pipeline).
    
    For each unique tagset:
    1. Embed the tagset
    2. K-NN search → find top 200 taxonomy candidates
    3. Send top 50 candidates to LLM
    4. LLM scores top 10 taxonomies with relevance (1-5)
    
    Saves reusable mappings to tagset_mappings.json
    """
    from app.services.tag_extractor import load_tagged_histories
    from app.services.tagset_mapper import (
        initialize_embeddings,
        map_all_tagsets,
        save_tagset_mappings,
    )
    
    logger.info("Tagset Pipeline Step 2 → Mapping tagsets to taxonomies …")
    
    # Initialize embeddings (embed all taxonomy nodes)
    logger.info("Initializing taxonomy embeddings …")
    initialize_embeddings()
    
    # Load tagged histories
    tagged_histories = load_tagged_histories("tagged_order_histories.json")
    
    if not tagged_histories:
        logger.error("No tagged histories found. Run tagset-extract first.")
        return
    
    # Map all unique tagsets
    logger.info(f"Processing {len(tagged_histories)} users …")
    mappings = map_all_tagsets(tagged_histories, top_k=200)
    
    # Display summary
    print(f"\n{'=' * 70}")
    print(f"  Tagset → Taxonomy Mappings — {len(mappings)} unique tagsets")
    print(f"{'=' * 70}\n")
    
    for i, (tagset_key, mapping) in enumerate(list(mappings.items())[:10], 1):
        print(f"  {i}. {mapping.tagset.to_string()}")
        print(f"     K-NN: {len(mapping.candidates)} candidates, top sim: {mapping.candidates[0].similarity_score:.3f}")
        print(f"     LLM:  {len(mapping.selected_taxonomies)} taxonomies selected")
        
        for tax, score in zip(mapping.selected_taxonomies[:5], mapping.relevance_scores[:5]):
            print(f"       • {tax} (score: {score})")
        print()
    
    if len(mappings) > 10:
        print(f"  ... and {len(mappings) - 10} more tagsets\n")
    
    # Save
    save_tagset_mappings(mappings, "tagset_mappings.json")


def cmd_tagset_recommend() -> None:
    """Generate final recommendations using scored tagsets (Step 3).
    
    For each user:
    1. Score all tagsets by recency + frequency
    2. Take top 10 tagsets
    3. For each tagset, get LLM relevance scores from mappings
    4. Compute: taxonomy_score = tagset_score * llm_relevance
    5. Aggregate and return top 25 taxonomies
    """
    from app.services.tag_extractor import load_tagged_histories
    from app.services.tagset_mapper import (
        generate_user_recommendations,
        load_tagset_mappings,
        save_user_recommendations,
    )
    
    logger.info("Tagset Pipeline Step 3 → Generating recommendations …")
    
    # Load data
    tagged_histories = load_tagged_histories("tagged_order_histories.json")
    tagset_mappings = load_tagset_mappings("tagset_mappings.json")
    
    if not tagged_histories or not tagset_mappings:
        logger.error("Missing required data. Run tagset-extract and tagset-map first.")
        return
    
    # Generate recommendations for each user
    all_recommendations = []
    
    for history in tagged_histories:
        rec = generate_user_recommendations(
            history,
            tagset_mappings,
            top_k_tagsets=10,
            top_n_taxonomies=25,
            half_life_days=30
        )
        all_recommendations.append(rec)
    
    # Display summary
    print(f"\n{'=' * 70}")
    print(f"  Tagset-Based Recommendations — {len(all_recommendations)} users")
    print(f"{'=' * 70}\n")
    
    for rec in all_recommendations[:5]:  # Show first 5
        print(f"  {rec.user_id}  {rec.user_name}")
        print(f"    Top tagsets used: {len(rec.top_tagsets)}")
        print(f"    Recommended taxonomies: {len(rec.recommended_taxonomies)}")
        print()
        
        # Show top 5 recommendations
        for i, (tax, score) in enumerate(list(rec.taxonomy_scores.items())[:5], 1):
            print(f"      {i}. {tax} (score: {score:.3f})")
        print()
    
    if len(all_recommendations) > 5:
        print(f"  ... and {len(all_recommendations) - 5} more users\n")
    
    # Save
    save_user_recommendations(all_recommendations, "tagset_recommendations.json")


def cmd_tagset_evaluate() -> None:
    """Evaluate tagset mappings using LLM judge (Step 4).
    
    LLM judge evaluates each mapping on:
    - Relevance (1-5)
    - Completeness (1-5)
    - Dietary compliance (1-5)
    - Authenticity (1-5)
    
    Computes aggregate metrics: MAE, Kappa, nDCG@3, P@3
    """
    from app.services.llm_judge import (
        evaluate_mappings,
        print_evaluation_summary,
        save_evaluation_results,
    )
    from app.services.tagset_mapper import load_tagset_mappings
    
    logger.info("Tagset Pipeline Step 4 → Evaluating with LLM judge …")
    
    # Load mappings
    mappings_dict = load_tagset_mappings("tagset_mappings.json")
    
    if not mappings_dict:
        logger.error("No mappings found. Run tagset-map first.")
        return
    
    # Convert to list
    mappings = list(mappings_dict.values())
    
    logger.info(f"Evaluating {len(mappings)} mappings …")
    
    # Evaluate (use subset for demo)
    results = evaluate_mappings(mappings, max_to_evaluate=10)
    
    # Display
    print_evaluation_summary(results)
    
    # Save
    save_evaluation_results(results, "tagset_evaluation.json")


def cmd_tagset_pipeline() -> None:
    """Run the complete tagset-based pipeline end-to-end.
    
    Steps:
    1. Extract tags from orders (6-month lookback)
    2. Map tagsets → taxonomies (RAG + K-NN + LLM)
    3. Generate scored recommendations
    4. Evaluate with LLM judge
    """
    logger.info("=" * 70)
    logger.info("  TAGSET PIPELINE — Full DoorDash Approach")
    logger.info("=" * 70)
    
    print("\n🔄 Running full tagset pipeline ...\n")
    
    # Step 1: Extract tags
    print("📝 Step 1/4: Extracting tags from orders ...")
    cmd_tagset_extract()
    
    # Step 2: Map tagsets to taxonomies
    print("\n🗺️  Step 2/4: Mapping tagsets to taxonomies ...")
    cmd_tagset_map()
    
    # Step 3: Generate recommendations
    print("\n🎯 Step 3/4: Generating recommendations ...")
    cmd_tagset_recommend()
    
    # Step 4: Evaluate
    print("\n⚖️  Step 4/4: Evaluating with LLM judge ...")
    cmd_tagset_evaluate()
    
    print("\n" + "=" * 70)
    print("  ✅ TAGSET PIPELINE COMPLETE")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - tagged_order_histories.json")
    print("  - tagset_mappings.json")
    print("  - tagset_recommendations.json")
    print("  - tagset_evaluation.json")
    print()


# ══════════════════════════════════════════════════════════════════════
# CLI DISPATCHER
# ══════════════════════════════════════════════════════════════════════

COMMANDS = {
    "generate": cmd_generate,
    "index": cmd_index,
    "tagset-extract": cmd_tagset_extract,
    "tagset-map": cmd_tagset_map,
    "tagset-recommend": cmd_tagset_recommend,
    "tagset-evaluate": cmd_tagset_evaluate,
    "tagset-pipeline": cmd_tagset_pipeline,
}


def main() -> None:
    """CLI entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nAvailable commands:")
        for cmd in COMMANDS:
            print(f"  - {cmd}")
        print()
        sys.exit(1)

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"❌ Unknown command: {command}")
        print(f"\nAvailable commands: {', '.join(COMMANDS.keys())}")
        sys.exit(1)

    COMMANDS[command]()


if __name__ == "__main__":
    main()
