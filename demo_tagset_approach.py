"""
Example demonstration of the DoorDash tagset-based approach.

This script shows how the entire pipeline works with sample data.
Run without API credentials to see demos 1-2 (tagset generation and scoring).
Run with API credentials to see demos 3-4 (mapping and recommendations).
"""

import sys
from datetime import datetime, timedelta

# Import models first (no API required)
from app.models.tagsets import TagSet, OrderItemTag, UserTaggedOrderHistory

# Try to import services (may fail if .env not accessible)
try:
    from app.services.tagset_mapper import (
        compute_tagset_scores,
        map_tagset_to_taxonomy,
        generate_user_recommendations,
        initialize_embeddings,
    )
    API_AVAILABLE = True
except Exception as e:
    API_AVAILABLE = False
    API_ERROR = str(e)


def create_sample_tagged_history():
    """Create a sample 6-month order history with tags."""
    
    # Sample orders from last 6 months
    tagged_items = [
        # Recent biryani orders (5 days ago)
        OrderItemTag(
            order_item_id="001",
            item_name="Chicken Fry Piece Biryani",
            dish_tags=["Biryani", "Rice Dish", "Chicken"],
            dietary_tags=[],
            store_cuisine_tags=["Indian", "Hyderabadi"],
            days_ago_ordered=5,
            order_date=datetime.now() - timedelta(days=5)
        ),
        OrderItemTag(
            order_item_id="002",
            item_name="Goat Boneless Biryani",
            dish_tags=["Biryani", "Rice Dish", "Goat"],
            dietary_tags=[],
            store_cuisine_tags=["Indian", "Hyderabadi"],
            days_ago_ordered=12,
            order_date=datetime.now() - timedelta(days=12)
        ),
        # Thai order (17 days ago)
        OrderItemTag(
            order_item_id="003",
            item_name="Pad Thai",
            dish_tags=["Noodles", "Stir-Fry"],
            dietary_tags=["Vegetarian"],
            store_cuisine_tags=["Thai"],
            days_ago_ordered=17,
            order_date=datetime.now() - timedelta(days=17)
        ),
        # Soup order (30 days ago)
        OrderItemTag(
            order_item_id="004",
            item_name="Tom Yum Soup",
            dish_tags=["Soup", "Spicy"],
            dietary_tags=[],
            store_cuisine_tags=["Thai"],
            days_ago_ordered=30,
            order_date=datetime.now() - timedelta(days=30)
        ),
        # Another biryani (45 days ago)
        OrderItemTag(
            order_item_id="005",
            item_name="Chicken 65 Biryani",
            dish_tags=["Biryani", "Rice Dish", "Chicken"],
            dietary_tags=[],
            store_cuisine_tags=["Indian", "Hyderabadi"],
            days_ago_ordered=45,
            order_date=datetime.now() - timedelta(days=45)
        ),
        # Burger (60 days ago)
        OrderItemTag(
            order_item_id="006",
            item_name="Classic Cheeseburger",
            dish_tags=["Burger", "Beef"],
            dietary_tags=[],
            store_cuisine_tags=["American"],
            days_ago_ordered=60,
            order_date=datetime.now() - timedelta(days=60)
        ),
    ]
    
    return UserTaggedOrderHistory(
        user_id="demo_user",
        user_name="Gopi Krishna",
        tagged_items=tagged_items
    )


def demo_tagset_generation():
    """Demo: How tagsets are generated from order history."""
    
    print("\n" + "="*70)
    print("  DEMO 1: Tagset Generation from Order History")
    print("="*70 + "\n")
    
    history = create_sample_tagged_history()
    
    print(f"User: {history.user_name} ({history.user_id})")
    print(f"Total items in 6-month history: {len(history.tagged_items)}\n")
    
    # Show a few items
    print("Sample Items:")
    for item in history.tagged_items[:3]:
        print(f"  • {item.item_name} ({item.days_ago_ordered} days ago)")
        print(f"    Dish Tags: {', '.join(item.dish_tags)}")
        print(f"    Cuisine: {', '.join(item.store_cuisine_tags)}")
        print(f"    Dietary: {', '.join(item.dietary_tags) if item.dietary_tags else 'none'}")
        print()
    
    # Generate tagsets
    tagsets = history.get_tagsets()
    
    print(f"Generated {len(tagsets)} tagsets (with duplicates)")
    print("\nUnique tagsets:")
    
    unique_tagsets = set(ts[0] for ts in tagsets)
    for i, tagset in enumerate(list(unique_tagsets)[:10], 1):
        print(f"  {i}. {tagset.to_string()}")


def demo_tagset_scoring():
    """Demo: How tagsets are scored by recency and frequency."""
    
    print("\n" + "="*70)
    print("  DEMO 2: Tagset Scoring (Recency + Frequency)")
    print("="*70 + "\n")
    
    if not API_AVAILABLE:
        print("⚠️  API not available. Showing conceptual demo.\n")
        print("Recency and Frequency scoring formulas:")
        print("  • Recency: r = e^(-λ*d) where λ = ln(2)/half_life")
        print("  • Frequency: f = count / (1 + count)")
        print("  • Combined: s = f * r")
        print("\nTo see actual scores, set up .env with API keys and run:")
        print("  source .venv/bin/activate && python demo_tagset_approach.py")
        return
    
    history = create_sample_tagged_history()
    
    # Compute scores
    scored_tagsets = compute_tagset_scores(
        history,
        half_life_days=30,
        use_product=True
    )
    
    print(f"Top {min(10, len(scored_tagsets))} scored tagsets:\n")
    print(f"{'#':<3} {'Tagset':<50} {'Freq':<6} {'Rec':<6} {'Score':<6} {'Count':<6}")
    print("-" * 100)
    
    for i, ts in enumerate(scored_tagsets[:10], 1):
        tagset_str = ts.tagset.to_string()[:47] + "..." if len(ts.tagset.to_string()) > 50 else ts.tagset.to_string()
        print(
            f"{i:<3} {tagset_str:<50} {ts.frequency_score:.3f}  "
            f"{ts.recency_score:.3f}  {ts.combined_score:.3f}  {ts.count:<6}"
        )
    
    print("\nExplanation:")
    print("  • Freq = count / (1 + count)  [diminishing returns]")
    print("  • Rec = e^(-0.0231 * days_ago)  [half-life = 30 days]")
    print("  • Score = Freq * Rec")
    print("\nNotice: Recent items (5 days ago) have Rec ≈ 0.89")
    print("        Older items (60 days ago) have Rec ≈ 0.25")


def demo_tagset_mapping():
    """Demo: How a tagset maps to grocery taxonomies."""
    
    print("\n" + "="*70)
    print("  DEMO 3: Tagset-to-Taxonomy Mapping (RAG + K-NN)")
    print("="*70 + "\n")
    
    # Initialize embeddings (required for K-NN)
    print("Initializing taxonomy embeddings (one-time)...")
    initialize_embeddings()
    print("✓ Done\n")
    
    # Create a sample tagset
    tagset = TagSet(
        dish_tag="Biryani",
        cuisine_tag="Indian",
        dietary_tag=None
    )
    
    print(f"Tagset: {tagset.to_string()}\n")
    print("Step 1: Embedding tagset...")
    print("Step 2: K-NN search for top 200 similar taxonomies...")
    print("Step 3: LLM scoring of top candidates...\n")
    
    # Map the tagset
    mapping = map_tagset_to_taxonomy(
        tagset,
        top_k=200,
        max_results=10,
        use_few_shot=True
    )
    
    print(f"✓ Mapping complete!\n")
    print(f"Top {len(mapping.candidates[:5])} K-NN candidates (by similarity):")
    for i, candidate in enumerate(mapping.candidates[:5], 1):
        print(
            f"  {i}. {candidate.subcategory} ({candidate.department}) "
            f"- similarity: {candidate.similarity_score:.3f}"
        )
    
    print(f"\nLLM-Selected Taxonomies (with relevance scores):")
    for i, (tax, score) in enumerate(
        zip(mapping.selected_taxonomies, mapping.relevance_scores), 1
    ):
        print(f"  {i}. {tax} - score: {score}/5")


def demo_full_recommendations():
    """Demo: Complete recommendation flow."""
    
    print("\n" + "="*70)
    print("  DEMO 4: Complete Recommendation Generation")
    print("="*70 + "\n")
    
    history = create_sample_tagged_history()
    
    # For demo, we'll create mock mappings
    # In real usage, these come from the full mapping step
    print("⚠️  Note: This demo uses mocked tagset mappings.")
    print("    Run 'python main.py tagset-map' to create real mappings.\n")
    
    # In reality, you'd load these:
    # tagset_mappings = load_tagset_mappings("tagset_mappings.json")
    # recommendations = generate_user_recommendations(history, tagset_mappings)
    
    print(f"User: {history.user_name}")
    print(f"Order items in last 6 months: {len(history.tagged_items)}")
    print(f"\nSimulated recommendation process:")
    print("  1. ✓ Score all tagsets by recency + frequency")
    print("  2. ✓ Take top 10 tagsets")
    print("  3. ✓ For each tagset, get mapped taxonomies")
    print("  4. ✓ Compute final scores: tagset_score * llm_relevance")
    print("  5. ✓ Aggregate across tagsets (max score per taxonomy)")
    print("  6. ✓ Return top 25 taxonomies")
    
    # Show what the output would look like
    scored_tagsets = compute_tagset_scores(history)
    
    print(f"\nTop 3 tagsets for this user:")
    for i, ts in enumerate(scored_tagsets[:3], 1):
        print(f"  {i}. {ts.tagset.to_string()}")
        print(f"     Score: {ts.combined_score:.3f} (freq={ts.frequency_score:.3f}, rec={ts.recency_score:.3f})")
    
    print("\nExpected top taxonomies:")
    print("  1. Basmati Rice (score: ~2.5)")
    print("  2. Biryani Masala (score: ~2.5)")
    print("  3. Ghee (score: ~2.0)")
    print("  4. Garam Masala (score: ~1.8)")
    print("  5. Fresh Green Chilies (score: ~1.5)")
    print("  ...")


def main():
    """Run all demos."""
    
    print("\n" + "█"*70)
    print("  DoorDash Tagset-Based Approach - Interactive Demo")
    print("█"*70)
    
    try:
        demo_tagset_generation()
        demo_tagset_scoring()
        
        # These require API calls
        print("\n" + "="*70)
        print("  Demos 3 & 4 require LLM API calls")
        print("="*70)
        print("\nTo run the full pipeline with real API calls:")
        print("  python main.py tagset-pipeline")
        print("\nTo run individual steps:")
        print("  python main.py tagset-extract")
        print("  python main.py tagset-map")
        print("  python main.py tagset-recommend")
        print("  python main.py tagset-evaluate")
        
        # Uncomment to run LLM-based demos:
        # demo_tagset_mapping()
        # demo_full_recommendations()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you have:")
        print("  1. Installed dependencies: pip install -r requirements.txt")
        print("  2. Set API keys in .env file")
        import traceback
        traceback.print_exc()
    
    print("\n" + "█"*70)
    print("  Demo complete! See QUICKSTART_TAGSET.md for more info.")
    print("█"*70 + "\n")


if __name__ == "__main__":
    main()
