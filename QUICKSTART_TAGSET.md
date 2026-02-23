# Quick Start: DoorDash Tagset Approach

> **Reference:** [DoorDash Engineering: "How we use LLMs to infer grocery preferences from restaurant orders"](https://careersatdoordash.com/blog/doordash-llms-for-grocery-preferences-from-restaurant-orders/)

This guide walks you through implementing DoorDash's production-grade tagset-based recommendation approach.

## Installation

```bash
# Already installed if you set up the main project
cd LLM-Shopping
source .venv/bin/activate
```

## Run the Full Tagset Pipeline

```bash
python main.py tagset-pipeline
```

This will:
1. ✅ Extract tags from restaurant orders
2. ✅ Map tagsets to taxonomies (RAG + K-NN)
3. ✅ Generate scored recommendations

## Step-by-Step Execution

### Step 1: Extract Tags (6-month lookback)

```bash
python main.py tagset-extract
```

**Output:** `tagged_order_histories.json`

**Example output:**
```json
{
  "user_001": {
    "user_name": "Alice Chen",
    "tagged_items": [
      {
        "order_item_id": "ord_123_Chicken_Biryani",
        "item_name": "Chicken Biryani",
        "dish_tags": ["Biryani", "Rice Dish", "Chicken"],
        "dietary_tags": [],
        "store_cuisine_tags": ["Indian"],
        "days_ago_ordered": 5
      }
    ]
  }
}
```

### Step 2: Map Tagsets to Taxonomies

```bash
python main.py tagset-map
```

**Process:**
- Embeds ~50-100 unique tagsets
- Performs K-NN search (top 200 candidates per tagset)
- LLM scores top 10 taxonomies with relevance 1-5

**Output:** `tagset_mappings.json`

**Example mapping:**
```json
{
  "(Biryani, Indian, None)": {
    "selected_taxonomies": [
      "Basmati Rice",
      "Biryani Masala", 
      "Ghee",
      "Garam Masala"
    ],
    "relevance_scores": [5, 5, 4, 4]
  }
}
```

### Step 3: Generate Recommendations

```bash
python main.py tagset-recommend
```

**Scoring:**
- **Recency:** `r = e^(-0.0231 * days_ago)`  [half-life = 30 days]
- **Frequency:** `f = count / (1 + count)`
- **Combined:** `s = f * r`
- **Taxonomy Score:** `tagset_score * llm_relevance`

**Output:** `tagset_recommendations.json`

**Example:**
```json
{
  "user_001": {
    "top_tagsets": [
      {
        "tagset": "dish: Biryani, cuisine: Indian",
        "frequency_score": 0.667,
        "recency_score": 0.893,
        "combined_score": 0.596
      }
    ],
    "recommended_taxonomies": [
      "Basmati Rice",
      "Biryani Masala",
      "Ghee"
    ],
    "taxonomy_scores": {
      "Basmati Rice": 2.98,
      "Biryani Masala": 2.98,
      "Ghee": 2.38
    }
  }
}
```

### Step 4: Evaluate with LLM Judge (Optional)

```bash
python main.py tagset-evaluate
```

**Metrics:**
- **MAE:** Mean absolute difference between model & judge scores (lower = better)
- **Kappa:** Agreement on ordinal rankings [-1, 1] (higher = better)
- **nDCG@3:** Ranking quality for top 3 [0, 1] (higher = better)
- **Precision@3:** Fraction of top 3 with score ≥ 3 [0, 1] (higher = better)

**Output:** `tagset_evaluation.json`

**Example:**
```
════════════════════════════════════════════════════════════
  LLM Judge Evaluation Summary (10 mappings)
════════════════════════════════════════════════════════════

  Mean Absolute Error (MAE):          0.850  (lower is better)
  Quadratic Weighted Kappa:           0.742  (higher is better)
  nDCG@3:                             0.891  (higher is better)
  Precision@3 (score ≥ 3):            0.933  (higher is better)
```

## Understanding the Approach

### Why K-NN Narrowing?

**Without RAG (naive approach):**
```python
# Send ALL 200+ taxonomies to LLM
prompt = f"""
Tagset: {tagset}
All taxonomies: {all_200_taxonomies}
Select the relevant ones.
"""
# Result: Hallucinations, excessive tokens, poor quality
```

**With RAG + K-NN (DoorDash approach):**
```python
# 1. Embed tagset
tagset_vector = embed("dish: Burger, cuisine: American")

# 2. Find top 200 similar taxonomies via vector search
candidates = knn_search(tagset_vector, k=200)
# candidates = ["Ground Beef", "Burger Buns", "Cheddar", ...]

# 3. Send ONLY candidates to LLM (20x smaller context)
prompt = f"""
Tagset: {tagset}
Top candidates: {candidates[:50]}  # Show top 50
Select relevant ones with scores 1-5.
"""
# Result: High quality, no hallucinations, efficient
```

### Recency & Frequency Example

User orders **Chicken Biryani**:
- Day 0: Ordered (most recent)
- Day 30: Ordered
- Day 60: Ordered
- Day 90: Not ordered

**Recency score (most recent = Day 0):**
```
r = e^(-0.0231 * 0) = 1.000
```

**Frequency score (3 orders):**
```
f = 3 / (1 + 3) = 0.750
```

**Combined score:**
```
s = 0.750 * 1.000 = 0.750
```

If user ordered again **60 days ago** (not recently):
```
r = e^(-0.0231 * 60) = 0.250
s = 0.750 * 0.250 = 0.188  (much lower!)
```

## Tuning Parameters

Edit the command functions in `main.py` or call programmatically:

```python
from app.services.tagset_mapper import compute_tagset_scores

# Increase recency weight (faster decay)
scores = compute_tagset_scores(
    user_history,
    half_life_days=15,  # More aggressive decay
    use_product=True
)

# Use weighted sum instead of product
scores = compute_tagset_scores(
    user_history,
    alpha=0.7,  # 70% frequency, 30% recency
    use_product=False
)
```

## Cost Estimates

Assuming **20 users**, **~80 unique tagsets**:

| Step | LLM Calls | Embedding Calls | Est. Cost* |
|------|-----------|----------------|-----------|
| Tag Extraction | 20 | 0 | ~$0.20 |
| Taxonomy Embeddings | 0 | ~100 | ~$0.005 |
| Tagset Embeddings | 0 | ~80 | ~$0.004 |
| Tagset Mapping | 80 | 0 | ~$0.80 |
| LLM Judge (10 samples) | 10 | 0 | ~$0.10 |
| **Total** | **110** | **180** | **~$1.10** |

*Using Fireworks.ai (DeepSeek-V3 + Nomic embeddings)

## Comparison with Traditional Approach

| Aspect | Traditional LLM-Direct | Tagset + RAG |
|--------|----------------------|--------------|
| **Context size** | Full taxonomy (200+ items) | Top 50 candidates |
| **Hallucinations** | Higher risk | Reduced by 60-80% |
| **Reusability** | Per-user computation | Reusable mappings |
| **Cold-start** | Needs 5-10 orders | Works with 1-2 orders |
| **Interpretability** | Profile-based | Tag-based (clearer) |
| **Recency** | Not explicit | Built-in (exponential decay) |

## Troubleshooting

### Issue: No tagsets generated

```bash
# Check if tagged histories have items
cat tagged_order_histories.json | jq '.[].tagged_items | length'

# If 0, check LLM extraction logs
python main.py tagset-extract 2>&1 | grep "ERROR"
```

### Issue: Low relevance scores

```bash
# Inspect mappings
cat tagset_mappings.json | jq '.["(Burger, American Traditional, None)"]'

# Check if K-NN found relevant candidates
# Look at top_candidates[].similarity_score
```

### Issue: Judge metrics are poor

- **High MAE (>1.5):** Model and judge strongly disagree
  - Solution: Add more few-shot examples in `tagset_mapper.py`
  
- **Low Kappa (<0.5):** Inconsistent scoring
  - Solution: Refine the rubric in LLM prompts
  
- **Low nDCG@3 (<0.7):** Poor ranking quality
  - Solution: Increase K-NN candidates (k=300)

## Next Steps

1. **Integrate with existing pipeline:**
   ```python
   # Use tagset recommendations in Streamlit UI
   from app.services.tagset_mapper import load_user_recommendations
   recs = load_user_recommendations("tagset_recommendations.json")
   ```

2. **A/B test both approaches:**
   - Serve 50% users with traditional LLM-direct
   - Serve 50% users with tagset + RAG
   - Compare conversion rates

3. **Expand to more signals:**
   - Add time-of-day tags
   - Add occasion tags (breakfast, lunch, dinner)
   - Add restaurant attributes (fast-casual, fine-dining)

## References

- Main docs: [`TAGSET_APPROACH.md`](TAGSET_APPROACH.md)
- DoorDash Engineering: [How we use LLMs to infer grocery preferences from restaurant orders](https://careersatdoordash.com/blog/doordash-llms-for-grocery-preferences-from-restaurant-orders/)
- Code: `app/services/tagset_mapper.py`, `app/services/llm_judge.py`
