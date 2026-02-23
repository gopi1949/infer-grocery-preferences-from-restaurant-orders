# Tagset-Based Approach (DoorDash Style)

> **Source:** This implementation follows the approach described in DoorDash's engineering blog:  
> [**"How we use LLMs to infer grocery preferences from restaurant orders"**](https://careersatdoordash.com/blog/doordash-llms-for-grocery-preferences-from-restaurant-orders/)

This implementation follows the **DoorDash cross-vertical recommendation approach** for mapping restaurant order preferences to grocery product taxonomies using RAG (Retrieval Augmented Generation) with K-NN narrowing.

## 🎯 Overview

The traditional LLM-direct approach sends the entire grocery taxonomy (~200+ categories) to the LLM for each mapping, which can cause:
- Excessive context size
- Hallucinations
- Degraded output quality

The **DoorDash RAG approach** solves this with:

```
┌──────────────────────────────────────────────────────────┐
│  1. EMBED EVERYTHING                                     │
│     • Create embeddings for all tagsets                  │
│     • Create embeddings for all taxonomy nodes           │
└──────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────┐
│  2. K-NN NARROWING                                       │
│     • Find top ~200 candidates via cosine similarity     │
│     • Drastically reduce LLM input context               │
└──────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────┐
│  3. CONSTRAINED LLM MAPPING                              │
│     • Few-shot examples                                  │
│     • Explicit rubrics                                   │
│     • Strict input/output formats (JSON)                 │
└──────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────┐
│  4. RECENCY + FREQUENCY SCORING                          │
│     • r = e^(-λ*d)                                       │
│     • f = count / (1 + count)                            │
│     • s = f * r                                          │
└──────────────────────────────────────────────────────────┘
                           ↓
┌──────────────────────────────────────────────────────────┐
│  5. LLM JUDGE EVALUATION                                 │
│     • Mean Absolute Error (MAE)                          │
│     • Quadratic Weighted Kappa                           │
│     • nDCG@3                                             │
│     • Precision@3 (≥3)                                   │
└──────────────────────────────────────────────────────────┘
```

## 📦 Architecture

### Tagsets

A **tagset** is a tuple of `(dish_tag, cuisine_tag, dietary_tag)` extracted from restaurant orders:

```python
TagSet(
    dish_tag="Burger",
    cuisine_tag="American Traditional", 
    dietary_tag=None
)

TagSet(
    dish_tag="Soup",
    cuisine_tag=None,
    dietary_tag="Vegetarian"
)
```

### Order History with Tags

Example 6-month order history:

| order_item_id | item_dish_tags | item_dietary_tags | store_cuisine_tags | days_ago_ordered |
|---------------|----------------|-------------------|-------------------|------------------|
| 3890 | [Meat, Burger] | [] | [American Traditional] | 2 |
| 8876 | [Soup] | [Vegetarian] | [] | 17 |
| 5219 | [Cake, Baked Goods] | [] | [Chinese] | 30 |

From this, we derive tagsets:
- `(Meat, American Traditional, None)`
- `(Burger, American Traditional, None)`
- `(Soup, None, Vegetarian)`
- `(Cake, Chinese, None)`

### Mapping with Relevance Scores

Each tagset maps to grocery taxonomies with LLM-assigned scores (1-5):

| Dish Tag | Cuisine Tag | Dietary Tag | Recommended Taxonomies | Relevance Scores |
|----------|-------------|-------------|----------------------|------------------|
| Yellowtail Scallion Roll | – | – | [Seafood Sides, Prepared Fish, Sushi Rice, Frozen Edamame] | [3, 4, 5, 3] |
| Sesame Chicken | Chinese | – | [Fresh Rice, Frozen Chicken Dinners, Frozen Egg Rolls, Frozen Dumplings] | [3, 4, 3, 3] |
| Mixed Green Salad | Mediterranean | Vegetarian | [Vegetable Sides, Pita, Salads, Hummus] | [3, 3, 5, 3] |

### Scoring Model

For each tagset `g`:

**Recency:**
```
r = e^(-λ*d_recent)

where:
  λ = ln(2) / h  (h = half-life in days, default 30)
  d_recent = days since most recent order with this tag
```

**Frequency:**
```
f = count(g) / (1 + count(g))
```

**Combined Score:**
```
s = f * r  (or weighted sum: s = α*f + (1-α)*r)
```

**Final Taxonomy Score:**
```
taxonomy_score = tagset_score * llm_relevance_score

Example:
- Tagset 'Soup' has score 0.117
- LLM relevance for 'Canned Vegetable Soups' = 4
- Final score = 0.117 * 4 = 0.468
```

## 🚀 Usage

### Step 1: Extract Tags

```bash
python main.py tagset-extract
```

Extracts dish/dietary/cuisine tags from restaurant orders using LLM.

**Output:** `tagged_order_histories.json`

### Step 2: Map Tagsets to Taxonomies

```bash
python main.py tagset-map
```

Uses RAG + K-NN to map each unique tagset to relevant grocery taxonomies.

**Process:**
1. Embeds all taxonomy subcategories (one-time)
2. For each tagset:
   - Embeds the tagset
   - K-NN search → top 200 candidates
   - LLM scoring → selects top 10 with relevance scores 1-5

**Output:** `tagset_mappings.json`

### Step 3: Generate Recommendations

```bash
python main.py tagset-recommend
```

Scores tagsets by recency + frequency, computes final taxonomy scores.

**Output:** `tagset_recommendations.json`

### Step 4: Evaluate with LLM Judge

```bash
python main.py tagset-evaluate
```

Independent LLM evaluation of mapping quality.

**Metrics:**
- **MAE (Mean Absolute Error):** Lower is better
- **Quadratic Weighted Kappa:** [-1, 1], 1 = perfect agreement
- **nDCG@3:** [0, 1], 1 = perfect ranking
- **Precision@3 (≥3):** [0, 1], fraction of top-3 with scores ≥ 3

**Output:** `tagset_evaluation.json`

### Run Complete Pipeline

```bash
python main.py tagset-pipeline
```

Runs steps 1-3 end-to-end.

## 📊 Example Output

### User Tagset Scores

| tag_set | frequency_score | recency_score | tag_score |
|---------|----------------|---------------|-----------|
| Soup | 0.128 | 0.912 | 0.117 |
| (Poultry, Chinese) | 0.107 | 0.955 | 0.102 |
| (Noodles, Vegetarian) | 0.107 | 0.831 | 0.089 |

### Final Recommendations

For user 12345, business vertical 68 (convenience):

**Top Taxonomies:**
- Kimchi (score: 0.585)
- Tofu (score: 0.510)
- Soju (score: 0.468)
- White Rice (score: 0.456)
- Pork Belly (score: 0.408)

## 🔬 LLM Judge Evaluation

Example results:

```
═══════════════════════════════════════════════════════════
  LLM Judge Evaluation Summary (10 mappings)
═══════════════════════════════════════════════════════════

  Mean Absolute Error (MAE):          0.850  (lower is better)
  Quadratic Weighted Kappa:           0.742  (higher is better, max 1.0)
  nDCG@3:                             0.891  (higher is better, max 1.0)
  Precision@3 (score ≥ 3):            0.933  (higher is better, max 1.0)

═══════════════════════════════════════════════════════════
```

## 💡 Key Advantages

1. **Reduced Hallucinations:** K-NN narrows context from 200+ to top 200 most relevant
2. **Reusable Mappings:** Tagset → taxonomy mappings computed once, applied to all users
3. **Structured Signals:** Tags capture cross-order patterns better than raw text
4. **Recency-Aware:** Recent orders weigh more heavily (exponential decay)
5. **Frequency-Normalized:** Prevents bias toward power users
6. **Cold-Start Friendly:** Works with sparse history via semantic embeddings

## 📁 File Structure

```
app/
├── models/
│   └── tagsets.py              # TagSet, OrderItemTag, mappings
├── services/
│   ├── tag_extractor.py        # LLM-based tag extraction
│   ├── tagset_mapper.py        # RAG + K-NN mapping + scoring
│   └── llm_judge.py            # Evaluation metrics
```

## 🔑 Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback_days` | 180 | 6-month order window |
| `top_k` | 200 | K-NN candidates per tagset |
| `half_life_days` | 30 | Recency decay half-life |
| `top_k_tagsets` | 10 | Top tagsets per user |
| `top_n_taxonomies` | 25 | Final recommendations |

## 📚 References

- DoorDash Engineering Blog: [How we use LLMs to infer grocery preferences from restaurant orders](https://careersatdoordash.com/blog/doordash-llms-for-grocery-preferences-from-restaurant-orders/)
- Original concepts: tagsets, RAG narrowing, recency/frequency scoring, LLM judge
- Special thanks to DoorDash's ML and Engineering teams for sharing their approach

## ⚠️ Cost Considerations

LLM calls required:
1. **Tag extraction:** 1 call per user (~20 users = 20 calls)
2. **Tagset mapping:** 1 call per unique tagset (~50-100 tagsets)
3. **LLM judge:** 1 call per mapping evaluated (recommend max 10-20 for testing)

**Total:** ~100-150 LLM calls for full pipeline with 20 users

## 🎓 Understanding the Math

### Exponential Decay (Recency)

```python
# Half-life = 30 days means:
# - 30 days ago: weight = 0.5
# - 60 days ago: weight = 0.25
# - 90 days ago: weight = 0.125

λ = ln(2) / 30 = 0.0231
r(0 days) = e^(-0.0231 * 0) = 1.000
r(30 days) = e^(-0.0231 * 30) = 0.500
r(60 days) = e^(-0.0231 * 60) = 0.250
```

### Frequency Normalization

```python
# Prevents power users from dominating
# Diminishing returns after ~5-10 orders

f(1 order) = 1 / (1 + 1) = 0.500
f(2 orders) = 2 / (1 + 2) = 0.667
f(5 orders) = 5 / (1 + 5) = 0.833
f(10 orders) = 10 / (1 + 10) = 0.909
f(20 orders) = 20 / (1 + 20) = 0.952
```

## 🔍 Debugging Tips

1. **Check tagged histories:**
   ```bash
   cat tagged_order_histories.json | jq '.user_001'
   ```

2. **Inspect tagset mappings:**
   ```bash
   cat tagset_mappings.json | jq 'keys | .[0:5]'
   ```

3. **View user recommendations:**
   ```bash
   cat tagset_recommendations.json | jq '.user_001.top_tagsets'
   ```

4. **Review evaluation:**
   ```bash
   cat tagset_evaluation.json | jq '.summary'
   ```
