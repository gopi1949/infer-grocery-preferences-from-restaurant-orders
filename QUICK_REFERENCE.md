# Quick Reference: Tagset Pipeline Commands

## 🚀 Quick Start (5 minutes)

```bash
cd /Users/gopikrishna/LLM-Shopping
source .venv/bin/activate
python main.py tagset-pipeline
```

## 📋 Commands

| Command | What It Does | Time | Output File |
|---------|-------------|------|-------------|
| `tagset-extract` | Extract tags from orders | ~2 min | `tagged_order_histories.json` |
| `tagset-map` | Map tagsets → taxonomies | ~5-10 min | `tagset_mappings.json` |
| `tagset-recommend` | Generate recommendations | ~1 min | `tagset_recommendations.json` |
| `tagset-evaluate` | LLM judge evaluation | ~2 min | `tagset_evaluation.json` |
| `tagset-pipeline` | Run all steps 1-3 | ~8-13 min | All of above |

## 📊 Key Formulas

```python
# Recency (exponential decay)
λ = ln(2) / 30  # half-life = 30 days
r = e^(-λ * days_ago)

# Frequency (diminishing returns)
f = count / (1 + count)

# Combined tagset score
s = f * r

# Final taxonomy score
taxonomy_score = tagset_score * llm_relevance
```

## 📈 Expected Results

### Tag Extraction
```json
{
  "user_001": {
    "tagged_items": [
      {
        "item_name": "Chicken Biryani",
        "dish_tags": ["Biryani", "Rice Dish"],
        "cuisine_tags": ["Indian"],
        "days_ago_ordered": 5
      }
    ]
  }
}
```

### Tagset Mapping
```json
{
  "(Biryani, Indian, None)": {
    "selected_taxonomies": ["Basmati Rice", "Biryani Masala"],
    "relevance_scores": [5, 5]
  }
}
```

### Recommendations
```json
{
  "user_001": {
    "top_tagsets": [
      {"tagset": "Biryani, Indian", "combined_score": 0.668}
    ],
    "recommended_taxonomies": ["Basmati Rice", "Biryani Masala"],
    "taxonomy_scores": {"Basmati Rice": 3.34}
  }
}
```

### Evaluation
```
MAE:        0.850  (lower = better)
Kappa:      0.742  (higher = better, max 1.0)
nDCG@3:     0.891  (higher = better, max 1.0)
Precision:  0.933  (higher = better, max 1.0)
```

## 🔧 Tuning Parameters

Edit `main.py` or call functions directly:

```python
# Faster recency decay (half-life = 15 days)
compute_tagset_scores(history, half_life_days=15)

# More K-NN candidates
map_tagset_to_taxonomy(tagset, top_k=300)

# More final recommendations
generate_user_recommendations(history, tagset_mappings, top_n_taxonomies=50)
```

## 💰 Cost Estimates

20 users, ~80 unique tagsets, Fireworks.ai:
- Tag extraction: $0.20
- Embeddings: $0.01
- Mapping: $0.80
- **Total: ~$1.00**

After initial mapping, per-user cost drops to ~$0.01.

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| No tagsets generated | Check LLM logs: `python main.py tagset-extract 2>&1 \| grep ERROR` |
| Low relevance scores | Add more few-shot examples in `tagset_mapper.py` |
| Poor judge metrics | Refine rubrics or increase K-NN candidates |
| Missing .env file | Copy `.env.example` to `.env` and add API keys |

## 📚 Documentation

- **Full guide**: [`TAGSET_APPROACH.md`](TAGSET_APPROACH.md)
- **Step-by-step**: [`QUICKSTART_TAGSET.md`](QUICKSTART_TAGSET.md)
- **Comparison**: [`COMPARISON.md`](COMPARISON.md)
- **Implementation**: [`IMPLEMENTATION_SUMMARY.md`](IMPLEMENTATION_SUMMARY.md)

## 🎮 Interactive Demo

```bash
python demo_tagset_approach.py
```

Shows:
- ✅ Tagset generation (no API needed)
- ✅ Scoring calculations (no API needed)
- 🔐 Mapping & recommendations (requires API keys)

## ⚡ Performance Tips

1. **Cache embeddings**: Taxonomy embeddings are computed once
2. **Batch processing**: Process multiple users together
3. **Reuse mappings**: Tagset mappings are user-agnostic
4. **Limit evaluation**: Evaluate 10-20 samples, not all

## 📞 Getting Help

1. Check logs: `grep ERROR *.log`
2. Inspect outputs: `cat tagset_*.json | jq`
3. Run demo: `python demo_tagset_approach.py`
4. Read docs: See files above

## ✅ Checklist

- [ ] Virtual env activated: `source .venv/bin/activate`
- [ ] API keys in `.env` file
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Demo runs: `python demo_tagset_approach.py`
- [ ] Pipeline runs: `python main.py tagset-pipeline`
- [ ] Outputs generated in project root
