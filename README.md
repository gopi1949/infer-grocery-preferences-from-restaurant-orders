# 🛒 Infer Grocery Preferences from Restaurant Orders

**Production-grade cross-vertical recommendations** using DoorDash's RAG + K-NN approach. Automatically infers what groceries users want to buy based on their restaurant ordering behavior using LLMs, vector embeddings, and smart scoring algorithms.

> **Source:** [DoorDash Engineering: "How we use LLMs to infer grocery preferences from restaurant orders"](https://careersatdoordash.com/blog/doordash-llms-for-grocery-preferences-from-restaurant-orders/)

Built with **Fireworks.ai (DeepSeek-V3)**, **Pinecone**, and **Python 3.11+**.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![LLM](https://img.shields.io/badge/LLM-DeepSeek--V3-orange?logo=openai)
![Vector DB](https://img.shields.io/badge/Vector_DB-Pinecone-purple)

---

## 💡 The Problem & Solution

**Problem:** Users who order restaurant food want grocery recommendations, but:
- Sending 200+ grocery taxonomies to an LLM causes hallucinations
- Traditional approaches don't scale or perform well
- Cold-start users (few orders) get poor recommendations

**DoorDash's Solution:** Tagset-based RAG pipeline

```
┌─────────────────────────────────────────────────────────────┐
│  1. TAG EXTRACTION (LLM)                                    │
│     Orders → (dish_tag, cuisine_tag, dietary_tag)           │
│     "Chicken Biryani" → ("Biryani", "Indian", None)         │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  2. K-NN NARROWING (Vector Search)                          │
│     Embed tagset & taxonomies → Find top 200 candidates     │
│     Reduces LLM context from 8000+ to ~500 tokens           │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  3. LLM SCORING (Constrained)                               │
│     Send top 50 candidates to LLM                           │
│     LLM scores top 10 taxonomies (relevance 1-5)            │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│  4. FINAL SCORING (Math)                                    │
│     • Recency: r = e^(-λ*d)  [exponential decay]            │
│     • Frequency: f = n/(1+n)                                │
│     • Tagset score: s = f * r                               │
│     • Taxonomy score: tagset_score * llm_relevance          │
└─────────────────────────────────────────────────────────────┘
```

**Results:**
- ✅ 60-80% reduction in hallucinations
- ✅ Works with 1-2 orders (excellent cold-start)
- ✅ Reusable mappings (cache & amortize costs)
- ✅ Explicit recency/frequency weighting

---

## 🎯 How It Works

### Example: User Orders "Chicken Biryani"

**Step 1: Tag Extraction** (All 6-month orders → LLM in one call)
```json
{
  "item_name": "Chicken Fry Piece Biryani",
  "dish_tags": ["Biryani", "Rice Dish", "Chicken"],
  "dietary_tags": [],
  "cuisine_tags": ["Indian"],
  "days_ago": 5
}
```

**Step 2: K-NN Search** (Top 200 taxonomy candidates)
```
Tagset: ("Biryani", "Indian", None)
Top candidates by similarity:
  1. Basmati Rice      (0.89)
  2. Biryani Masala    (0.87)
  3. Ghee              (0.85)
  4. Garam Masala      (0.83)
  ... (196 more)
```

**Step 3: LLM Scoring** (Top 50 → LLM → Top 10 with scores)
```json
{
  "selected_taxonomies": ["Basmati Rice", "Biryani Masala", "Ghee", "Garam Masala"],
  "relevance_scores": [5, 5, 4, 4]
}
```

**Step 4: Final Recommendations**
```
Tagset score: 0.85 (freq: 0.9, recency: 0.95)
Final scores:
  1. Basmati Rice      → 0.85 * 5 = 4.25
  2. Biryani Masala    → 0.85 * 5 = 4.25
  3. Ghee              → 0.85 * 4 = 3.40
  4. Garam Masala      → 0.85 * 4 = 3.40
```

---

## 📊 Key Numbers

- **ALL orders** from last 6 months sent to LLM for tag extraction
- **200 candidates** retrieved via K-NN similarity search
- **50 candidates** sent to LLM (not all 200!)
- **10 taxonomies** scored by LLM (relevance 1-5)
- **25 final recommendations** per user

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repo
git clone https://github.com/yourusername/LLM-Shopping.git
cd LLM-Shopping

# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create `.env` file (or copy from `env.example`):

```bash
# LLM Provider (Fireworks.ai)
FIREWORKS_API_KEY=your_fireworks_api_key_here

# Vector Database (Pinecone)
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=your_pinecone_environment
PINECONE_INDEX_NAME=grocery-products

# LLM Configuration
LLM_MODEL=accounts/fireworks/models/deepseek-v3
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2000
```

### 3. Run Pipeline

```bash
# Run complete tagset pipeline (all 4 steps)
python main.py tagset-pipeline
```

**Or run steps individually:**

```bash
# Step 1: Extract tags from orders
python main.py tagset-extract

# Step 2: Map tagsets to taxonomies (RAG + K-NN)
python main.py tagset-map

# Step 3: Generate recommendations
python main.py tagset-recommend

# Step 4: Evaluate with LLM judge
python main.py tagset-evaluate
```

---

## 📂 Project Structure

```
LLM-Shopping/
├── 📖 Documentation
│   ├── README.md                    # This file
│   ├── TAGSET_APPROACH.md           # Deep dive into the approach
│   ├── QUICKSTART_TAGSET.md         # Step-by-step guide
│   └── QUICK_REFERENCE.md           # Command cheat sheet
│
├── 🐍 Core Implementation
│   ├── main.py                      # CLI entry point
│   ├── demo_tagset_approach.py      # Interactive demo
│   │
│   └── app/
│       ├── core/
│       │   ├── config.py            # Settings & env vars
│       │   └── llm_client.py        # Fireworks.ai wrapper
│       │
│       ├── data/
│       │   ├── synthetic.py         # Restaurant order generator
│       │   └── taxonomy.py          # Grocery taxonomy (200+ categories)
│       │
│       ├── models/
│       │   ├── orders.py            # Order schemas (Pydantic)
│       │   └── tagsets.py           # Tagset schemas
│       │
│       └── services/
│           ├── tag_extractor.py     # Step 1: Extract tags from orders
│           ├── tagset_mapper.py     # Step 2-3: RAG + K-NN + scoring
│           ├── llm_judge.py         # Step 4: Evaluation metrics
│           └── vector_store.py      # Pinecone operations
│
├── ⚙️ Configuration
│   ├── requirements.txt             # Python dependencies
│   ├── env.example                  # Environment template
│   └── .gitignore                   # Git ignore rules
│
└── 📊 Generated Outputs (when pipeline runs)
    ├── tagged_order_histories.json  # Step 1 output
    ├── tagset_mappings.json         # Step 2 output (reusable!)
    ├── tagset_recommendations.json  # Step 3 output
    └── tagset_evaluation.json       # Step 4 output
```

---

## 📚 Documentation

- **[TAGSET_APPROACH.md](TAGSET_APPROACH.md)** — Complete technical documentation
- **[QUICKSTART_TAGSET.md](QUICKSTART_TAGSET.md)** — Step-by-step user guide
- **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)** — Command cheat sheet

---

## 🛠️ Available Commands

```bash
# Core pipeline
python main.py tagset-pipeline       # Run all 4 steps
python main.py tagset-extract        # Extract tags from orders
python main.py tagset-map            # Map tagsets → taxonomies
python main.py tagset-recommend      # Generate recommendations
python main.py tagset-evaluate       # Evaluate with LLM judge

# Utilities
python main.py generate              # Generate synthetic order data
python main.py index                 # Index products into Pinecone
```

---

## 🎓 Key Concepts

### Tagset
A tuple of `(dish_tag, cuisine_tag, dietary_tag)` extracted from orders.
- Example: `("Biryani", "Indian", None)`
- Example: `("Salad", "Mediterranean", "Vegetarian")`

### Recency Score
Exponential decay: `r = e^(-λ*d)` where `λ = ln(2)/half_life` and `d = days_ago`
- Recent orders weighted higher
- Half-life = 30 days (configurable)

### Frequency Score
Normalized frequency: `f = count / (1 + count)`
- Prevents over-weighting one-time bulk orders
- Saturates at high frequencies

### Taxonomy Score
Combined score: `taxonomy_score = tagset_score * llm_relevance`
- Tagset score: recency * frequency
- LLM relevance: 1-5 score from LLM mapping

---

## 🔬 Evaluation Metrics

The LLM judge evaluates mappings on 4 dimensions (1-5 scale):

1. **Relevance** — How well do taxonomies match the tagset?
2. **Completeness** — Are all essential items covered?
3. **Dietary Compliance** — Are dietary restrictions respected?
4. **Authenticity** — Are culturally authentic products included?

Aggregate metrics:
- **MAE** (Mean Absolute Error) — Lower is better
- **Kappa** (Inter-rater agreement) — Higher is better
- **nDCG@3** (Ranking quality) — Higher is better
- **Precision@3** (Top-3 accuracy) — Higher is better

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

This project implements concepts from:
[DoorDash Engineering: "How we use LLMs to infer grocery preferences from restaurant orders"](https://careersatdoordash.com/blog/doordash-llms-for-grocery-preferences-from-restaurant-orders/)

---

## 🙏 Acknowledgments

- **DoorDash Engineering** for publishing the original approach
- **Fireworks.ai** for fast LLM inference (DeepSeek-V3)
- **Pinecone** for vector similarity search

---

## 📧 Contact

Questions or feedback? Open an issue or reach out!

**Built with ❤️ following production-grade best practices**
