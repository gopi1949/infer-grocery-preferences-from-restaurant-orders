"""
LLM Judge for Evaluating Tagset-to-Taxonomy Mappings.

Implements the evaluation metrics described in DoorDash's approach:
- Mean Absolute Error (MAE)
- Quadratic Weighted Kappa
- nDCG@3 (Normalized Discounted Cumulative Gain)
- Precision@3 (≥3)

The LLM judge re-scores the mappings independently and compares them
to the model's scores to measure quality.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

from app.core.llm_client import complete_json
from app.models.tagsets import TagSet, TagsetTaxonomyMapping

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# LLM Judge Prompts
# ══════════════════════════════════════════════════════════════════════

_JUDGE_SYSTEM_PROMPT = """\
You are an expert evaluator for cross-vertical grocery recommendations.

Your task: Given a TAGSET (restaurant preference) and a list of GROCERY TAXONOMIES,
independently score each taxonomy's relevance from 1-5.

SCORING RUBRIC:
5 = Extremely relevant - Essential for recreating this dish/cuisine at home
4 = Highly relevant - Important ingredient or cooking supply
3 = Moderately relevant - Useful but not critical
2 = Somewhat relevant - Tangentially related
1 = Barely relevant - Poor match

GUIDELINES:
- Focus on what ingredients a home cook would need
- Consider authenticity for cuisine-specific items
- Respect dietary restrictions
- Be consistent and objective
- Think about practical cooking needs
"""

_JUDGE_USER_PROMPT_TEMPLATE = """\
Evaluate the relevance of these grocery taxonomies for the given tagset.

## Tagset
{tagset_json}

## Taxonomies to Evaluate
{taxonomies}

## Required Output Format
Return a JSON object:
{{
  "taxonomy_scores": [
    {{"taxonomy": "subcategory_name", "relevance_score": 1-5, "reasoning": "brief explanation"}},
    ...
  ]
}}

Evaluate EACH taxonomy independently. Return ONLY valid JSON.
"""


def judge_mapping(
    mapping: TagsetTaxonomyMapping
) -> dict[str, int]:
    """Use LLM judge to independently score a tagset-to-taxonomy mapping.
    
    Returns
    -------
    dict[str, int]
        Mapping of taxonomy_name -> judge_score (1-5)
    """
    if not mapping.selected_taxonomies:
        return {}
    
    logger.info(f"Judging mapping for tagset: {mapping.tagset.to_string()}")
    
    # Prepare input
    tagset_json = json.dumps({
        "dish_tag": mapping.tagset.dish_tag,
        "cuisine_tag": mapping.tagset.cuisine_tag,
        "dietary_tag": mapping.tagset.dietary_tag
    }, indent=2)
    
    taxonomies = "\n".join([
        f"{i+1}. {tax}" 
        for i, tax in enumerate(mapping.selected_taxonomies)
    ])
    
    prompt = _JUDGE_USER_PROMPT_TEMPLATE.format(
        tagset_json=tagset_json,
        taxonomies=taxonomies
    )
    
    try:
        raw: dict[str, Any] = complete_json(
            prompt,
            system_prompt=_JUDGE_SYSTEM_PROMPT,
            max_tokens=2000
        )
        
        judge_scores = {}
        for item in raw.get("taxonomy_scores", []):
            taxonomy = item.get("taxonomy")
            score = item.get("relevance_score")
            if taxonomy and isinstance(score, (int, float)) and 1 <= score <= 5:
                judge_scores[taxonomy] = int(score)
        
        logger.info(f"  ✓ Judge scored {len(judge_scores)} taxonomies")
        return judge_scores
    
    except Exception as e:
        logger.error(f"  ✗ Judge evaluation failed: {e}")
        return {}


# ══════════════════════════════════════════════════════════════════════
# Evaluation Metrics
# ══════════════════════════════════════════════════════════════════════


def compute_mae(
    model_scores: list[int],
    judge_scores: list[int]
) -> float:
    """Mean Absolute Error between model and judge scores.
    
    Lower is better. Perfect agreement = 0.0
    """
    if not model_scores or not judge_scores or len(model_scores) != len(judge_scores):
        return float('inf')
    
    errors = [abs(m - j) for m, j in zip(model_scores, judge_scores)]
    return sum(errors) / len(errors)


def compute_quadratic_weighted_kappa(
    model_scores: list[int],
    judge_scores: list[int],
    min_rating: int = 1,
    max_rating: int = 5
) -> float:
    """Quadratic Weighted Kappa for ordinal agreement.
    
    Range: [-1, 1]
    - 1.0 = Perfect agreement
    - 0.0 = Agreement by chance
    - < 0 = Worse than chance
    
    Penalizes larger disagreements more heavily than linear weighting.
    """
    if not model_scores or not judge_scores or len(model_scores) != len(judge_scores):
        return 0.0
    
    n = len(model_scores)
    num_ratings = max_rating - min_rating + 1
    
    # Build confusion matrix
    conf_matrix = [[0 for _ in range(num_ratings)] for _ in range(num_ratings)]
    
    for m, j in zip(model_scores, judge_scores):
        m_idx = m - min_rating
        j_idx = j - min_rating
        if 0 <= m_idx < num_ratings and 0 <= j_idx < num_ratings:
            conf_matrix[m_idx][j_idx] += 1
    
    # Build weight matrix (quadratic)
    weight_matrix = [[0.0 for _ in range(num_ratings)] for _ in range(num_ratings)]
    for i in range(num_ratings):
        for j in range(num_ratings):
            weight_matrix[i][j] = ((i - j) ** 2) / ((num_ratings - 1) ** 2)
    
    # Compute observed agreement
    observed = 0.0
    for i in range(num_ratings):
        for j in range(num_ratings):
            observed += weight_matrix[i][j] * conf_matrix[i][j]
    observed /= n
    
    # Compute expected agreement
    row_sums = [sum(conf_matrix[i]) for i in range(num_ratings)]
    col_sums = [sum(conf_matrix[i][j] for i in range(num_ratings)) for j in range(num_ratings)]
    
    expected = 0.0
    for i in range(num_ratings):
        for j in range(num_ratings):
            expected += weight_matrix[i][j] * row_sums[i] * col_sums[j]
    expected /= (n * n)
    
    # Kappa
    if expected == 1.0:
        return 0.0
    
    kappa = 1.0 - (observed / expected) if expected > 0 else 0.0
    return kappa


def compute_ndcg_at_k(
    model_scores: list[int],
    judge_scores: list[int],
    k: int = 3
) -> float:
    """Normalized Discounted Cumulative Gain @ K.
    
    Measures ranking quality for top-K recommendations.
    Range: [0, 1], where 1 = perfect ranking
    """
    if not model_scores or not judge_scores or len(model_scores) != len(judge_scores):
        return 0.0
    
    # Take top K by model scores
    items = list(zip(model_scores, judge_scores))
    items_k = items[:min(k, len(items))]
    
    # DCG: sum of (judge_score / log2(position + 1))
    dcg = sum(
        judge_score / math.log2(i + 2)  # +2 because positions start at 0
        for i, (_, judge_score) in enumerate(items_k)
    )
    
    # IDCG: DCG of ideal ranking (sorted by judge scores)
    ideal_items = sorted(items, key=lambda x: x[1], reverse=True)[:k]
    idcg = sum(
        judge_score / math.log2(i + 2)
        for i, (_, judge_score) in enumerate(ideal_items)
    )
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def compute_precision_at_k(
    judge_scores: list[int],
    k: int = 3,
    threshold: int = 3
) -> float:
    """Precision@K with score threshold.
    
    Fraction of top-K items whose judge scores >= threshold.
    Range: [0, 1], where 1 = all top-K meet threshold
    """
    if not judge_scores:
        return 0.0
    
    top_k = judge_scores[:min(k, len(judge_scores))]
    meets_threshold = sum(1 for score in top_k if score >= threshold)
    
    return meets_threshold / len(top_k)


# ══════════════════════════════════════════════════════════════════════
# Batch Evaluation
# ══════════════════════════════════════════════════════════════════════


class MappingEvaluationResult:
    """Results from evaluating a single mapping."""
    
    def __init__(
        self,
        tagset: TagSet,
        model_scores: list[int],
        judge_scores: list[int],
        taxonomies: list[str]
    ):
        self.tagset = tagset
        self.model_scores = model_scores
        self.judge_scores = judge_scores
        self.taxonomies = taxonomies
        
        # Compute metrics
        self.mae = compute_mae(model_scores, judge_scores)
        self.kappa = compute_quadratic_weighted_kappa(model_scores, judge_scores)
        self.ndcg_3 = compute_ndcg_at_k(model_scores, judge_scores, k=3)
        self.precision_3 = compute_precision_at_k(judge_scores, k=3, threshold=3)
    
    def to_dict(self) -> dict:
        return {
            "tagset": self.tagset.to_string(),
            "mae": round(self.mae, 3),
            "quadratic_weighted_kappa": round(self.kappa, 3),
            "ndcg_at_3": round(self.ndcg_3, 3),
            "precision_at_3": round(self.precision_3, 3),
            "num_taxonomies": len(self.taxonomies),
            "model_scores": self.model_scores,
            "judge_scores": self.judge_scores,
            "taxonomies": self.taxonomies
        }


def evaluate_mappings(
    mappings: list[TagsetTaxonomyMapping],
    max_to_evaluate: int | None = None
) -> list[MappingEvaluationResult]:
    """Evaluate multiple tagset-to-taxonomy mappings using LLM judge.
    
    Parameters
    ----------
    mappings : list[TagsetTaxonomyMapping]
        Mappings to evaluate
    max_to_evaluate : int, optional
        Limit number of evaluations (for cost control)
    
    Returns
    -------
    list[MappingEvaluationResult]
        Evaluation results with metrics
    """
    results = []
    mappings_to_eval = mappings[:max_to_evaluate] if max_to_evaluate else mappings
    
    logger.info(f"Evaluating {len(mappings_to_eval)} mappings with LLM judge...")
    
    for i, mapping in enumerate(mappings_to_eval, 1):
        if not mapping.selected_taxonomies:
            logger.info(f"  Skipping mapping {i}/{len(mappings_to_eval)} (no taxonomies)")
            continue
        
        logger.info(f"  Evaluating mapping {i}/{len(mappings_to_eval)}")
        
        # Get judge scores
        judge_scores_dict = judge_mapping(mapping)
        
        # Align model and judge scores
        model_scores = []
        judge_scores = []
        taxonomies = []
        
        for tax, model_score in zip(
            mapping.selected_taxonomies,
            mapping.relevance_scores
        ):
            if tax in judge_scores_dict:
                model_scores.append(model_score)
                judge_scores.append(judge_scores_dict[tax])
                taxonomies.append(tax)
        
        if model_scores and judge_scores:
            result = MappingEvaluationResult(
                tagset=mapping.tagset,
                model_scores=model_scores,
                judge_scores=judge_scores,
                taxonomies=taxonomies
            )
            results.append(result)
            
            logger.info(
                f"    MAE: {result.mae:.2f}, Kappa: {result.kappa:.2f}, "
                f"nDCG@3: {result.ndcg_3:.2f}, P@3: {result.precision_3:.2f}"
            )
    
    return results


def print_evaluation_summary(results: list[MappingEvaluationResult]):
    """Print aggregate evaluation metrics."""
    if not results:
        print("No evaluation results.")
        return
    
    avg_mae = sum(r.mae for r in results) / len(results)
    avg_kappa = sum(r.kappa for r in results) / len(results)
    avg_ndcg_3 = sum(r.ndcg_3 for r in results) / len(results)
    avg_precision_3 = sum(r.precision_3 for r in results) / len(results)
    
    print(f"\n{'=' * 70}")
    print(f"  LLM Judge Evaluation Summary ({len(results)} mappings)")
    print(f"{'=' * 70}\n")
    print(f"  Mean Absolute Error (MAE):          {avg_mae:.3f}  (lower is better)")
    print(f"  Quadratic Weighted Kappa:           {avg_kappa:.3f}  (higher is better, max 1.0)")
    print(f"  nDCG@3:                             {avg_ndcg_3:.3f}  (higher is better, max 1.0)")
    print(f"  Precision@3 (score ≥ 3):            {avg_precision_3:.3f}  (higher is better, max 1.0)")
    print(f"\n{'=' * 70}\n")


def save_evaluation_results(
    results: list[MappingEvaluationResult],
    path: str = "tagset_evaluation.json"
):
    """Save evaluation results to JSON."""
    data = {
        "summary": {
            "num_evaluated": len(results),
            "avg_mae": sum(r.mae for r in results) / len(results) if results else 0,
            "avg_kappa": sum(r.kappa for r in results) / len(results) if results else 0,
            "avg_ndcg_3": sum(r.ndcg_3 for r in results) / len(results) if results else 0,
            "avg_precision_3": sum(r.precision_3 for r in results) / len(results) if results else 0,
        },
        "results": [r.to_dict() for r in results]
    }
    
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved evaluation results → {path}")
