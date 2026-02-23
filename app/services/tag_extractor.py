"""
Tag Extractor — Convert restaurant orders into tagged format.

Extracts dish tags, dietary tags, and cuisine tags from order items using LLM.
This creates the structured order history needed for the tagset-based approach.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from random import randint
from typing import Any

from app.core.llm_client import complete_json
from app.models.orders import UserOrderHistory
from app.models.tagsets import OrderItemTag, UserTaggedOrderHistory

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# Tag Extraction via LLM
# ══════════════════════════════════════════════════════════════════════

_TAG_EXTRACTION_SYSTEM_PROMPT = """\
You are a food tagging specialist for a recommendation system.

Your task: Given a list of restaurant order items, extract structured tags:
- DISH TAGS: Type of dish (e.g., Burger, Pizza, Soup, Salad, Biryani, Sushi)
- DIETARY TAGS: Dietary characteristics (e.g., Vegetarian, Vegan, Gluten-Free, Keto)
- CUISINE TAGS: Already provided per restaurant/store

RULES:
1. Dish tags should be general categories (not specific names)
2. Only include dietary tags if clearly applicable
3. One item may have multiple dish tags (e.g., "Chicken Caesar Salad" → ["Salad", "Chicken"])
4. Be consistent with tag naming
5. Return ONLY valid JSON
"""

_TAG_EXTRACTION_USER_PROMPT_TEMPLATE = """\
Extract dish and dietary tags for the following restaurant order items.

## Order Items
{items_json}

## Required Output Format
Return a JSON object:
{{
  "tagged_items": [
    {{
      "order_item_id": "item_id",
      "dish_tags": ["list of dish type tags"],
      "dietary_tags": ["list of dietary tags, empty if none apply"]
    }},
    ...
  ]
}}

Return ONLY valid JSON.
"""


def extract_tags_from_orders(
    user_history: UserOrderHistory,
    lookback_days: int = 180
) -> UserTaggedOrderHistory:
    """Extract tags from a user's order history.
    
    Parameters
    ----------
    user_history : UserOrderHistory
        User's complete order history
    lookback_days : int
        Only include orders from the last N days (default 180 = 6 months)
    
    Returns
    -------
    UserTaggedOrderHistory
        Tagged order history with dish/dietary/cuisine tags
    """
    logger.info(f"Extracting tags for {user_history.user_id}")
    
    # Filter to recent orders
    cutoff_date = datetime.now() - timedelta(days=lookback_days)
    recent_orders = [
        order for order in user_history.orders
        if order.order_date >= cutoff_date
    ]
    
    if not recent_orders:
        logger.warning(f"  No recent orders for {user_history.user_id}")
        return UserTaggedOrderHistory(
            user_id=user_history.user_id,
            user_name=user_history.user_name,
            tagged_items=[]
        )
    
    # Build items list for LLM
    items_for_llm = []
    item_id_map = {}
    
    for order in recent_orders:
        for item in order.items:
            item_id = f"{order.order_id}_{item.item_name}"
            items_for_llm.append({
                "order_item_id": item_id,
                "item_name": item.item_name,
                "cuisine_type": order.cuisine_type,
                "customizations": item.customizations
            })
            
            # Calculate days ago
            days_ago = (datetime.now() - order.order_date).days
            
            item_id_map[item_id] = {
                "item_name": item.item_name,
                "store_cuisine_tags": [order.cuisine_type] if order.cuisine_type else [],
                "days_ago_ordered": days_ago,
                "order_date": order.order_date
            }
    
    # Call LLM to extract tags
    items_json = json.dumps(items_for_llm, indent=2)
    prompt = _TAG_EXTRACTION_USER_PROMPT_TEMPLATE.format(items_json=items_json)
    
    try:
        raw: dict[str, Any] = complete_json(
            prompt,
            system_prompt=_TAG_EXTRACTION_SYSTEM_PROMPT,
            max_tokens=3000
        )
        
        tagged_items = []
        
        for item_data in raw.get("tagged_items", []):
            item_id = item_data.get("order_item_id")
            if item_id not in item_id_map:
                continue
            
            base_info = item_id_map[item_id]
            
            tagged_item = OrderItemTag(
                order_item_id=item_id,
                item_name=base_info["item_name"],
                dish_tags=item_data.get("dish_tags", []),
                dietary_tags=item_data.get("dietary_tags", []),
                store_cuisine_tags=base_info["store_cuisine_tags"],
                days_ago_ordered=base_info["days_ago_ordered"],
                order_date=base_info["order_date"]
            )
            tagged_items.append(tagged_item)
        
        logger.info(f"  ✓ Extracted tags for {len(tagged_items)} items")
        
        return UserTaggedOrderHistory(
            user_id=user_history.user_id,
            user_name=user_history.user_name,
            tagged_items=tagged_items
        )
    
    except Exception as e:
        logger.error(f"  ✗ Tag extraction failed: {e}")
        return UserTaggedOrderHistory(
            user_id=user_history.user_id,
            user_name=user_history.user_name,
            tagged_items=[]
        )


def extract_tags_batch(
    user_histories: list[UserOrderHistory],
    lookback_days: int = 180
) -> list[UserTaggedOrderHistory]:
    """Extract tags for multiple users."""
    results = []
    
    logger.info(f"Extracting tags for {len(user_histories)} users...")
    
    for i, history in enumerate(user_histories, 1):
        logger.info(f"Processing user {i}/{len(user_histories)}: {history.user_id}")
        tagged_history = extract_tags_from_orders(history, lookback_days)
        results.append(tagged_history)
    
    logger.info(f"✓ Tag extraction complete for {len(results)} users")
    return results


def save_tagged_histories(
    tagged_histories: list[UserTaggedOrderHistory],
    path: str = "tagged_order_histories.json"
):
    """Save tagged order histories to JSON."""
    data = {}
    
    for history in tagged_histories:
        data[history.user_id] = {
            "user_name": history.user_name,
            "tagged_items": [
                {
                    "order_item_id": item.order_item_id,
                    "item_name": item.item_name,
                    "dish_tags": item.dish_tags,
                    "dietary_tags": item.dietary_tags,
                    "store_cuisine_tags": item.store_cuisine_tags,
                    "days_ago_ordered": item.days_ago_ordered,
                    "order_date": item.order_date.isoformat()
                }
                for item in history.tagged_items
            ]
        }
    
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved tagged histories for {len(tagged_histories)} users → {path}")


def load_tagged_histories(
    path: str = "tagged_order_histories.json"
) -> list[UserTaggedOrderHistory]:
    """Load tagged order histories from JSON."""
    with open(path) as f:
        data = json.load(f)
    
    histories = []
    
    for user_id, user_data in data.items():
        tagged_items = []
        for item_data in user_data["tagged_items"]:
            tagged_items.append(OrderItemTag(
                order_item_id=item_data["order_item_id"],
                item_name=item_data["item_name"],
                dish_tags=item_data["dish_tags"],
                dietary_tags=item_data["dietary_tags"],
                store_cuisine_tags=item_data["store_cuisine_tags"],
                days_ago_ordered=item_data["days_ago_ordered"],
                order_date=datetime.fromisoformat(item_data["order_date"])
            ))
        
        histories.append(UserTaggedOrderHistory(
            user_id=user_id,
            user_name=user_data["user_name"],
            tagged_items=tagged_items
        ))
    
    logger.info(f"Loaded tagged histories for {len(histories)} users from {path}")
    return histories
