"""
Tagset-based models for DoorDash-style cross-vertical recommendations.

Tagsets are tuples of (dish_tag, cuisine_tag, dietary_tag) extracted from
restaurant orders. This approach follows DoorDash's methodology for mapping
restaurant preferences to grocery taxonomies.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class TagSet(BaseModel):
    """A tuple of tags representing a specific food preference signal.
    
    Example: ('Burger', 'American Traditional', None)
             ('Soup', None, 'Vegetarian')
    """
    
    dish_tag: Optional[str] = None
    cuisine_tag: Optional[str] = None
    dietary_tag: Optional[str] = None
    
    def __hash__(self) -> int:
        """Make TagSet hashable for use in sets and dicts."""
        return hash((self.dish_tag, self.cuisine_tag, self.dietary_tag))
    
    def __eq__(self, other: object) -> bool:
        """Check equality for deduplication."""
        if not isinstance(other, TagSet):
            return False
        return (
            self.dish_tag == other.dish_tag
            and self.cuisine_tag == other.cuisine_tag
            and self.dietary_tag == other.dietary_tag
        )
    
    def to_string(self) -> str:
        """Convert to readable string for embeddings."""
        parts = []
        if self.dish_tag:
            parts.append(f"dish: {self.dish_tag}")
        if self.cuisine_tag:
            parts.append(f"cuisine: {self.cuisine_tag}")
        if self.dietary_tag:
            parts.append(f"dietary: {self.dietary_tag}")
        return ", ".join(parts) if parts else "unknown"
    
    def to_tuple(self) -> tuple:
        """Convert to tuple for JSON serialization."""
        return (self.dish_tag, self.cuisine_tag, self.dietary_tag)


class OrderItemTag(BaseModel):
    """Tagged restaurant order item with recency information."""
    
    order_item_id: str
    item_name: str
    dish_tags: list[str] = Field(default_factory=list)
    dietary_tags: list[str] = Field(default_factory=list)
    store_cuisine_tags: list[str] = Field(default_factory=list)
    days_ago_ordered: int
    order_date: datetime


class UserTaggedOrderHistory(BaseModel):
    """Six-month order history with extracted tags for each item."""
    
    user_id: str
    user_name: str
    tagged_items: list[OrderItemTag]
    
    def get_tagsets(self) -> list[tuple[TagSet, int]]:
        """Generate all tagsets with recency (days ago)."""
        tagsets: list[tuple[TagSet, int]] = []
        
        for item in self.tagged_items:
            # Generate combinations: dish + cuisine, dish + dietary, etc.
            
            # Dish + Cuisine combinations
            for dish_tag in item.dish_tags:
                for cuisine_tag in item.store_cuisine_tags:
                    tagsets.append((
                        TagSet(
                            dish_tag=dish_tag,
                            cuisine_tag=cuisine_tag,
                            dietary_tag=None
                        ),
                        item.days_ago_ordered
                    ))
            
            # Dish + Dietary combinations
            for dish_tag in item.dish_tags:
                for dietary_tag in item.dietary_tags:
                    tagsets.append((
                        TagSet(
                            dish_tag=dish_tag,
                            cuisine_tag=None,
                            dietary_tag=dietary_tag
                        ),
                        item.days_ago_ordered
                    ))
            
            # Dish-only tags
            for dish_tag in item.dish_tags:
                tagsets.append((
                    TagSet(
                        dish_tag=dish_tag,
                        cuisine_tag=None,
                        dietary_tag=None
                    ),
                    item.days_ago_ordered
                ))
            
            # Cuisine + Dietary combinations
            for cuisine_tag in item.store_cuisine_tags:
                for dietary_tag in item.dietary_tags:
                    tagsets.append((
                        TagSet(
                            dish_tag=None,
                            cuisine_tag=cuisine_tag,
                            dietary_tag=dietary_tag
                        ),
                        item.days_ago_ordered
                    ))
        
        return tagsets


class TaxonomyCandidate(BaseModel):
    """A taxonomy node that could match a tagset."""
    
    department: str
    category: str
    subcategory: str
    similarity_score: float
    embedding_id: str


class TagsetTaxonomyMapping(BaseModel):
    """Mapping from a tagset to relevant taxonomy nodes with LLM relevance scores.
    
    This is the core output of the RAG-based mapping step.
    """
    
    tagset: TagSet
    candidates: list[TaxonomyCandidate]  # Top K from vector search
    selected_taxonomies: list[str]  # Subcategory names selected by LLM
    relevance_scores: list[int] = Field(
        default_factory=list,
        description="LLM-assigned scores 1-5, where 5=most relevant"
    )
    
    business_vertical_id: int = 100  # Grocery=100, Restaurant=68


class TagSetScore(BaseModel):
    """Scored tagset with frequency and recency signals."""
    
    tagset: TagSet
    frequency_score: float
    recency_score: float
    combined_score: float
    count: int
    most_recent_days_ago: int


class UserTaxonomyRecommendations(BaseModel):
    """Final taxonomy recommendations for a user based on scored tagsets."""
    
    user_id: str
    user_name: str
    business_vertical_id: int = 100
    top_tagsets: list[TagSetScore]
    recommended_taxonomies: list[str]  # Sorted by final score
    taxonomy_scores: dict[str, float] = Field(default_factory=dict)
