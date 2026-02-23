"""Pydantic schemas for restaurant order data."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class OrderItem(BaseModel):
    """A single item within a restaurant order."""

    item_name: str
    restaurant_name: str
    cuisine_type: str
    price: float
    customizations: list[str] = Field(default_factory=list)
    quantity: int = 1


class RestaurantOrder(BaseModel):
    """A complete restaurant order placed by a user."""

    order_id: str
    user_id: str
    restaurant_name: str
    cuisine_type: str
    items: list[OrderItem]
    order_date: datetime
    total_amount: float


class UserOrderHistory(BaseModel):
    """Full order history for a single user."""

    user_id: str
    user_name: str
    orders: list[RestaurantOrder]
