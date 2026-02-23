"""
Synthetic restaurant order generator.

Creates realistic, diverse user personas with distinct ordering patterns
so the LLM has meaningful signals to extract preferences from.
"""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timedelta

from faker import Faker

from app.core.config import settings
from app.models.orders import OrderItem, RestaurantOrder, UserOrderHistory

fake = Faker()

# ── Restaurant & Menu Catalogue ──────────────────────────────────────

RESTAURANTS: dict[str, dict] = {
    "Thai": {
        "names": ["Thai Basil Kitchen", "Pad Thai Palace", "Bangkok Street Eats", "Siam Garden"],
        "items": [
            ("Pad Thai with Shrimp", 14.99, ["Extra spicy", "No peanuts", "Add extra shrimp"]),
            ("Green Curry with Chicken", 13.99, ["Mild", "Medium", "Extra spicy", "With tofu instead"]),
            ("Tom Yum Soup", 11.99, ["Extra hot", "With shrimp", "Vegetarian"]),
            ("Massaman Curry with Beef", 15.99, ["Mild", "Medium", "Extra potatoes"]),
            ("Mango Sticky Rice", 8.99, ["Extra mango", "No coconut cream"]),
            ("Papaya Salad", 10.99, ["Extra spicy", "No fish sauce", "Vegan"]),
            ("Basil Fried Rice with Tofu", 12.99, ["Extra basil", "Add egg", "No egg"]),
            ("Crispy Spring Rolls", 7.99, ["Vegetable", "Pork", "Shrimp"]),
            ("Drunken Noodles with Chicken", 13.99, ["Extra spicy", "With beef instead", "Gluten-free rice noodles"]),
            ("Coconut Soup (Tom Kha)", 12.99, ["With chicken", "With shrimp", "Vegan with tofu"]),
        ],
    },
    "Mexican": {
        "names": ["El Taco Loco", "Casa de Burritos", "Salsa Verde Cantina", "Chipotle Fresh Mex"],
        "items": [
            ("Carne Asada Burrito", 13.99, ["No sour cream", "Extra guacamole", "Add jalapeños"]),
            ("Chicken Quesadilla", 11.99, ["Extra cheese", "With pico de gallo", "Gluten-free tortilla"]),
            ("Fish Tacos (3 pcs)", 14.99, ["Grilled", "Fried", "Extra lime", "No cabbage"]),
            ("Veggie Bowl with Black Beans", 12.99, ["No cheese", "Extra avocado", "Vegan"]),
            ("Carnitas Nachos", 15.99, ["Extra jalapeños", "No sour cream", "Add beans"]),
            ("Shrimp Fajitas", 16.99, ["Extra peppers", "Mild", "Spicy"]),
            ("Cheese Enchiladas", 12.99, ["Red sauce", "Green sauce", "Extra cheese"]),
            ("Churros with Chocolate Sauce", 6.99, ["Extra cinnamon", "Caramel instead"]),
            ("Impossible Meat Tacos", 13.99, ["Vegan cheese", "No dairy", "Extra salsa"]),
            ("Elote (Street Corn)", 5.99, ["Extra chili powder", "No mayo", "Vegan version"]),
        ],
    },
    "Japanese": {
        "names": ["Sakura Sushi Bar", "Tokyo Ramen House", "Zen Japanese Kitchen", "Izakaya Nights"],
        "items": [
            ("Salmon Sashimi (12 pcs)", 18.99, ["Extra wasabi", "No ginger", "With soy sauce"]),
            ("Tonkotsu Ramen", 15.99, ["Extra chashu pork", "Soft egg", "Extra noodles", "Spicy"]),
            ("California Roll (8 pcs)", 12.99, ["No avocado", "Extra crab", "With spicy mayo"]),
            ("Chicken Katsu Curry", 14.99, ["Extra rice", "Mild", "Spicy"]),
            ("Edamame", 5.99, ["Extra salt", "Spicy garlic"]),
            ("Vegetable Tempura", 11.99, ["With udon", "Extra dipping sauce"]),
            ("Spicy Tuna Roll", 13.99, ["Extra spicy", "Soy paper instead", "No mayo"]),
            ("Miso Soup", 4.99, ["Extra tofu", "With seaweed"]),
            ("Teriyaki Salmon Bowl", 16.99, ["Brown rice", "Extra vegetables", "No teriyaki sauce"]),
            ("Gyoza (Pork Dumplings)", 8.99, ["Pan-fried", "Steamed", "Vegetable filling"]),
        ],
    },
    "Indian": {
        "names": [
            "Tandoori Nights", "Curry House Express", "Spice of India", "Mumbai Masala",
            "Hyderabadi Biryani House", "Paradise Biryani", "Bawarchi Restaurant",
        ],
        "items": [
            ("Chicken Tikka Masala", 15.99, ["Extra creamy", "Mild", "Spicy", "With naan"]),
            ("Palak Paneer", 13.99, ["Extra paneer", "Vegan (no paneer, add tofu)", "Spicy"]),
            ("Lamb Biryani", 17.99, ["Extra raita", "Mild", "With boiled egg"]),
            ("Garlic Naan (2 pcs)", 4.99, ["Plain", "Butter naan", "Gluten-free option"]),
            ("Samosa (3 pcs)", 6.99, ["Vegetable", "Chicken", "Extra chutney"]),
            ("Chana Masala", 12.99, ["Vegan", "Extra spicy", "With rice"]),
            ("Butter Chicken", 15.99, ["Mild", "Medium", "Extra butter sauce"]),
            ("Aloo Gobi", 11.99, ["Extra potatoes", "Spicy", "With roti"]),
            ("Mango Lassi", 5.99, ["Sweet", "No sugar", "With rose water"]),
            ("Dal Tadka", 10.99, ["Extra ghee", "Vegan (no ghee)", "With jeera rice"]),
            # ── Biryani & Non-Veg Specials ────────────────────────────
            ("Chicken Fry Piece Biryani", 16.99, ["Extra spicy", "With raita", "With mirchi ka salan", "Extra chicken"]),
            ("Chicken 65 Biryani", 17.99, ["Extra spicy", "With raita", "With boiled egg", "Extra crispy chicken"]),
            ("Goat Boneless Biryani", 19.99, ["Extra spicy", "With raita", "With salan", "Mild"]),
            ("Mutton Dum Biryani", 19.99, ["Extra raita", "With mirchi ka salan", "Extra spicy", "With boiled egg"]),
            ("Chicken Dum Biryani", 15.99, ["With raita", "With salan", "Extra spicy", "Mild"]),
            ("Egg Biryani", 13.99, ["Extra eggs", "With raita", "Spicy"]),
            ("Tandoori Chicken", 14.99, ["Extra spicy", "With mint chutney", "Half plate", "Full plate"]),
            ("Chicken 65", 12.99, ["Extra spicy", "With onion rings", "Dry", "With gravy"]),
            ("Apollo Fish", 13.99, ["Extra spicy", "With lemon", "Crispy"]),
            ("Mutton Curry with Rice", 17.99, ["Extra spicy", "With roti", "With jeera rice"]),
            ("Paneer Biryani", 14.99, ["With raita", "Extra paneer", "Spicy"]),
            ("Hyderabadi Haleem", 13.99, ["Extra ghee", "With lemon", "With onions"]),
        ],
    },
    "Italian": {
        "names": ["Bella Pasta", "Nonna's Kitchen", "Roma Pizza & Pasta", "Trattoria Milano"],
        "items": [
            ("Margherita Pizza", 14.99, ["Extra mozzarella", "Gluten-free crust", "Add basil"]),
            ("Spaghetti Bolognese", 13.99, ["Extra meat sauce", "With garlic bread", "Whole wheat pasta"]),
            ("Chicken Parmesan", 16.99, ["Extra cheese", "With spaghetti", "Gluten-free"]),
            ("Caesar Salad", 10.99, ["No croutons", "Add grilled chicken", "Vegan dressing"]),
            ("Fettuccine Alfredo", 14.99, ["Add shrimp", "With broccoli", "Light sauce"]),
            ("Bruschetta", 8.99, ["Extra tomatoes", "With mozzarella", "Gluten-free bread"]),
            ("Tiramisu", 9.99, ["Extra espresso", "No alcohol"]),
            ("Mushroom Risotto", 15.99, ["Vegan (no parmesan)", "Extra mushrooms", "With truffle oil"]),
            ("Caprese Salad", 11.99, ["Extra balsamic", "Buffalo mozzarella"]),
            ("Penne Arrabbiata", 12.99, ["Extra spicy", "Add chicken", "Gluten-free penne"]),
        ],
    },
    "American": {
        "names": ["Burger Barn", "The Grill House", "Classic American Diner", "Smokehouse BBQ"],
        "items": [
            ("Classic Cheeseburger", 12.99, ["No pickles", "Extra cheese", "Add bacon", "Lettuce wrap (no bun)"]),
            ("BBQ Pulled Pork Sandwich", 14.99, ["Extra coleslaw", "Spicy BBQ", "Gluten-free bun"]),
            ("Grilled Chicken Caesar Wrap", 11.99, ["No croutons", "Extra dressing", "Whole wheat wrap"]),
            ("Buffalo Wings (12 pcs)", 13.99, ["Mild", "Medium", "Extra hot", "Ranch dip", "Blue cheese"]),
            ("Beyond Burger (Plant-Based)", 14.99, ["Vegan cheese", "No mayo", "Add avocado"]),
            ("Mac and Cheese", 10.99, ["Add bacon", "Extra creamy", "With jalapeños"]),
            ("Fish and Chips", 15.99, ["Extra tartar sauce", "Grilled instead of fried"]),
            ("Loaded Fries", 9.99, ["With cheese", "With chili", "Truffle fries"]),
            ("Cobb Salad", 12.99, ["No bacon", "No egg", "Extra avocado", "Vegan"]),
            ("Smoked Brisket Plate", 18.99, ["Extra sauce", "With cornbread", "Spicy rub"]),
        ],
    },
    "Chinese": {
        "names": ["Golden Dragon", "Wok & Roll", "Szechuan Palace", "Dim Sum Garden"],
        "items": [
            ("Kung Pao Chicken", 13.99, ["Extra spicy", "No peanuts", "With brown rice"]),
            ("Vegetable Lo Mein", 11.99, ["Add chicken", "Add shrimp", "Extra vegetables"]),
            ("Mapo Tofu", 12.99, ["Extra spicy", "Mild", "Vegan (no pork)"]),
            ("Peking Duck", 22.99, ["With pancakes", "Extra hoisin sauce"]),
            ("Shrimp Fried Rice", 13.99, ["No egg", "Extra shrimp", "Brown rice"]),
            ("Dim Sum Platter", 16.99, ["Steamed", "Fried", "Vegetarian selection"]),
            ("Hot and Sour Soup", 8.99, ["Extra spicy", "No tofu", "Vegetarian"]),
            ("General Tso's Chicken", 14.99, ["Extra crispy", "Mild", "With steamed rice"]),
            ("Scallion Pancakes", 7.99, ["Extra dipping sauce", "Crispy"]),
            ("Dan Dan Noodles", 12.99, ["Extra spicy", "No pork", "Vegan"]),
        ],
    },
    "Mediterranean": {
        "names": ["Olive & Vine", "Mediterranean Grill", "Pita Paradise", "The Hummus Bar"],
        "items": [
            ("Chicken Shawarma Plate", 14.99, ["Extra tahini", "With hummus", "Spicy"]),
            ("Falafel Wrap", 11.99, ["Extra falafel", "No tahini", "Vegan", "Gluten-free wrap"]),
            ("Lamb Kofta Kebab", 16.99, ["With rice", "With pita", "Extra yogurt sauce"]),
            ("Hummus with Pita", 8.99, ["Extra pita", "With veggies", "Spicy hummus"]),
            ("Greek Salad", 10.99, ["Extra feta", "No olives", "Add grilled chicken"]),
            ("Grilled Salmon with Couscous", 18.99, ["Extra lemon", "With vegetables"]),
            ("Baba Ganoush", 8.99, ["Extra smoky", "With pita chips"]),
            ("Stuffed Grape Leaves", 9.99, ["With yogurt dip", "Vegan"]),
            ("Shakshuka", 12.99, ["Extra spicy", "With feta", "No bread"]),
            ("Baklava (3 pcs)", 7.99, ["Extra honey", "Pistachio", "Walnut"]),
        ],
    },
    "Korean": {
        "names": ["Seoul Kitchen", "K-BBQ House", "Kimchi Corner", "Bibimbap Bowl"],
        "items": [
            ("Bibimbap with Beef", 14.99, ["Extra gochujang", "Vegetarian", "With fried egg"]),
            ("Korean Fried Chicken", 13.99, ["Soy garlic", "Spicy", "Half and half"]),
            ("Bulgogi Bowl", 15.99, ["Extra rice", "With kimchi", "Lettuce wraps"]),
            ("Kimchi Jjigae (Stew)", 13.99, ["Extra spicy", "With tofu", "With pork"]),
            ("Japchae (Glass Noodles)", 12.99, ["Vegetarian", "With beef", "Extra vegetables"]),
            ("Tteokbokki (Spicy Rice Cakes)", 10.99, ["Extra spicy", "With cheese", "Add fish cakes"]),
            ("Korean BBQ Tacos", 12.99, ["Beef", "Pork", "Tofu", "Extra pickled radish"]),
            ("Mandoo (Dumplings)", 8.99, ["Steamed", "Pan-fried", "Kimchi filling"]),
            ("Sundubu Jjigae (Soft Tofu Stew)", 13.99, ["Seafood", "Vegetable", "Extra spicy"]),
            ("Hotteok (Sweet Pancake)", 6.99, ["With honey", "With cinnamon"]),
        ],
    },
    "Vegan": {
        "names": ["Green Leaf Cafe", "Plant Power Kitchen", "The Vegan Spot", "Roots & Seeds"],
        "items": [
            ("Impossible Burger with Vegan Cheese", 15.99, ["GF bun", "Extra patty", "Add avocado"]),
            ("Açaí Bowl", 12.99, ["Extra granola", "Add peanut butter", "No banana"]),
            ("Cauliflower Buffalo Wings", 11.99, ["Extra spicy", "Ranch dip", "Blue cheese (vegan)"]),
            ("Quinoa Power Bowl", 13.99, ["Add tofu", "Extra avocado", "No dressing"]),
            ("Vegan Mac and Cheese", 12.99, ["Extra creamy", "Add broccoli", "GF pasta"]),
            ("Jackfruit Pulled Pork Sandwich", 13.99, ["Extra BBQ sauce", "GF bun", "With coleslaw"]),
            ("Kale Caesar Salad (Vegan)", 11.99, ["Add tempeh", "Extra dressing", "No croutons"]),
            ("Mushroom & Lentil Bolognese", 13.99, ["GF pasta", "Extra mushrooms", "With garlic bread"]),
            ("Sweet Potato Black Bean Tacos", 12.99, ["Extra salsa", "With guacamole", "No sour cream"]),
            ("Matcha Smoothie Bowl", 11.99, ["Extra matcha", "Add protein powder", "With coconut"]),
        ],
    },
}

# ── User Personas ────────────────────────────────────────────────────
# Each persona has weighted cuisine preferences and customisation tendencies.

USER_PERSONAS: list[dict] = [
    {
        "label": "health_conscious_vegan",
        "cuisine_weights": {"Vegan": 0.40, "Thai": 0.15, "Mediterranean": 0.20, "Japanese": 0.15, "Korean": 0.10},
        "customization_bias": ["Vegan", "No dairy", "No cheese", "Gluten-free", "Extra vegetables", "No egg"],
    },
    {
        "label": "spicy_food_lover",
        "cuisine_weights": {"Thai": 0.25, "Indian": 0.25, "Korean": 0.20, "Chinese": 0.15, "Mexican": 0.15},
        "customization_bias": ["Extra spicy", "Extra hot", "Add jalapeños", "Extra gochujang", "Spicy"],
    },
    {
        "label": "meat_and_bbq_fan",
        "cuisine_weights": {"American": 0.35, "Korean": 0.20, "Mexican": 0.20, "Chinese": 0.15, "Italian": 0.10},
        "customization_bias": ["Add bacon", "Extra meat", "Extra cheese", "Extra sauce", "With beef"],
    },
    {
        "label": "sushi_and_seafood",
        "cuisine_weights": {"Japanese": 0.40, "Thai": 0.15, "Mediterranean": 0.15, "Korean": 0.15, "Chinese": 0.15},
        "customization_bias": ["Extra wasabi", "With shrimp", "Add shrimp", "Extra fish", "Soy paper instead"],
    },
    {
        "label": "italian_comfort",
        "cuisine_weights": {"Italian": 0.40, "American": 0.20, "Mediterranean": 0.15, "Mexican": 0.15, "Indian": 0.10},
        "customization_bias": ["Extra cheese", "With garlic bread", "Extra mozzarella", "Extra creamy"],
    },
    {
        "label": "gluten_free_health",
        "cuisine_weights": {"Mediterranean": 0.25, "Thai": 0.20, "Japanese": 0.20, "Vegan": 0.20, "Indian": 0.15},
        "customization_bias": ["Gluten-free", "GF bun", "GF pasta", "No bread", "Lettuce wrap", "Brown rice"],
    },
    {
        "label": "asian_fusion_explorer",
        "cuisine_weights": {"Japanese": 0.20, "Thai": 0.20, "Chinese": 0.20, "Korean": 0.20, "Indian": 0.20},
        "customization_bias": ["Extra spicy", "With brown rice", "Extra vegetables", "Steamed"],
    },
    {
        "label": "indulgent_comfort_eater",
        "cuisine_weights": {"American": 0.30, "Italian": 0.25, "Mexican": 0.20, "Chinese": 0.15, "Korean": 0.10},
        "customization_bias": ["Extra cheese", "Add bacon", "Extra creamy", "Extra sauce", "With fries"],
    },
    {
        "label": "mediterranean_healthy",
        "cuisine_weights": {"Mediterranean": 0.35, "Italian": 0.20, "Indian": 0.15, "Vegan": 0.15, "Japanese": 0.15},
        "customization_bias": ["Extra hummus", "With vegetables", "Vegan", "Extra lemon", "No bread"],
    },
    {
        "label": "adventurous_foodie",
        "cuisine_weights": {
            "Korean": 0.15, "Thai": 0.15, "Japanese": 0.15, "Indian": 0.15,
            "Mexican": 0.10, "Chinese": 0.10, "Mediterranean": 0.10,
            "Vegan": 0.05, "Italian": 0.025, "American": 0.025,
        },
        "customization_bias": ["Extra spicy", "Extra everything", "Add avocado", "With kimchi"],
    },
    {
        "label": "indian_biryani_nonveg",
        "cuisine_weights": {"Indian": 0.70, "Chinese": 0.10, "Thai": 0.05, "Mediterranean": 0.05, "Korean": 0.05, "Mexican": 0.05},
        "customization_bias": [
            "Extra spicy", "With raita", "With mirchi ka salan", "Extra chicken",
            "With boiled egg", "Extra crispy chicken", "With salan", "Extra ghee",
            "With mint chutney", "With onion rings",
        ],
    },
]


# ── Helpers ──────────────────────────────────────────────────────────

def _pick_customizations(
    available: list[str],
    persona_bias: list[str],
    max_count: int = 3,
) -> list[str]:
    """Pick customisations biased toward the persona's preferences."""
    chosen: list[str] = []

    matching = [c for c in persona_bias if c in available]
    if matching and random.random() < 0.6:
        chosen.append(random.choice(matching))

    remaining = [c for c in available if c not in chosen]
    if remaining:
        extra = random.randint(0, min(max_count - len(chosen), len(remaining)))
        chosen.extend(random.sample(remaining, extra))

    return chosen


# ── Public API ───────────────────────────────────────────────────────

def generate_user_orders(
    user_id: str,
    user_name: str,
    persona: dict,
) -> UserOrderHistory:
    """Generate a full order history for one user given a persona."""
    cuisines = list(persona["cuisine_weights"].keys())
    weights = list(persona["cuisine_weights"].values())
    base_date = datetime.now() - timedelta(days=180)

    orders: list[RestaurantOrder] = []
    num_orders = random.randint(
        settings.MIN_ORDERS_PER_USER, settings.MAX_ORDERS_PER_USER,
    )

    for _ in range(num_orders):
        cuisine = random.choices(cuisines, weights=weights, k=1)[0]
        restaurant_data = RESTAURANTS[cuisine]
        restaurant_name = random.choice(restaurant_data["names"])

        num_items = random.randint(
            settings.MIN_ITEMS_PER_ORDER, settings.MAX_ITEMS_PER_ORDER,
        )
        menu_picks = random.sample(
            restaurant_data["items"],
            min(num_items, len(restaurant_data["items"])),
        )

        items: list[OrderItem] = []
        total = 0.0
        for item_name, price, avail_customs in menu_picks:
            customs = _pick_customizations(avail_customs, persona["customization_bias"])
            qty = random.choices([1, 2], weights=[0.85, 0.15], k=1)[0]
            items.append(OrderItem(
                item_name=item_name,
                restaurant_name=restaurant_name,
                cuisine_type=cuisine,
                price=price,
                customizations=customs,
                quantity=qty,
            ))
            total += price * qty

        order_date = base_date + timedelta(
            days=random.randint(0, 180),
            hours=random.randint(11, 21),
            minutes=random.randint(0, 59),
        )
        orders.append(RestaurantOrder(
            order_id=str(uuid.uuid4())[:8],
            user_id=user_id,
            restaurant_name=restaurant_name,
            cuisine_type=cuisine,
            items=items,
            order_date=order_date,
            total_amount=round(total, 2),
        ))

    orders.sort(key=lambda o: o.order_date)
    return UserOrderHistory(user_id=user_id, user_name=user_name, orders=orders)


def generate_all_users(num_users: int | None = None) -> list[UserOrderHistory]:
    """Generate order histories for *num_users* synthetic users.

    The last user is always **Gopi** with the ``indian_biryani_nonveg``
    persona so we have a known test user for Indian non-veg biryani
    recommendations.
    """
    n = num_users or settings.NUM_USERS
    users: list[UserOrderHistory] = []

    # Find the biryani persona index
    biryani_persona_idx = next(
        (i for i, p in enumerate(USER_PERSONAS) if p["label"] == "indian_biryani_nonveg"),
        len(USER_PERSONAS) - 1,
    )

    for i in range(n):
        uid = f"user_{i + 1:03d}"

        # Last user is always Gopi with the biryani persona
        if i == n - 1:
            name = "Gopi"
            persona = USER_PERSONAS[biryani_persona_idx]
        else:
            name = fake.name()
            persona = USER_PERSONAS[i % len(USER_PERSONAS)]

        users.append(generate_user_orders(uid, name, persona))
    return users


def get_persona_label(user_index: int) -> str:
    """Return the persona label for a given user index (0-based)."""
    return USER_PERSONAS[user_index % len(USER_PERSONAS)]["label"]
