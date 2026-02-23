"""
4-Level Grocery Product Taxonomy.

Hierarchy: Department → Category → Subcategory → Product Type

Used by the cross-vertical mapper (Phase 4) to translate restaurant
preference signals into grocery product affinities.
"""

from __future__ import annotations

GROCERY_TAXONOMY: dict[str, dict[str, dict[str, list[str]]]] = {
    "Produce": {
        "Fresh Fruits": {
            "Citrus Fruits": ["Oranges", "Lemons", "Limes", "Grapefruits"],
            "Berries": ["Strawberries", "Blueberries", "Raspberries", "Blackberries"],
            "Tropical Fruits": ["Bananas", "Mangoes", "Pineapples", "Avocados"],
            "Apples & Pears": ["Gala Apples", "Fuji Apples", "Green Apples", "Pears"],
        },
        "Fresh Vegetables": {
            "Leafy Greens": ["Spinach", "Kale", "Romaine Lettuce", "Arugula", "Mixed Greens"],
            "Root Vegetables": ["Carrots", "Potatoes", "Sweet Potatoes", "Onions", "Garlic"],
            "Peppers & Tomatoes": ["Bell Peppers", "Jalapeños", "Habaneros", "Roma Tomatoes", "Cherry Tomatoes"],
            "Cruciferous": ["Broccoli", "Cauliflower", "Brussels Sprouts", "Cabbage"],
        },
        "Fresh Herbs": {
            "Cooking Herbs": ["Basil", "Cilantro", "Parsley", "Rosemary", "Thyme", "Mint"],
            "Specialty Herbs": ["Lemongrass", "Thai Basil", "Dill", "Chives"],
            "Indian Fresh Produce": ["Fresh Green Chilies", "Fresh Curry Leaves", "Fresh Coriander", "Fresh Mint Leaves", "Ginger Root", "Drumstick (Moringa)"],
        },
    },
    "Dairy & Eggs": {
        "Milk": {
            "Regular Milk": ["Whole Milk", "2% Milk", "Skim Milk"],
            "Plant-Based Milk": ["Almond Milk", "Oat Milk", "Soy Milk", "Coconut Milk"],
        },
        "Cheese": {
            "Hard Cheese": ["Cheddar", "Parmesan", "Gouda", "Swiss"],
            "Soft Cheese": ["Mozzarella", "Brie", "Cream Cheese", "Goat Cheese", "Feta"],
            "Vegan Cheese": ["Vegan Cheddar Shreds", "Vegan Mozzarella", "Cashew Cheese"],
        },
        "Yogurt": {
            "Regular Yogurt": ["Greek Yogurt", "Plain Yogurt", "Flavored Yogurt"],
            "Plant-Based Yogurt": ["Coconut Yogurt", "Almond Yogurt", "Oat Yogurt"],
            "Indian Dairy": ["Paneer", "Fresh Curd (Dahi)", "Buttermilk (Chaas)", "Khoya (Mawa)"],
        },
        "Eggs": {
            "Chicken Eggs": ["Large Eggs", "Organic Free-Range Eggs", "Cage-Free Eggs"],
            "Egg Alternatives": ["Liquid Egg Whites", "Vegan Egg Substitute"],
        },
    },
    "Meat & Seafood": {
        "Poultry": {
            "Chicken": ["Chicken Breast", "Chicken Thighs", "Whole Chicken", "Ground Chicken", "Chicken Drumsticks", "Chicken Curry Cut"],
            "Turkey": ["Ground Turkey", "Turkey Breast", "Turkey Sausage"],
        },
        "Red Meat": {
            "Beef": ["Ground Beef", "Ribeye Steak", "Sirloin", "Beef Chuck Roast"],
            "Pork": ["Pork Chops", "Bacon", "Pork Tenderloin", "Ground Pork"],
            "Lamb": ["Lamb Chops", "Ground Lamb", "Lamb Shoulder", "Goat Curry Cut", "Goat Boneless"],
        },
        "Seafood": {
            "Fish": ["Salmon Fillet", "Tuna Steak", "Cod Fillet", "Tilapia"],
            "Shellfish": ["Shrimp", "Crab", "Lobster Tail", "Scallops", "Mussels"],
        },
        "Plant-Based Meat": {
            "Burger Alternatives": ["Beyond Burger", "Impossible Burger", "Black Bean Burger"],
            "Other Alternatives": ["Plant-Based Sausage", "Tofu", "Tempeh", "Seitan"],
        },
    },
    "Bakery & Bread": {
        "Bread": {
            "Sliced Bread": ["White Bread", "Whole Wheat Bread", "Sourdough", "Rye Bread"],
            "Specialty Bread": ["Ciabatta", "Baguette", "Naan", "Pita Bread", "Tortillas"],
            "Gluten-Free Bread": ["GF White Bread", "GF Multigrain", "Rice Bread"],
        },
        "Baked Goods": {
            "Sweet Baked": ["Croissants", "Muffins", "Cinnamon Rolls", "Donuts"],
            "Savory Baked": ["Bagels", "English Muffins", "Pretzel Rolls"],
        },
    },
    "Pantry & Dry Goods": {
        "Grains & Pasta": {
            "Rice": ["White Rice", "Brown Rice", "Jasmine Rice", "Basmati Rice", "Sushi Rice", "Seeraga Samba Rice", "Basmati Rice Bag (5 kg)", "Aged Basmati Rice Bag (10 kg)"],
            "Pasta": ["Spaghetti", "Penne", "Fettuccine", "Rice Noodles", "Udon Noodles"],
            "Other Grains": ["Quinoa", "Couscous", "Oats", "Barley"],
            "Indian Lentils & Dals": [
                "Toor Dal", "Chana Dal", "Moong Dal", "Urad Dal", "Masoor Dal",
                "Rajma (Kidney Beans)", "Kabuli Chana (White Chickpeas)",
            ],
        },
        "Canned & Jarred": {
            "Canned Vegetables": ["Diced Tomatoes", "Corn", "Black Beans", "Chickpeas", "Coconut Cream"],
            "Canned Proteins": ["Canned Tuna", "Canned Chicken", "Canned Salmon"],
            "Sauces & Pastes": ["Tomato Sauce", "Marinara", "Curry Paste", "Salsa", "Pesto"],
            "Indian Ready Pastes": [
                "Biryani Paste", "Butter Chicken Sauce", "Tikka Masala Sauce",
                "Tandoori Paste", "Korma Paste",
            ],
        },
        "Oils & Vinegars": {
            "Cooking Oils": ["Olive Oil", "Coconut Oil", "Sesame Oil", "Avocado Oil", "Vegetable Oil"],
            "Indian Cooking Fats": ["Ghee", "Mustard Oil", "Groundnut Oil"],
            "Vinegars": ["Balsamic Vinegar", "Apple Cider Vinegar", "Rice Vinegar", "Red Wine Vinegar"],
        },
        "Baking Supplies": {
            "Flour & Sugar": ["All-Purpose Flour", "Almond Flour", "Sugar", "Brown Sugar", "Coconut Sugar"],
            "Indian Flours": ["Atta (Whole Wheat Flour)", "Besan (Chickpea Flour)", "Rice Flour", "Rava (Semolina)"],
            "Baking Essentials": ["Baking Powder", "Baking Soda", "Vanilla Extract", "Chocolate Chips"],
        },
    },
    "Spices & Condiments": {
        "Spices": {
            "Ground Spices": ["Cumin", "Paprika", "Turmeric", "Chili Powder", "Cinnamon", "Garlic Powder"],
            "Whole Spices": ["Black Peppercorns", "Coriander Seeds", "Red Pepper Flakes", "Bay Leaves"],
            "Spice Blends": ["Taco Seasoning", "Italian Seasoning", "Garam Masala", "Chinese Five Spice", "Everything Bagel Seasoning"],
            "Indian Spices": [
                "Biryani Masala", "Kashmiri Red Chili Powder", "Coriander Powder",
                "Cumin Seeds", "Mustard Seeds", "Fenugreek Seeds", "Cardamom Pods",
                "Cloves", "Star Anise", "Fennel Seeds", "Asafoetida (Hing)",
                "Curry Leaves", "Shah Jeera (Caraway)", "Saffron Strands",
            ],
        },
        "Condiments": {
            "Hot Sauces": ["Sriracha", "Tabasco", "Frank's Red Hot", "Cholula", "Sambal Oelek"],
            "Asian Sauces": ["Soy Sauce", "Fish Sauce", "Hoisin Sauce", "Oyster Sauce", "Teriyaki Sauce"],
            "Western Sauces": ["Ketchup", "Mustard", "Mayo", "BBQ Sauce", "Ranch Dressing"],
            "Specialty": ["Tahini", "Hummus", "Guacamole", "Chimichurri"],
            "Indian Condiments": [
                "Mango Pickle (Avakaya)", "Lime Pickle", "Mint Chutney",
                "Tamarind Chutney", "Raita Mix", "Mirchi Ka Salan Paste",
                "Ginger Garlic Paste", "Green Chili Paste",
            ],
        },
    },
    "Frozen Foods": {
        "Frozen Meals": {
            "Frozen Entrees": ["Frozen Pizza", "Frozen Burritos", "Frozen Stir-Fry", "Frozen Pasta Meals"],
            "Frozen Appetizers": ["Frozen Dumplings", "Frozen Spring Rolls", "Frozen Samosas", "Mozzarella Sticks"],
            "Frozen Indian Meals": ["Frozen Biryani", "Frozen Chicken Tikka", "Frozen Naan", "Frozen Paratha", "Frozen Kebabs"],
        },
        "Frozen Proteins": {
            "Frozen Meat": ["Frozen Chicken Breasts", "Frozen Burger Patties", "Frozen Meatballs"],
            "Frozen Seafood": ["Frozen Shrimp", "Frozen Salmon", "Frozen Fish Sticks"],
            "Frozen Plant-Based": ["Frozen Veggie Burgers", "Frozen Edamame", "Frozen Tofu"],
        },
        "Frozen Vegetables & Fruits": {
            "Frozen Vegetables": ["Frozen Broccoli", "Frozen Mixed Veggies", "Frozen Corn", "Frozen Peas"],
            "Frozen Fruits": ["Frozen Berries", "Frozen Mango", "Frozen Açaí", "Frozen Banana"],
        },
    },
    "Beverages": {
        "Water & Juice": {
            "Water": ["Spring Water", "Sparkling Water", "Coconut Water"],
            "Juice": ["Orange Juice", "Apple Juice", "Cranberry Juice", "Green Juice"],
        },
        "Coffee & Tea": {
            "Coffee": ["Ground Coffee", "Coffee Beans", "Instant Coffee", "Cold Brew"],
            "Tea": ["Green Tea", "Black Tea", "Herbal Tea", "Chai Tea", "Matcha Powder", "Masala Chai", "Cardamom Tea"],
        },
        "Soft Drinks": {
            "Sodas": ["Cola", "Ginger Ale", "Lemon-Lime Soda", "Root Beer"],
            "Energy & Sports": ["Energy Drinks", "Sports Drinks", "Electrolyte Water"],
        },
    },
    "Snacks": {
        "Chips & Crackers": {
            "Chips": ["Potato Chips", "Tortilla Chips", "Veggie Chips", "Pita Chips"],
            "Crackers": ["Wheat Crackers", "Rice Crackers", "Graham Crackers", "GF Crackers"],
            "Indian Snacks": ["Murukku", "Mixture (Chivda)", "Banana Chips", "Boondi", "Sev", "Papad"],
        },
        "Nuts & Trail Mix": {
            "Nuts": ["Almonds", "Cashews", "Walnuts", "Peanuts", "Pistachios"],
            "Trail Mix": ["Classic Trail Mix", "Tropical Trail Mix", "Protein Trail Mix"],
        },
        "Sweet Snacks": {
            "Chocolate": ["Dark Chocolate", "Milk Chocolate", "Vegan Chocolate"],
            "Bars": ["Granola Bars", "Protein Bars", "Energy Bars", "Fruit Bars"],
        },
    },
}


# ── Utility helpers ──────────────────────────────────────────────────

def get_taxonomy_flat() -> list[dict[str, str]]:
    """Flatten the taxonomy into a list of dicts for easy searching."""
    items: list[dict[str, str]] = []
    for dept, categories in GROCERY_TAXONOMY.items():
        for category, subcategories in categories.items():
            for subcategory, products in subcategories.items():
                for product in products:
                    items.append({
                        "department": dept,
                        "category": category,
                        "subcategory": subcategory,
                        "product": product,
                        "full_path": f"{dept} > {category} > {subcategory} > {product}",
                    })
    return items


def get_taxonomy_summary() -> str:
    """Human-readable summary suitable for inclusion in LLM prompts."""
    lines: list[str] = []
    for dept, categories in GROCERY_TAXONOMY.items():
        lines.append(f"\n## {dept}")
        for category, subcategories in categories.items():
            lines.append(f"  ### {category}")
            for subcategory, products in subcategories.items():
                lines.append(f"    - {subcategory}: {', '.join(products)}")
    return "\n".join(lines)


def get_departments() -> list[str]:
    """Return all top-level department names."""
    return list(GROCERY_TAXONOMY.keys())


def get_all_products() -> list[str]:
    """Return a flat list of every product name in the taxonomy."""
    products: list[str] = []
    for dept in GROCERY_TAXONOMY.values():
        for cat in dept.values():
            for subcat in cat.values():
                products.extend(subcat)
    return products
