"""Sample data: three fictional shops of different sizes.

Prices and stock are illustrative, not real. Run:  python -m app.seed
The API keys below are DEV-ONLY. Never reuse them in a real deployment.
"""
import json

from .db import connect, hash_key, init_db

# (name, brand, category, unit, price, stock_qty, bulk_min_qty, bulk_price)
BUSINESSES = [
    {
        "id": "sharma_general",
        "name": "Sharma General Store",
        "type": "small neighbourhood grocery shop",
        "api_key": "dev-key-sharma",
        "info": {
            "hours": "8:00 AM to 9:00 PM, every day",
            "delivery": "Free home delivery within 3 km for orders above Rs 500; Rs 30 below that. Minimum order Rs 200.",
            "payment": "UPI, cash on delivery",
            "contact": "Call or WhatsApp the shop on the number shown on the shop board",
        },
        "products": [
            ("Amul Butter", "Amul", "dairy", "500 g", 285, 12, None, None),
            ("Tata Salt", "Tata", "staples", "1 kg", 28, 40, None, None),
            ("Aashirvaad Atta", "Aashirvaad", "staples", "5 kg", 265, 15, None, None),
            ("Fortune Sunflower Oil", "Fortune", "oil", "1 L", 140, 0, None, None),
            ("Maggi Masala Noodles", "Nestle", "snacks", "70 g", 14, 60, None, None),
            ("Parle-G Biscuits", "Parle", "snacks", "250 g", 25, 30, None, None),
            ("Homemade Mango Pickle", "Sharma Pickles", "pantry", "400 g", 150, 4, None, None),
            ("Surf Excel Detergent", "HUL", "household", "1 kg", 135, 9, None, None),
        ],
    },
    {
        "id": "gupta_wholesale",
        "name": "Gupta Kirana Wholesale",
        "type": "wholesale kirana shop",
        "api_key": "dev-key-gupta",
        "info": {
            "hours": "7:00 AM to 7:00 PM, closed on Sundays",
            "delivery": "Tempo delivery for orders above Rs 5000 within the city. Smaller orders must be picked up.",
            "payment": "UPI, bank transfer, cash. 7-day credit only for regular customers.",
            "contact": "Call the counter between 7:00 AM and 7:00 PM",
        },
        "products": [
            ("Amul Butter", "Amul", "dairy", "500 g", 280, 200, 20, 270),
            ("Tata Salt", "Tata", "staples", "1 kg", 26, 500, 50, 24),
            ("Aashirvaad Atta", "Aashirvaad", "staples", "5 kg", 255, 300, 10, 245),
            ("Fortune Sunflower Oil", "Fortune", "oil", "15 L tin", 2050, 40, 5, 2000),
            ("Basmati Rice Sack", "India Gate", "staples", "25 kg", 2300, 25, 4, 2250),
            ("Maggi Masala Noodles", "Nestle", "snacks", "carton of 96 x 70 g", 1280, 30, 5, 1230),
            ("Sugar", "Loose", "staples", "50 kg bag", 2150, 20, 5, 2100),
            ("Toor Dal", "Loose", "staples", "30 kg bag", 3900, 12, 3, 3800),
        ],
    },
    {
        "id": "freshmart_big",
        "name": "FreshMart Supermarket",
        "type": "large supermarket",
        "api_key": "dev-key-freshmart",
        "info": {
            "hours": "8:00 AM to 11:00 PM, every day",
            "delivery": "Home delivery in 2-hour slots between 9:00 AM and 9:00 PM. Free above Rs 999.",
            "payment": "UPI, cards, net banking, cash on delivery",
            "contact": "Customer care desk at the store entrance",
        },
        "products": [
            ("Amul Butter", "Amul", "dairy", "500 g", 285, 80, None, None),
            ("Tata Salt", "Tata", "staples", "1 kg", 28, 300, None, None),
            ("Aashirvaad Atta", "Aashirvaad", "staples", "5 kg", 260, 120, None, None),
            ("Fortune Sunflower Oil", "Fortune", "oil", "1 L", 138, 90, None, None),
            ("Maggi Masala Noodles", "Nestle", "snacks", "70 g", 14, 500, None, None),
            ("Organic Quinoa", "24 Mantra", "health food", "500 g", 340, 25, None, None),
            ("Amul Taza Milk", "Amul", "dairy", "1 L", 68, 100, None, None),
            ("Farm Eggs", "Fresh Farms", "dairy", "tray of 30", 210, 40, None, None),
        ],
    },
]


def seed(conn, reset: bool = True) -> None:
    init_db(conn)
    if reset:
        conn.execute("DELETE FROM products")
        conn.execute("DELETE FROM businesses")
    for b in BUSINESSES:
        conn.execute(
            "INSERT INTO businesses (id, name, type, api_key_hash, info_json) VALUES (?, ?, ?, ?, ?)",
            (b["id"], b["name"], b["type"], hash_key(b["api_key"]), json.dumps(b["info"], ensure_ascii=False)),
        )
        conn.executemany(
            "INSERT INTO products (business_id, name, brand, category, unit, price, stock_qty, bulk_min_qty, bulk_price)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(b["id"], *p) for p in b["products"]],
        )
    conn.commit()


if __name__ == "__main__":
    c = connect()
    seed(c)
    print("Seeded:", [b["id"] for b in BUSINESSES])
    print("Dev API keys:", {b["id"]: b["api_key"] for b in BUSINESSES})
