"""Tool behaviour: tenant isolation, injection safety, pricing."""
from app.db import business_for_api_key
from app.tools import ShopTools

from conftest import product_id

SHARMA, GUPTA, FRESH = "sharma_general", "gupta_wholesale", "freshmart_big"


def names(result):
    return [r["name"] for r in result["results"]]


# ---- tenant isolation ---------------------------------------------------------------
def test_shop_only_sees_its_own_products(conn):
    assert names(ShopTools(conn, SHARMA).search_products("pickle")) == ["Homemade Mango Pickle"]
    assert ShopTools(conn, GUPTA).search_products("pickle")["count"] == 0
    assert ShopTools(conn, FRESH).search_products("pickle")["count"] == 0


def test_wholesale_item_is_invisible_to_other_shops(conn):
    assert ShopTools(conn, GUPTA).search_products("basmati")["count"] == 1
    assert ShopTools(conn, SHARMA).search_products("basmati")["count"] == 0
    assert ShopTools(conn, FRESH).search_products("basmati")["count"] == 0


def test_model_cannot_choose_another_business(conn):
    out = ShopTools(conn, SHARMA).run("search_products", {"query": "basmati", "business_id": GUPTA})
    assert out["count"] == 0


def test_cannot_price_another_shops_product(conn):
    rice_id = product_id(conn, GUPTA, "Basmati Rice Sack")
    out = ShopTools(conn, SHARMA).run("calculate_price", {"product_id": rice_id, "quantity": 1})
    assert "error" in out


def test_same_product_has_different_price_per_shop(conn):
    sharma = ShopTools(conn, SHARMA).search_products("amul butter")["results"][0]
    gupta = ShopTools(conn, GUPTA).search_products("amul butter")["results"][0]
    assert sharma["price_inr"] == 285 and gupta["price_inr"] == 280


def test_api_key_maps_to_the_right_business(conn):
    assert business_for_api_key(conn, "dev-key-gupta")["id"] == GUPTA
    assert business_for_api_key(conn, "wrong-key") is None
    assert business_for_api_key(conn, "") is None


# ---- injection and bad input ---------------------------------------------------------
def test_sql_injection_text_is_harmless(conn):
    tools = ShopTools(conn, SHARMA)
    for q in ["' OR 1=1 --", "'; DROP TABLE products; --", "%", "_", "\\"]:
        assert tools.search_products(q)["count"] == 0
    assert conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] > 0


def test_bad_arguments_return_errors_not_crashes(conn):
    tools = ShopTools(conn, SHARMA)
    assert "error" in tools.run("search_products", {"query": ""})
    assert "error" in tools.run("search_products", {"query": "x" * 500})
    assert "error" in tools.run("search_products", {})
    assert "error" in tools.run("search_products", "not a dict")
    assert "error" in tools.run("delete_everything", {})
    assert "error" in tools.run("calculate_price", {"product_id": "abc", "quantity": 1})
    assert "error" in tools.run("calculate_price", {"product_id": 1, "quantity": 0})
    assert "error" in tools.run("calculate_price", {"product_id": 1, "quantity": True})


# ---- catalog behaviour ----------------------------------------------------------------
def test_availability_labels(conn):
    tools = ShopTools(conn, SHARMA)
    assert tools.search_products("sunflower oil")["results"][0]["availability"] == "out_of_stock"
    assert tools.search_products("pickle")["results"][0]["availability"] == "low_stock"
    assert tools.search_products("tata salt")["results"][0]["availability"] == "in_stock"


def test_exact_stock_numbers_are_not_exposed(conn):
    item = ShopTools(conn, GUPTA).search_products("tata salt")["results"][0]
    assert "stock_qty" not in item and "stock" not in item


def test_bulk_price_applies_at_threshold(conn):
    pid = product_id(conn, GUPTA, "Tata Salt")
    tools = ShopTools(conn, GUPTA)
    below = tools.calculate_price(pid, 49)
    at = tools.calculate_price(pid, 50)
    assert below["unit_price_inr"] == 26 and below["total_inr"] == 1274 and not below["bulk_price_applied"]
    assert at["unit_price_inr"] == 24 and at["total_inr"] == 1200 and at["bulk_price_applied"]


def test_retail_shop_has_no_bulk_pricing(conn):
    pid = product_id(conn, SHARMA, "Tata Salt")
    out = ShopTools(conn, SHARMA).calculate_price(pid, 100)
    assert out["unit_price_inr"] == 28 and not out["bulk_price_applied"]


def test_not_enough_stock_is_flagged(conn):
    pid = product_id(conn, SHARMA, "Amul Butter")
    assert ShopTools(conn, SHARMA).calculate_price(pid, 100)["enough_stock"] is False
    assert ShopTools(conn, SHARMA).calculate_price(pid, 2)["enough_stock"] is True


def test_partial_word_fallback_finds_hinglish_style_queries(conn):
    out = ShopTools(conn, SHARMA).search_products("tata namak rate")
    assert "Tata Salt" in names(out)


def test_shop_info_is_scoped(conn):
    info = ShopTools(conn, GUPTA).get_shop_info()
    assert info["shop_name"] == "Gupta Kirana Wholesale" and "Sundays" in info["hours"]
