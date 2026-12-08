"""Tools the model can call.

KEY SECURITY IDEA: business_id is bound when ShopTools is created (from the API key),
and no tool accepts it as an argument. Even if the model, or a prompt-injection attack,
asks for another shop's data, the code has no way to express that request.
"""
import json

from .config import MAX_QUANTITY, MAX_SEARCH_RESULTS, MAX_TOOL_QUERY_CHARS


class ToolError(Exception):
    """A problem with the tool arguments, reported back to the model as data."""


TOOL_SCHEMAS = [
    {
        "name": "search_products",
        "description": (
            "Search this shop's catalog by product name, brand or category. "
            "Returns price, pack size and availability (in_stock, low_stock or out_of_stock). "
            "Wholesale shops also return a bulk price and the minimum quantity for it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Product words, e.g. 'amul butter'"}},
            "required": ["query"],
        },
    },
    {
        "name": "calculate_price",
        "description": (
            "Exact total for a quantity of one product, applying the bulk price when the quantity qualifies. "
            "Always use this for totals instead of doing the maths yourself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "product_id": {"type": "integer", "description": "product_id from search_products"},
                "quantity": {"type": "integer", "description": "How many units"},
            },
            "required": ["product_id", "quantity"],
        },
    },
    {
        "name": "get_shop_info",
        "description": "Opening hours, delivery rules, payment methods and contact details of this shop.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

# Required arguments per tool. Anything not listed here (for example business_id) is dropped.
_ARGS = {
    "search_products": ("query",),
    "calculate_price": ("product_id", "quantity"),
    "get_shop_info": (),
}


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _num(x):
    return int(x) if float(x) == int(x) else round(float(x), 2)


def _availability(stock: int) -> str:
    if stock <= 0:
        return "out_of_stock"
    if stock <= 5:
        return "low_stock"
    return "in_stock"


class ShopTools:
    def __init__(self, conn, business_id: str):
        self.conn = conn
        self.business_id = business_id  # set by the server, never by the model

    # ---- dispatch -------------------------------------------------------------------
    def run(self, name, args) -> dict:
        required = _ARGS.get(name)
        if required is None:
            return {"error": f"Unknown tool: {name}"}
        if not isinstance(args, dict):
            return {"error": "Tool arguments must be an object."}
        missing = [a for a in required if a not in args]
        if missing:
            return {"error": f"Missing argument(s): {', '.join(missing)}"}
        clean = {k: args[k] for k in required}  # silently drops business_id and any extras
        try:
            return getattr(self, name)(**clean)
        except ToolError as exc:
            return {"error": str(exc)}

    # ---- validation helpers ---------------------------------------------------------
    @staticmethod
    def _int(value, field: str, low: int, high: int) -> int:
        if isinstance(value, bool):
            raise ToolError(f"{field} must be a whole number.")
        if isinstance(value, str) and value.strip().isdigit():
            value = int(value.strip())
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int):
            raise ToolError(f"{field} must be a whole number.")
        if not low <= value <= high:
            raise ToolError(f"{field} must be between {low} and {high}.")
        return value

    # ---- tools ----------------------------------------------------------------------
    def search_products(self, query) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string.")
        query = query.strip()
        if len(query) > MAX_TOOL_QUERY_CHARS:
            raise ToolError(f"query is too long (max {MAX_TOOL_QUERY_CHARS} characters).")
        tokens = query.lower().split()[:6]

        rows = self._search(tokens, "all")
        if not rows:
            long_tokens = [t for t in tokens if len(t) >= 3]
            if long_tokens:
                rows = self._search(long_tokens, "any")

        results = []
        for r in rows:
            item = {
                "product_id": r["id"],
                "name": r["name"],
                "brand": r["brand"],
                "unit": r["unit"],
                "price_inr": _num(r["price"]),
                "availability": _availability(r["stock_qty"]),
                "bulk": None,
            }
            if r["bulk_min_qty"] and r["bulk_price"]:
                item["bulk"] = {"min_qty": r["bulk_min_qty"], "price_inr": _num(r["bulk_price"])}
            results.append(item)
        out = {"count": len(results), "results": results}
        if not results:
            out["note"] = "No matching product in this shop's catalog."
        return out

    def _search(self, tokens, mode: str):
        clauses, params = [], [self.business_id]
        for t in tokens:
            pat = f"%{_like_escape(t)}%"
            clauses.append(
                "(lower(name) LIKE ? ESCAPE '\\' OR lower(coalesce(brand, '')) LIKE ? ESCAPE '\\'"
                " OR lower(coalesce(category, '')) LIKE ? ESCAPE '\\')"
            )
            params += [pat, pat, pat]
        joiner = " AND " if mode == "all" else " OR "
        # Only constant SQL text is concatenated; every value is a bound parameter.
        sql = (
            "SELECT * FROM products WHERE business_id = ? AND (" + joiner.join(clauses) + ")"
            " ORDER BY (stock_qty > 0) DESC, name LIMIT ?"
        )
        params.append(MAX_SEARCH_RESULTS)
        return self.conn.execute(sql, params).fetchall()

    def calculate_price(self, product_id, quantity) -> dict:
        pid = self._int(product_id, "product_id", 1, 10**9)
        qty = self._int(quantity, "quantity", 1, MAX_QUANTITY)
        row = self.conn.execute(
            "SELECT * FROM products WHERE id = ? AND business_id = ?", (pid, self.business_id)
        ).fetchone()
        if row is None:
            raise ToolError("Product not found in this shop.")
        unit = row["price"]
        bulk_applied = False
        if row["bulk_min_qty"] and row["bulk_price"] and qty >= row["bulk_min_qty"]:
            unit = row["bulk_price"]
            bulk_applied = True
        return {
            "product": f"{row['name']} {row['unit']}",
            "quantity": qty,
            "unit_price_inr": _num(unit),
            "bulk_price_applied": bulk_applied,
            "total_inr": _num(round(unit * qty, 2)),
            "enough_stock": row["stock_qty"] >= qty,
        }

    def get_shop_info(self) -> dict:
        row = self.conn.execute(
            "SELECT name, type, info_json FROM businesses WHERE id = ?", (self.business_id,)
        ).fetchone()
        if row is None:
            raise ToolError("Shop not found.")
        info = json.loads(row["info_json"])
        return {"shop_name": row["name"], "shop_type": row["type"], **info}
