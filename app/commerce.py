from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.engine.url import URL
from sqlalchemy.exc import IntegrityError

load_dotenv()

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = Path(os.environ.get("TWIGGY_DB_PATH", DATA_DIR / "twiggy.sqlite"))
DIETS = {"veg", "jain", "eggetarian", "nonveg"}
STATUS_FLOW = ("PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED")
CITY_CENTERS = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Pune": (18.5204, 73.8567),
}

RESTAURANTS: dict[str, dict[str, Any]] = {
    row["id"]: row
    for row in json.loads((DATA_DIR / "restaurants.json").read_text(encoding="utf-8"))
}
DISHES: dict[str, dict[str, Any]] = {
    row["id"]: row
    for row in json.loads((DATA_DIR / "dishes.json").read_text(encoding="utf-8"))
}
DISHES_BY_RESTAURANT: dict[str, list[dict[str, Any]]] = {}
for _dish in DISHES.values():
    DISHES_BY_RESTAURANT.setdefault(_dish["restaurant_id"], []).append(_dish)


class CommerceError(ValueError):
    pass


_engines: dict[str, Engine] = {}


def _database_engine() -> Engine:
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        if database_url.startswith("postgres://"):
            database_url = "postgresql+psycopg://" + database_url.removeprefix("postgres://")
        elif database_url.startswith("postgresql://"):
            database_url = "postgresql+psycopg://" + database_url.removeprefix("postgresql://")
        key = database_url
        url: str | URL = database_url
    else:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        key = str(DB_PATH.resolve())
        url = URL.create("sqlite", database=key)

    if key not in _engines:
        is_sqlite = isinstance(url, URL) and url.get_backend_name() == "sqlite"
        engine = create_engine(
            url,
            connect_args={"timeout": 10} if is_sqlite else {"prepare_threshold": None},
        )
        if is_sqlite:
            @event.listens_for(engine, "connect")
            def enable_sqlite_foreign_keys(dbapi_connection: sqlite3.Connection, _: Any) -> None:
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()
        _engines[key] = engine
    return _engines[key]


class DatabaseConnection:
    def __init__(self, connection: Connection):
        self._connection = connection

    def __enter__(self) -> DatabaseConnection:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self._connection.__exit__(exc_type, exc_value, traceback)

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> MappingResult:
        index = 0

        def bind_parameter(_: re.Match[str]) -> str:
            nonlocal index
            name = f"param_{index}"
            index += 1
            return f":{name}"

        converted = re.sub(r"\?", bind_parameter, statement)
        values = {f"param_{number}": value for number, value in enumerate(parameters)}
        return MappingResult(self._connection.execute(text(converted), values))


class MappingResult:
    def __init__(self, result: Any):
        self._result = result

    @property
    def rowcount(self) -> int:
        return self._result.rowcount

    def fetchone(self) -> Any:
        return self._result.mappings().fetchone()

    def fetchall(self) -> list[Any]:
        return list(self._result.mappings().fetchall())


class _ConnectionContext:
    def __init__(self, engine: Engine):
        self._context = engine.begin()

    def __enter__(self) -> DatabaseConnection:
        return DatabaseConnection(self._context.__enter__())

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self._context.__exit__(exc_type, exc_value, traceback)


def connect() -> _ConnectionContext:
    return _ConnectionContext(_database_engine())


def initialize() -> None:
    with connect() as db:
        statements = (
            """CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE,
                password_hash TEXT,
                diet TEXT NOT NULL,
                allergens TEXT NOT NULL,
                city TEXT NOT NULL,
                budget INTEGER NOT NULL DEFAULT 500,
                address TEXT NOT NULL DEFAULT '',
                lat REAL,
                lng REAL
            )""",
            """CREATE TABLE IF NOT EXISTS access_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at REAL NOT NULL
            )""",
            """CREATE TABLE IF NOT EXISTS carts (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                dish_id TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK(quantity > 0),
                PRIMARY KEY(user_id, dish_id)
            )""",
            """CREATE TABLE IF NOT EXISTS confirmations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                cart_hash TEXT NOT NULL,
                total INTEGER NOT NULL,
                expires_at DOUBLE PRECISION NOT NULL,
                used INTEGER NOT NULL DEFAULT 0
            )""",
            """CREATE TABLE IF NOT EXISTS orders (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                items_json TEXT NOT NULL,
                total INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL
            )""",
        )
        for statement in statements:
            db.execute(statement)
        if _database_engine().dialect.name == "postgresql":
            timestamp_columns = db.execute(
                """SELECT table_name, column_name, data_type
                   FROM information_schema.columns
                   WHERE table_schema=current_schema()
                     AND (table_name, column_name) IN (
                         ('confirmations', 'expires_at'),
                         ('orders', 'created_at'),
                         ('orders', 'updated_at')
                     )"""
            ).fetchall()
            for column in timestamp_columns:
                if column["data_type"] == "real":
                    db.execute(
                        f"ALTER TABLE {column['table_name']} ALTER COLUMN "
                        f"{column['column_name']} TYPE DOUBLE PRECISION"
                    )


def _password_hash(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 240_000)
    return f"{salt.hex()}:{digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    salt_hex, expected = stored.split(":", 1)
    actual = _password_hash(password, bytes.fromhex(salt_hex)).split(":", 1)[1]
    return secrets.compare_digest(actual, expected)


def _issue_token(db: DatabaseConnection, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    db.execute(
        "INSERT INTO access_tokens(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
        (hashlib.sha256(token.encode()).hexdigest(), user_id, time.time() + 30 * 86400),
    )
    return token


def _normalize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    diet = str(profile.get("diet", "veg")).lower()
    city = str(profile.get("city", "")).strip()
    if diet not in DIETS:
        raise CommerceError("diet must be veg, jain, eggetarian, or nonveg")
    if city not in CITY_CENTERS:
        raise CommerceError(f"city must be one of: {', '.join(CITY_CENTERS)}")
    allergens = profile.get("allergens", [])
    if not isinstance(allergens, list) or not all(isinstance(a, str) for a in allergens):
        raise CommerceError("allergens must be a list of strings")
    budget = profile.get("budget", 500)
    if not isinstance(budget, int) or budget < 0:
        raise CommerceError("budget must be a non-negative integer")
    lat, lng = CITY_CENTERS[city]
    address_value = profile.get("address", "")
    if isinstance(address_value, dict):
        lat = float(address_value.get("lat", lat))
        lng = float(address_value.get("lng", lng))
        address = str(address_value.get("text", ""))
    else:
        address = str(address_value)
        if profile.get("lat") is not None and profile.get("lng") is not None:
            lat, lng = float(profile["lat"]), float(profile["lng"])
    return {
        "diet": diet,
        "allergens": sorted({a.strip().lower() for a in allergens if a.strip()}),
        "city": city,
        "budget": budget,
        "address": address,
        "lat": lat,
        "lng": lng,
    }


def create_user(profile: dict[str, Any], email: str | None = None, password: str | None = None) -> tuple[dict[str, Any], str]:
    normalized = _normalize_profile(profile)
    user_id = str(uuid.uuid4())
    with connect() as db:
        db.execute(
            """INSERT INTO users(id, email, password_hash, diet, allergens, city, budget,
                                 address, lat, lng)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user_id,
                email.lower() if email else None,
                _password_hash(password) if password else None,
                normalized["diet"],
                json.dumps(normalized["allergens"]),
                normalized["city"],
                normalized["budget"],
                normalized["address"],
                normalized["lat"],
                normalized["lng"],
            ),
        )
        token = _issue_token(db, user_id)
    return get_user(user_id), token


def login(email: str, password: str) -> str:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()
        if not row or not row["password_hash"] or not _verify_password(password, row["password_hash"]):
            raise CommerceError("Invalid email or password")
        return _issue_token(db, row["id"])


def get_user(user_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        raise CommerceError("User not found")
    return {
        "id": row["id"],
        "email": row["email"],
        "diet": row["diet"],
        "allergens": json.loads(row["allergens"]),
        "city": row["city"],
        "budget": row["budget"],
        "address": row["address"],
        "lat": row["lat"],
        "lng": row["lng"],
    }


def user_for_token(token: str) -> dict[str, Any] | None:
    digest = hashlib.sha256(token.encode()).hexdigest()
    with connect() as db:
        row = db.execute(
            """SELECT u.id FROM access_tokens t JOIN users u ON u.id = t.user_id
               WHERE t.token_hash = ? AND t.expires_at > ?""",
            (digest, time.time()),
        ).fetchone()
    return get_user(row["id"]) if row else None


def update_profile(user_id: str, changes: dict[str, Any]) -> dict[str, Any]:
    current = get_user(user_id)
    profile = {**current, **changes}
    explicit_location = (
        isinstance(changes.get("address"), dict)
        or {"lat", "lng"}.issubset(changes)
    )
    stale_city_center = any(
        city != current["city"]
        and math.isclose(current["lat"], coordinates[0], abs_tol=1e-5)
        and math.isclose(current["lng"], coordinates[1], abs_tol=1e-5)
        for city, coordinates in CITY_CENTERS.items()
    )
    if not explicit_location and (
        profile["city"] != current["city"] or stale_city_center
    ):
        profile.pop("lat", None)
        profile.pop("lng", None)
    normalized = _normalize_profile(profile)
    with connect() as db:
        db.execute(
            """UPDATE users SET diet=?, allergens=?, city=?, budget=?, address=?, lat=?, lng=?
               WHERE id=?""",
            (
                normalized["diet"],
                json.dumps(normalized["allergens"]),
                normalized["city"],
                normalized["budget"],
                normalized["address"],
                normalized["lat"],
                normalized["lng"],
                user_id,
            ),
        )
    return get_user(user_id)


def _distance_km(user: dict[str, Any], restaurant: dict[str, Any]) -> float:
    lat1, lon1 = math.radians(user["lat"]), math.radians(user["lng"])
    lat2, lon2 = math.radians(restaurant["lat"]), math.radians(restaurant["lng"])
    delta_lat, delta_lon = lat2 - lat1, lon2 - lon1
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 6371 * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value))


def delivery_eta(user: dict[str, Any], restaurant: dict[str, Any], prep_minutes: int = 0) -> int:
    travel_minutes = max(5, math.ceil(_distance_km(user, restaurant) / 25 * 60))
    return prep_minutes + travel_minutes


def is_dish_allowed(dish: dict[str, Any], user: dict[str, Any]) -> bool:
    if set(a.lower() for a in dish["allergens"]) & set(user["allergens"]):
        return False
    kind = dish["veg_type"]
    if user["diet"] == "veg" and kind != "veg":
        return False
    if user["diet"] == "jain" and (kind != "veg" or not dish["jain_friendly"]):
        return False
    if user["diet"] == "eggetarian" and kind == "nonveg":
        return False
    return True


def search_restaurants(
    user: dict[str, Any],
    query: str = "",
    cuisine: str = "",
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
    limit: int = 20,
    veg_only: bool = False,
) -> list[dict[str, Any]]:
    query_lower, cuisine_lower = query.lower().strip(), cuisine.lower().strip()
    matches = []
    for restaurant in RESTAURANTS.values():
        if restaurant["city"] != user["city"]:
            continue
        if query_lower and query_lower not in f"{restaurant['name']} {restaurant['cuisine']}".lower():
            continue
        if cuisine_lower and cuisine_lower not in restaurant["cuisine"].lower():
            continue
        if min_rating is not None and restaurant["rating"] < min_rating:
            continue
        allowed_dishes = [
            dish for dish in DISHES_BY_RESTAURANT[restaurant["id"]]
            if is_dish_allowed(dish, user)
            and (not veg_only or dish["veg_type"] == "veg")
            and (max_price is None or dish["price"] <= max_price)
        ]
        if not allowed_dishes:
            continue
        eta = min(delivery_eta(user, restaurant, dish["prep_minutes"]) for dish in allowed_dishes)
        if max_eta is not None and eta > max_eta:
            continue
        matches.append(
            {
                "id": restaurant["id"],
                "name": restaurant["name"],
                "city": restaurant["city"],
                "cuisine": restaurant["cuisine"],
                "rating": restaurant["rating"],
                "is_open": restaurant["is_open"],
                "delivery_eta_minutes": eta,
                "price_band": restaurant["price_band"],
            }
        )
    return sorted(matches, key=lambda row: (not row["is_open"], row["delivery_eta_minutes"], -row["rating"]))[:limit]


def get_menu(user: dict[str, Any], restaurant_id: str, query: str = "") -> dict[str, Any]:
    restaurant = RESTAURANTS.get(restaurant_id)
    if not restaurant or restaurant["city"] != user["city"]:
        raise CommerceError("Restaurant not found in your city")
    dishes = [
        {
            **dish,
            "delivery_eta_minutes": delivery_eta(user, restaurant, dish["prep_minutes"]),
        }
        for dish in DISHES_BY_RESTAURANT[restaurant_id]
        if is_dish_allowed(dish, user)
        and (not query or query.lower() in dish["name"].lower())
    ]
    return {
        "restaurant": {
            "id": restaurant["id"],
            "name": restaurant["name"],
            "cuisine": restaurant["cuisine"],
            "is_open": restaurant["is_open"],
            "rating": restaurant["rating"],
        },
        "dishes": dishes,
    }


def _cart_rows(db: sqlite3.Connection, user: dict[str, Any]) -> list[dict[str, Any]]:
    rows = db.execute("SELECT dish_id, quantity FROM carts WHERE user_id = ? ORDER BY dish_id", (user["id"],)).fetchall()
    result = []
    for row in rows:
        dish = DISHES.get(row["dish_id"])
        if not dish:
            continue
        restaurant = RESTAURANTS[dish["restaurant_id"]]
        result.append(
            {
                "dish_id": dish["id"],
                "name": dish["name"],
                "restaurant_id": restaurant["id"],
                "restaurant_name": restaurant["name"],
                "price": dish["price"],
                "quantity": row["quantity"],
                "line_total": dish["price"] * row["quantity"],
                "delivery_eta_minutes": delivery_eta(user, restaurant, dish["prep_minutes"]),
            }
        )
    return result


def _cart_hash(items: list[dict[str, Any]]) -> str:
    canonical = json.dumps(items, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def view_cart(user: dict[str, Any]) -> dict[str, Any]:
    with connect() as db:
        items = _cart_rows(db, user)
    return {"user_id": user["id"], "items": items, "total": sum(row["line_total"] for row in items)}


def _validate_cart_item(
    user: dict[str, Any], dish_id: str, quantity: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(quantity, int) or quantity < 1 or quantity > 50:
        raise CommerceError("quantity must be between 1 and 50")
    dish = DISHES.get(dish_id)
    if not dish:
        raise CommerceError("Dish not found")
    restaurant = RESTAURANTS[dish["restaurant_id"]]
    if restaurant["city"] != user["city"]:
        raise CommerceError("Dish is not available in your city")
    if not restaurant["is_open"]:
        raise CommerceError("This restaurant is closed and cannot accept orders")
    if not is_dish_allowed(dish, user):
        raise CommerceError("This dish conflicts with your diet or allergen profile")
    return dish, restaurant


def add_to_cart(user: dict[str, Any], dish_id: str, quantity: int = 1) -> dict[str, Any]:
    dish, _ = _validate_cart_item(user, dish_id, quantity)
    with connect() as db:
        quantity_update = "quantity=quantity+excluded.quantity"
        if _database_engine().dialect.name == "postgresql":
            quantity_update = "quantity=carts.quantity+excluded.quantity"
        db.execute(
            f"""INSERT INTO carts(user_id, dish_id, quantity) VALUES (?, ?, ?)
                ON CONFLICT(user_id, dish_id) DO UPDATE SET {quantity_update}""",
            (user["id"], dish_id, quantity),
        )
        items = _cart_rows(db, user)
    return {"user_id": user["id"], "items": items, "total": sum(row["line_total"] for row in items)}


def set_cart_quantity(user: dict[str, Any], dish_id: str, quantity: int) -> dict[str, Any]:
    if quantity < 0 or quantity > 50:
        raise CommerceError("quantity must be between 0 and 50")
    if quantity > 0:
        _validate_cart_item(user, dish_id, quantity)
    with connect() as db:
        if quantity == 0:
            db.execute("DELETE FROM carts WHERE user_id=? AND dish_id=?", (user["id"], dish_id))
        else:
            db.execute(
                "UPDATE carts SET quantity=? WHERE user_id=? AND dish_id=?",
                (quantity, user["id"], dish_id),
            )
        items = _cart_rows(db, user)
    return {"user_id": user["id"], "items": items, "total": sum(row["line_total"] for row in items)}


def preview_order(user: dict[str, Any]) -> dict[str, Any]:
    cart = view_cart(user)
    if not cart["items"]:
        raise CommerceError("Your cart is empty")
    for item in cart["items"]:
        dish = DISHES[item["dish_id"]]
        restaurant = RESTAURANTS[dish["restaurant_id"]]
        if not restaurant["is_open"]:
            raise CommerceError("A restaurant in your cart is closed")
        if not is_dish_allowed(dish, user):
            raise CommerceError("Your cart contains a dish that conflicts with your profile")
    confirmation_id = secrets.token_urlsafe(24)
    with connect() as db:
        db.execute(
            """INSERT INTO confirmations(id, user_id, cart_hash, total, expires_at)
               VALUES (?, ?, ?, ?, ?)""",
            (confirmation_id, user["id"], _cart_hash(cart["items"]), cart["total"], time.time() + 300),
        )
    return {
        **cart,
        "confirmation_id": confirmation_id,
        "expires_in_seconds": 300,
        "requires_extra_confirmation": cart["total"] > 2000,
    }


def place_order(user: dict[str, Any], confirmation_id: str, confirm_over_2000: bool = False) -> dict[str, Any]:
    if not confirmation_id:
        raise CommerceError("A confirmation id from preview_order is required")
    now = time.time()
    with connect() as db:
        confirmation = db.execute(
            """SELECT * FROM confirmations WHERE id=? AND user_id=? AND used=0 AND expires_at>?""",
            (confirmation_id, user["id"], now),
        ).fetchone()
        if not confirmation:
            raise CommerceError("Confirmation id is invalid, expired, or already used")
        items = _cart_rows(db, user)
        if not items or _cart_hash(items) != confirmation["cart_hash"]:
            raise CommerceError("Cart changed after preview; preview it again")
        total = sum(item["line_total"] for item in items)
        if total != confirmation["total"]:
            raise CommerceError("Cart total changed after preview; preview it again")
        if total > 2000 and not confirm_over_2000:
            raise CommerceError("Orders above Rs 2,000 need a separate explicit confirmation")
        for item in items:
            dish = DISHES[item["dish_id"]]
            restaurant = RESTAURANTS[dish["restaurant_id"]]
            if not restaurant["is_open"] or not is_dish_allowed(dish, user):
                raise CommerceError("Cart is no longer eligible to place")
        consumed = db.execute(
            """UPDATE confirmations SET used=1
               WHERE id=? AND user_id=? AND used=0 AND expires_at>?""",
            (confirmation_id, user["id"], now),
        )
        if consumed.rowcount != 1:
            raise CommerceError("Confirmation id is invalid, expired, or already used")
        order_id = str(uuid.uuid4())
        db.execute(
            """INSERT INTO orders(id, user_id, items_json, total, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, 'PLACED', ?, ?)""",
            (order_id, user["id"], json.dumps(items), total, now, now),
        )
        db.execute("DELETE FROM carts WHERE user_id=?", (user["id"],))
    return {"order_id": order_id, "status": "PLACED", "items": items, "total": total}


def track_order(user: dict[str, Any], order_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM orders WHERE id=? AND user_id=?", (order_id, user["id"])).fetchone()
    if not row:
        raise CommerceError("Order not found")
    return {
        "order_id": row["id"],
        "status": row["status"],
        "items": json.loads(row["items_json"]),
        "total": row["total"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def cancel_order(user: dict[str, Any], order_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute(
            "SELECT status FROM orders WHERE id=? AND user_id=?", (order_id, user["id"])
        ).fetchone()
        if not row:
            raise CommerceError("Order not found")
        if row["status"] not in ("PLACED", "ACCEPTED"):
            raise CommerceError("Only PLACED or ACCEPTED orders can be cancelled")
        db.execute(
            "UPDATE orders SET status='CANCELLED', updated_at=? WHERE id=?",
            (time.time(), order_id),
        )
    return track_order(user, order_id)


def advance_order_statuses() -> None:
    now = time.time()
    with connect() as db:
        rows = db.execute(
            "SELECT id, status, updated_at FROM orders WHERE status IN (?, ?, ?, ?)",
            STATUS_FLOW[:4],
        ).fetchall()
        for row in rows:
            if row["updated_at"] > now:
                db.execute(
                    """UPDATE orders SET updated_at=?
                       WHERE id=? AND status=?""",
                    (now, row["id"], row["status"]),
                )
                continue
            if now - row["updated_at"] < 15:
                continue
            next_index = STATUS_FLOW.index(row["status"]) + 1
            db.execute(
                """UPDATE orders SET status=?, updated_at=?
                   WHERE id=? AND status=?""",
                (STATUS_FLOW[next_index], now, row["id"], row["status"]),
            )


def list_orders(user: dict[str, Any]) -> list[dict[str, Any]]:
    with connect() as db:
        ids = db.execute("SELECT id FROM orders WHERE user_id=? ORDER BY created_at DESC", (user["id"],)).fetchall()
    return [track_order(user, row["id"]) for row in ids]
