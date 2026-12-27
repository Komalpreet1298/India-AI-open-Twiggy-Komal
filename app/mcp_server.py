from __future__ import annotations

import contextvars
import json
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from app import commerce

CURRENT_USER: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "twiggy_mcp_user", default=None
)

mcp = FastMCP("Twiggy", stateless_http=True, json_response=True)


class RestaurantResult(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    rating: float
    is_open: bool
    delivery_eta_minutes: int
    price_band: int


class DishResult(BaseModel):
    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: float
    delivery_eta_minutes: int


class RestaurantSummary(BaseModel):
    id: str
    name: str
    cuisine: str
    is_open: bool
    rating: float


class MenuResult(BaseModel):
    restaurant: RestaurantSummary
    dishes: list[DishResult]


class CartItem(BaseModel):
    dish_id: str
    name: str
    restaurant_id: str
    restaurant_name: str
    price: int
    quantity: int
    line_total: int
    delivery_eta_minutes: int


class CartResult(BaseModel):
    user_id: str
    items: list[CartItem]
    total: int


class PreviewResult(CartResult):
    confirmation_id: str
    expires_in_seconds: int
    requires_extra_confirmation: bool


class OrderResult(BaseModel):
    order_id: str
    status: str
    items: list[CartItem]
    total: int
    created_at: float | None = None
    updated_at: float | None = None


def _user() -> dict[str, Any]:
    user = CURRENT_USER.get()
    if user is None:
        raise PermissionError("Authenticated Twiggy bearer token required")
    return user


@mcp.tool()
def search_restaurants(
    query: str = "",
    cuisine: str = "",
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    limit: int = 20,
    veg_only: bool = False,
) -> list[RestaurantResult]:
    """Find restaurants by cuisine, vegetarian availability, price, rating, and ETA; profile restrictions always apply."""
    rows = commerce.search_restaurants(
        _user(),
        query,
        cuisine,
        max_price,
        min_rating,
        max_eta_minutes,
        limit,
        veg_only,
    )
    return [RestaurantResult(**row) for row in rows]


@mcp.tool()
def get_menu(restaurant_id: str, query: str = "") -> MenuResult:
    """Get only menu items compatible with the authenticated user's diet and allergens."""
    data = commerce.get_menu(_user(), restaurant_id, query)
    return MenuResult(**data)


@mcp.tool()
def add_to_cart(dish_id: str, quantity: int = 1) -> CartResult:
    """Add a compatible dish to the user's cart without removing items from other restaurants."""
    return CartResult(**commerce.add_to_cart(_user(), dish_id, quantity))


@mcp.tool()
def view_cart() -> CartResult:
    """View the authenticated user's cart."""
    return CartResult(**commerce.view_cart(_user()))


@mcp.tool()
def set_cart_quantity(dish_id: str, quantity: int) -> CartResult:
    """Set an existing cart item's quantity, or remove it with quantity zero."""
    return CartResult(**commerce.set_cart_quantity(_user(), dish_id, quantity))


@mcp.tool()
def preview_order() -> PreviewResult:
    """Create a five-minute confirmation id for the exact current cart."""
    return PreviewResult(**commerce.preview_order(_user()))


@mcp.tool()
def place_order(confirmation_id: str, confirm_over_2000: bool = False) -> OrderResult:
    """Place an order only with a valid, unused preview id; orders over Rs 2,000 need an extra confirmation."""
    return OrderResult(**commerce.place_order(_user(), confirmation_id, confirm_over_2000))


@mcp.tool()
def track_order(order_id: str) -> OrderResult:
    """Track an order owned by the authenticated user."""
    return OrderResult(**commerce.track_order(_user(), order_id))


@mcp.tool()
def get_order_history() -> list[OrderResult]:
    """Get recent orders belonging only to the authenticated user for preference memory."""
    return [OrderResult(**order) for order in commerce.list_orders(_user())]


@mcp.tool()
def cancel_order(order_id: str) -> OrderResult:
    """Cancel an order that is still PLACED or ACCEPTED."""
    return OrderResult(**commerce.cancel_order(_user(), order_id))


class AuthenticatedMcpApp:
    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        headers = dict(scope.get("headers", []))
        raw = headers.get(b"authorization", b"").decode("latin-1")
        scheme, _, token = raw.partition(" ")
        user = commerce.user_for_token(token) if scheme.lower() == "bearer" and token else None
        if user is None:
            body = json.dumps({"error": "Valid bearer token required"}).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        marker = CURRENT_USER.set(user)
        try:
            await self.app(scope, receive, send)
        finally:
            CURRENT_USER.reset(marker)
