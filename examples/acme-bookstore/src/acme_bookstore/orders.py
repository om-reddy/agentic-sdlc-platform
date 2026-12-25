"""Placing orders and listing them for the account page."""

from acme_bookstore.accounts import Accounts
from acme_bookstore.cart import Cart
from acme_bookstore.catalog import Catalog
from acme_bookstore.models import Order, OrderLine, StoreError


class OrderService:
    """Turns carts into orders."""

    def __init__(self, catalog: Catalog, accounts: Accounts) -> None:
        self._catalog = catalog
        self._accounts = accounts
        self._orders: list[Order] = []

    def place_order(self, customer_id: str | None, cart: Cart) -> Order:
        """Place an order for a signed-in customer, then empty the cart."""
        customer = self._accounts.require_signed_in(customer_id)
        if not cart.items:
            raise StoreError("Your cart is empty.")
        # Check every line first, so a failed order changes nothing.
        for item in cart.items:
            available = self._catalog.is_available(item.book_id)
            if not available or item.quantity > self._catalog.stock_of(item.book_id):
                raise StoreError("A book in your cart is no longer available.")

        lines = tuple(
            OrderLine(item.book_id, item.quantity, self._catalog.get(item.book_id).price_cents)
            for item in cart.items
        )
        for line in lines:
            self._catalog.reduce_stock(line.book_id, line.quantity)
        order = Order(f"order-{len(self._orders) + 1}", customer.customer_id, lines)
        self._orders.append(order)
        cart.clear()
        return order

    def orders_for(self, customer_id: str | None) -> list[Order]:
        """The signed-in customer's orders, newest first."""
        customer = self._accounts.require_signed_in(customer_id)
        return [o for o in reversed(self._orders) if o.customer_id == customer.customer_id]
