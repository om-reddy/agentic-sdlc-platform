"""The shopping cart of one visitor, who may be a guest."""

from acme_bookstore.catalog import Catalog
from acme_bookstore.models import CartItem, StoreError

MAX_COPIES_PER_BOOK = 10


class Cart:
    """The books that one visitor wants to buy. It lasts for one visit."""

    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog
        self._quantities: dict[str, int] = {}

    @property
    def items(self) -> tuple[CartItem, ...]:
        """The cart's contents, in the order the books were first added."""
        return tuple(CartItem(book_id, count) for book_id, count in self._quantities.items())

    @property
    def total_cents(self) -> int:
        """The total at today's prices."""
        return sum(
            self._catalog.get(book_id).price_cents * count
            for book_id, count in self._quantities.items()
        )

    def add(self, book_id: str, quantity: int = 1) -> None:
        """Add copies of a book, within the store's limits."""
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        if not self._catalog.is_available(book_id):
            raise StoreError("This book isn't available right now.")
        new_quantity = self._quantities.get(book_id, 0) + quantity
        if new_quantity > MAX_COPIES_PER_BOOK:
            raise StoreError(f"You can buy at most {MAX_COPIES_PER_BOOK} copies of a book.")
        if new_quantity > self._catalog.stock_of(book_id):
            raise StoreError("There aren't enough copies in stock.")
        self._quantities[book_id] = new_quantity

    def remove(self, book_id: str) -> None:
        """Remove every copy of a book. Removing a book that isn't there does nothing."""
        self._quantities.pop(book_id, None)

    def clear(self) -> None:
        """Empty the cart."""
        self._quantities.clear()
