"""The books on sale and how many of each are in stock."""

from acme_bookstore.models import Book, StoreError


class Catalog:
    """Finds and searches books, and tracks stock."""

    def __init__(self) -> None:
        self._books: dict[str, Book] = {}
        self._stock: dict[str, int] = {}

    def add(self, book: Book, stock: int) -> None:
        """Add a book, or replace the details and stock of an existing one."""
        if stock < 0:
            raise ValueError("stock must not be negative")
        self._books[book.book_id] = book
        self._stock[book.book_id] = stock

    def get(self, book_id: str) -> Book:
        """Return a book, including a discontinued one."""
        if book_id not in self._books:
            raise StoreError("We can't find that book.")
        return self._books[book_id]

    def search(self, text: str) -> list[Book]:
        """Books whose title or author contains the text, sorted by title."""
        wanted = text.strip().casefold()
        if not wanted:
            return []
        matches = [
            book
            for book in self._books.values()
            if not book.discontinued
            and (wanted in book.title.casefold() or wanted in book.author.casefold())
        ]
        return sorted(matches, key=lambda book: book.title)

    def stock_of(self, book_id: str) -> int:
        """Number of copies in stock."""
        self.get(book_id)
        return self._stock[book_id]

    def is_available(self, book_id: str) -> bool:
        """Whether the book can be bought now."""
        return not self.get(book_id).discontinued and self.stock_of(book_id) > 0

    def reduce_stock(self, book_id: str, quantity: int) -> None:
        """Take sold copies out of stock."""
        if quantity > self.stock_of(book_id):
            raise StoreError("There aren't enough copies in stock.")
        self._stock[book_id] -= quantity
