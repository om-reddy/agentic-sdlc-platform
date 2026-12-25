"""Data classes shared by every module. They hold data and contain no business rules."""

from dataclasses import dataclass


class StoreError(Exception):
    """A business rule was broken. The message can be shown to the customer."""


@dataclass(frozen=True)
class Book:
    book_id: str
    title: str
    author: str
    price_cents: int
    discontinued: bool = False


@dataclass(frozen=True)
class Customer:
    customer_id: str
    name: str
    email: str


@dataclass(frozen=True)
class CartItem:
    book_id: str
    quantity: int


@dataclass(frozen=True)
class OrderLine:
    book_id: str
    quantity: int
    unit_price_cents: int  # the price paid, kept even if the book's price changes later


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    lines: tuple[OrderLine, ...]

    @property
    def total_cents(self) -> int:
        return sum(line.quantity * line.unit_price_cents for line in self.lines)
