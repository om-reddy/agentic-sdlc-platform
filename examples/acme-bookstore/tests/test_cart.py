import pytest
from acme_bookstore.accounts import Accounts
from acme_bookstore.cart import Cart
from acme_bookstore.catalog import Catalog
from acme_bookstore.models import Book, Customer, StoreError
from acme_bookstore.orders import OrderService


@pytest.fixture
def catalog() -> Catalog:
    catalog = Catalog()
    catalog.add(Book("b1", "The Paper Lighthouse", "Mara Quillfeather", 1499), stock=50)
    catalog.add(Book("b2", "A Map of Quiet Rivers", "Tobin Ashgrove", 1250), stock=3)
    catalog.add(Book("b3", "Clockwork Orchard", "Ines Fairwick", 2100), stock=0)
    return catalog


@pytest.fixture
def cart(catalog: Catalog) -> Cart:
    return Cart(catalog)


@pytest.fixture
def orders(catalog: Catalog) -> OrderService:
    accounts = Accounts()
    accounts.add(Customer("c1", "Robin Example", "robin@example.com"))
    return OrderService(catalog, accounts)


def test_the_total_adds_up_every_copy(cart: Cart) -> None:
    cart.add("b1", 2)
    cart.add("b2")
    assert cart.total_cents == 2 * 1499 + 1250


def test_a_cart_holds_at_most_ten_copies_of_a_book(cart: Cart) -> None:
    cart.add("b1", 10)
    with pytest.raises(StoreError, match="at most 10"):
        cart.add("b1")


def test_a_cart_cannot_hold_more_than_the_stock(cart: Cart) -> None:
    with pytest.raises(StoreError, match="enough copies"):
        cart.add("b2", 4)


def test_books_out_of_stock_cannot_be_added(cart: Cart) -> None:
    with pytest.raises(StoreError, match="available"):
        cart.add("b3")


def test_guests_can_fill_a_cart_but_not_place_an_order(cart: Cart, orders: OrderService) -> None:
    cart.add("b1")
    with pytest.raises(StoreError, match="sign in"):
        orders.place_order(None, cart)
    assert len(cart.items) == 1


def test_an_order_keeps_the_price_paid(cart: Cart, catalog: Catalog, orders: OrderService) -> None:
    cart.add("b2", 2)
    order = orders.place_order("c1", cart)
    catalog.add(Book("b2", "A Map of Quiet Rivers", "Tobin Ashgrove", 9999), stock=1)
    assert order.total_cents == 2500
    assert orders.orders_for("c1") == [order]
    assert cart.items == ()
