import pytest
from acme_bookstore.catalog import Catalog
from acme_bookstore.models import Book, StoreError


@pytest.fixture
def catalog() -> Catalog:
    catalog = Catalog()
    catalog.add(Book("b1", "The Paper Lighthouse", "Mara Quillfeather", 1499), stock=5)
    catalog.add(Book("b2", "A Map of Quiet Rivers", "Tobin Ashgrove", 1250), stock=0)
    catalog.add(Book("b3", "Lighthouse Recipes", "Ines Fairwick", 2100, discontinued=True), stock=2)
    return catalog


def test_search_matches_title_or_author_and_ignores_case(catalog: Catalog) -> None:
    assert [book.book_id for book in catalog.search("PAPER")] == ["b1"]
    assert [book.book_id for book in catalog.search("ashgrove")] == ["b2"]


def test_search_hides_discontinued_books_but_a_direct_link_still_works(catalog: Catalog) -> None:
    assert [book.book_id for book in catalog.search("lighthouse")] == ["b1"]
    assert catalog.get("b3").title == "Lighthouse Recipes"


def test_blank_search_finds_nothing(catalog: Catalog) -> None:
    assert catalog.search("  ") == []


def test_only_books_in_stock_and_on_sale_are_available(catalog: Catalog) -> None:
    assert [catalog.is_available(book_id) for book_id in ("b1", "b2", "b3")] == [True, False, False]


def test_unknown_books_are_reported(catalog: Catalog) -> None:
    with pytest.raises(StoreError, match="can't find"):
        catalog.get("missing")
