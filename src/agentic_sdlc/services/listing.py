"""Building blocks shared by every filtered, paginated list page (runs, agents, artifacts).

- ``ListFilters`` reads filters from a query string: blank form fields mean "no filter",
  invalid values raise a validation error (shown as a friendly 400 page), and
  ``query_string()`` rebuilds links that keep the current filters.
- ``Page`` holds one page of results plus the numbers templates need for pagination.
- ``clamp_page`` turns a requested page number into a valid one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, Field, field_validator

ID_PATTERN = r"^[A-Za-z0-9_-]+$"
"""Allowed characters for record IDs taken from URLs and query strings."""

ID_MAX_LENGTH = 64


class ListFilters(BaseModel):
    """Base class for list filters. Subclasses add their own optional filter fields."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    page: int = Field(default=1, ge=1, le=10_000)

    @field_validator("*", mode="before")
    @classmethod
    def _blank_means_no_filter(cls, value: object) -> object:
        # An empty <select> or <input> submits "field=": treat it as "not filtered".
        return None if value == "" else value

    @property
    def is_filtered(self) -> bool:
        """True when any filter other than the page number is set."""
        return any(value is not None for name, value in self if name != "page")

    def query_string(self, *, page: int | None = None, exclude: Sequence[str] = ()) -> str:
        """Query string reproducing these filters, optionally for a different page.

        ``exclude`` drops the named filters and keeps the rest, for "remove this filter"
        links. Parameters appear in field order; page 1 is left out because it is the default.
        """
        values = self.model_dump(mode="json", exclude={"page", *exclude})  # enums/dates -> text
        params = {name: str(value) for name, value in values.items() if value is not None}
        target_page = self.page if page is None else page
        if target_page > 1:
            params["page"] = str(target_page)  # last, so links read naturally (…&page=2)
        return urlencode(params)


def clamp_page(requested: int, total: int, page_size: int) -> int:
    """The requested page, or the last page if it is past the end (page 1 when empty)."""
    return min(requested, max(1, ceil(total / page_size)))


@dataclass(frozen=True)
class Page[T, F: ListFilters]:
    """One page of list results."""

    items: tuple[T, ...]
    total: int
    page: int
    page_size: int
    filters: F

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    @property
    def pages(self) -> int:
        return max(1, ceil(self.total / self.page_size))

    @property
    def has_previous(self) -> bool:
        return self.page > 1

    @property
    def has_next(self) -> bool:
        return self.page < self.pages

    @property
    def first_index(self) -> int:
        """1-based position of the first row on this page (0 when there are no rows)."""
        return self.offset + 1 if self.items else 0

    @property
    def last_index(self) -> int:
        return self.offset + len(self.items)
