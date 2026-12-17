"""Tests for the shared list helpers: filters from query strings, pages and clamping."""

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import AgentRole, StageStatus
from agentic_sdlc.services.executions import ExecutionFilters
from agentic_sdlc.services.listing import ListFilters, Page, clamp_page


class TestListFilters:
    def test_defaults_to_first_page_and_no_filters(self) -> None:
        filters = ExecutionFilters()
        assert filters.page == 1
        assert not filters.is_filtered
        assert filters.query_string() == ""

    def test_blank_values_mean_no_filter(self) -> None:
        filters = ExecutionFilters.model_validate({"agent": "", "status": "", "stage": ""})
        assert not filters.is_filtered

    def test_query_string_keeps_filters_and_puts_page_last(self) -> None:
        filters = ExecutionFilters(agent=AgentRole.REVIEW, status=StageStatus.FAILED, page=2)
        assert filters.query_string() == "agent=review_agent&status=failed&page=2"
        assert filters.query_string(page=1) == "agent=review_agent&status=failed"
        assert filters.query_string(page=3).endswith("&page=3")

    def test_unknown_query_parameters_are_ignored(self) -> None:
        assert not ExecutionFilters.model_validate({"utm_source": "newsletter"}).is_filtered

    @pytest.mark.parametrize("page", ["0", "-1", "abc", "10001"])
    def test_invalid_page_numbers_are_rejected(self, page: str) -> None:
        with pytest.raises(ValidationError):
            ListFilters.model_validate({"page": page})


class TestPaging:
    @pytest.mark.parametrize(
        ("requested", "total", "expected"),
        [(1, 0, 1), (5, 0, 1), (2, 30, 2), (3, 30, 2), (99, 31, 3)],
    )
    def test_clamp_page(self, requested: int, total: int, expected: int) -> None:
        assert clamp_page(requested, total, page_size=15) == expected

    def test_page_numbers(self) -> None:
        page = Page(items=(1, 2), total=17, page=2, page_size=15, filters=ListFilters(page=2))
        assert (page.pages, page.offset, page.first_index, page.last_index) == (2, 15, 16, 17)
        assert page.has_previous and not page.has_next

    def test_empty_page(self) -> None:
        page: Page[int, ListFilters] = Page((), 0, 1, 15, ListFilters())
        assert (page.pages, page.first_index, page.last_index) == (1, 0, 0)
        assert not page.has_previous and not page.has_next

    def test_query_string_can_exclude_filters(self) -> None:
        filters = ExecutionFilters(agent=AgentRole.REVIEW, status=StageStatus.FAILED, page=3)
        assert filters.query_string(page=1, exclude=["agent"]) == "status=failed"
        assert filters.query_string(exclude=["agent", "status"]) == "page=3"
