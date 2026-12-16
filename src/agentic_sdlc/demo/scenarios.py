"""Fictional Acme Bookstore feature scenarios and the artifact text generated for them.

Everything here is invented for demonstration. Acme Bookstore is a fictional company; all
teams, requirements, designs and code are original and describe no real system.
"""

import re
from dataclasses import dataclass

from agentic_sdlc.domain.models import Priority


@dataclass(frozen=True)
class Scenario:
    """A fictional feature request and the details used to generate its artifacts."""

    slug: str
    title: str
    summary: str
    requested_by: str  # a fictional team, never a real person
    priority: Priority
    module: str  # the fictional Acme Bookstore module the coding agent changes
    entity: str  # the main data model, used in generated design notes and code
    required_fields: tuple[str, ...]
    user_stories: tuple[str, ...]


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        slug="wishlist",
        title="Customer wishlist",
        summary=(
            "Let signed-in customers save books to a wishlist, view it on their account "
            "page, and move items to the cart."
        ),
        requested_by="Storefront Product",
        priority=Priority.HIGH,
        module="wishlist",
        entity="WishlistItem",
        required_fields=("customer_id", "book_id"),
        user_stories=(
            "As a signed-in customer, I want to save a book to my wishlist so that I can "
            "find it later.",
            "As a customer, I want to move a wishlist item to my cart so that I can buy it "
            "quickly.",
        ),
    ),
    Scenario(
        slug="gift-cards",
        title="Digital gift cards",
        summary=(
            "Sell digital gift cards delivered by email and let recipients redeem them at checkout."
        ),
        requested_by="Payments",
        priority=Priority.HIGH,
        module="gift_cards",
        entity="GiftCard",
        required_fields=("purchaser_id", "amount_cents", "recipient_email"),
        user_stories=(
            "As a customer, I want to buy a digital gift card for a friend so that they can "
            "choose their own books.",
            "As a recipient, I want to redeem my gift card at checkout so that the balance "
            "pays for my order.",
        ),
    ),
    Scenario(
        slug="author-search",
        title="Search by author",
        summary=(
            "Let customers search the catalog by author name, with partial and "
            "accent-insensitive matching."
        ),
        requested_by="Storefront Product",
        priority=Priority.MEDIUM,
        module="author_search",
        entity="AuthorQuery",
        required_fields=("query", "page"),
        user_stories=(
            "As a customer, I want to search by author name so that I can find every book "
            "by a writer I like.",
            "As a customer, I want partial and accent-insensitive matches so that small "
            "typos still find results.",
        ),
    ),
    Scenario(
        slug="order-export",
        title="Order history export",
        summary="Let customers download their order history as a CSV file from their account.",
        requested_by="Customer Experience",
        priority=Priority.LOW,
        module="order_export",
        entity="OrderExport",
        required_fields=("customer_id", "date_from", "date_to"),
        user_stories=(
            "As a customer, I want to download my order history as CSV so that I can track "
            "my spending.",
            "As a customer, I want the export to include dates, titles and totals so that it "
            "is useful in a spreadsheet.",
        ),
    ),
    Scenario(
        slug="low-stock-alerts",
        title="Low-stock alerts",
        summary="Alert store managers when a title's stock falls below its reorder threshold.",
        requested_by="Store Operations",
        priority=Priority.MEDIUM,
        module="stock_alerts",
        entity="StockAlert",
        required_fields=("store_id", "book_id", "threshold"),
        user_stories=(
            "As a store manager, I want an alert when a title falls below its reorder "
            "threshold so that shelves stay stocked.",
            "As a store manager, I want to set thresholds per title so that alerts match "
            "local demand.",
        ),
    ),
    Scenario(
        slug="review-moderation",
        title="Review moderation queue",
        summary=(
            "Hold new customer reviews in a queue so staff can approve or reject them "
            "before they are published."
        ),
        requested_by="Customer Experience",
        priority=Priority.MEDIUM,
        module="review_moderation",
        entity="ReviewSubmission",
        required_fields=("review_id", "customer_id", "rating"),
        user_stories=(
            "As a staff member, I want new reviews held for moderation so that inappropriate "
            "content is never published.",
            "As a customer, I want to be told when my review is published so that I know it "
            "was accepted.",
        ),
    ),
    Scenario(
        slug="reading-lists",
        title="Staff reading lists",
        summary="Let staff publish curated reading lists that customers can browse and share.",
        requested_by="Merchandising",
        priority=Priority.LOW,
        module="reading_lists",
        entity="ReadingList",
        required_fields=("curator_id", "title", "book_ids"),
        user_stories=(
            "As a staff member, I want to publish a curated reading list so that customers "
            "discover new books.",
            "As a customer, I want to share a reading list link so that friends can see it.",
        ),
    ),
    Scenario(
        slug="store-pickup",
        title="Buy online, pick up in store",
        summary=(
            "Let customers choose in-store pickup at checkout and notify them when the "
            "order is ready."
        ),
        requested_by="Store Operations",
        priority=Priority.HIGH,
        module="store_pickup",
        entity="PickupOrder",
        required_fields=("order_id", "store_id"),
        user_stories=(
            "As a customer, I want to choose in-store pickup at checkout so that I avoid "
            "shipping costs.",
            "As a customer, I want a notification when my order is ready so that I know "
            "when to collect it.",
        ),
    ),
)

REJECTION_COMMENTS: tuple[str, ...] = (
    "Scope is too broad for one release; split it into two smaller requests.",
    "The design stores personal data without a retention policy; please add one.",
    "This duplicates logic in the existing catalog service; reuse that service instead.",
    "Missing a rollback plan for the database migration; revise before coding starts.",
)


def snake_case(name: str) -> str:
    """Convert a CamelCase name to snake_case, e.g. ``WishlistItem`` -> ``wishlist_item``."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def requirements_doc(s: Scenario) -> str:
    """User stories and acceptance criteria produced by the requirements agent."""
    stories = "\n".join(f"- **US-{i}:** {story}" for i, story in enumerate(s.user_stories, 1))
    return f"""# Requirements: {s.title}

**Request:** {s.summary}
**Requested by:** {s.requested_by} (Acme Bookstore, fictional)
**Priority:** {s.priority.value}

## User stories
{stories}

## Acceptance criteria
- Every user story is covered by automated tests.
- Invalid input is rejected with a clear error message.
- No personal data is written to application logs.

## Out of scope
- Changes to payment processing or third-party integrations.
"""


def design_note(s: Scenario) -> str:
    """Design note and task list produced by the architecture agent."""
    return f"""# Design note: {s.title}

## Approach
Add a self-contained `{s.module}` module with a `{s.entity}` model, a service layer for
business rules, and endpoints registered with the existing storefront API.

## Components
| File | Responsibility |
|---|---|
| `acme_bookstore/{s.module}/models.py` | `{s.entity}` data model and validation |
| `acme_bookstore/{s.module}/service.py` | Business rules |
| `acme_bookstore/{s.module}/api.py` | HTTP endpoints |

## Risks and mitigations
- **Database migration:** additive only (new table), so it can be rolled back safely.
- **Input validation:** all fields validated in the service layer before storage.

## Tasks
1. Add the `{s.entity}` model and migration.
2. Implement the service with validation of: {", ".join(s.required_fields)}.
3. Add API endpoints and tests.
"""


def code_diff(s: Scenario, revision: int = 1) -> str:
    """A unified diff of the change produced by the coding agent."""
    fields = ", ".join(f'"{name}"' for name in s.required_fields)
    function = f"create_{snake_case(s.entity)}"
    error_line = (
        '        raise ValueError(f"missing required fields: {sorted(missing)}")'
        if revision == 1
        # Revision 2 addresses the review finding: report field names only, never values.
        else "        raise ValueError(f\"missing required fields: {', '.join(sorted(missing))}\")"
    )
    body = [
        f'"""Business rules for {s.title.lower()} (fictional Acme Bookstore example)."""',
        "",
        f"from acme_bookstore.{s.module}.models import {s.entity}",
        "",
        f"REQUIRED_FIELDS = frozenset({{{fields}}})",
        "",
        "",
        f"def {function}(payload: dict[str, object]) -> {s.entity}:",
        f'    """Validate the payload and create a new {s.entity}."""',
        "    missing = REQUIRED_FIELDS - payload.keys()",
        "    if missing:",
        error_line,
        f"    return {s.entity}(**payload)",
    ]
    path = f"acme_bookstore/{s.module}/service.py"
    header = [
        f"diff --git a/{path} b/{path}",
        "new file mode 100644",
        "--- /dev/null",
        f"+++ b/{path}",
        f"@@ -0,0 +1,{len(body)} @@",
    ]
    return "\n".join(header + [f"+{line}" for line in body]) + "\n"


def review_report(s: Scenario, *, changes_requested: bool, attempt: int) -> str:
    """Code review findings produced by the review agent."""
    path = f"acme_bookstore/{s.module}/service.py"
    if changes_requested:
        verdict = "Changes requested"
        findings = (
            f"| medium | `{path}` | Error message formatting should list field names "
            "clearly and never echo submitted values. |\n"
            f"| low | `{path}` | Add a test for an empty payload. |"
        )
    else:
        verdict = "Approved"
        findings = f"| low | `{path}` | Consider a docstring example for the public function. |"
    return f"""# Code review: {s.title} (attempt {attempt})

**Verdict:** {verdict}

## Findings
| Severity | File | Finding |
|---|---|---|
{findings}
"""


def testing_report(s: Scenario, *, passed: int, failed: int) -> str:
    """Test execution summary produced by the test agent."""
    lines = [
        f"# Test report: {s.title}",
        "",
        f"**Result:** {passed} passed, {failed} failed",
        f"**Command:** `pytest tests/{s.module}`",
    ]
    if failed:
        function = f"create_{snake_case(s.entity)}"
        lines += [
            "",
            "## Failures",
            f"- `test_{function}_rejects_duplicate`: AssertionError: expected ValueError, "
            "but the duplicate was accepted",
        ]
    return "\n".join(lines) + "\n"


def release_notes(s: Scenario) -> str:
    """Release notes prepared by the orchestrator after the release is approved."""
    return f"""# Release notes: {s.title}

- **New:** {s.summary}
- **Quality gates passed:** design approved, code review approved, all tests passed,
  release approved.
"""
