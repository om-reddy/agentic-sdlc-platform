"""The dashboard's main navigation, defined once and rendered by the base layout."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NavItem:
    """One navigation entry. Unavailable items are shown as "Soon" and are not links."""

    key: str
    label: str
    path: str
    available: bool


NAV_ITEMS: tuple[NavItem, ...] = (
    NavItem("overview", "Overview", "/", available=True),
    NavItem("runs", "Runs", "/runs", available=True),
    NavItem("agents", "Agents", "/agents", available=True),
    NavItem("workflow", "Workflow", "/workflow", available=True),
    NavItem("artifacts", "Artifacts", "/artifacts", available=True),
    NavItem("about", "About", "/about", available=False),
)
