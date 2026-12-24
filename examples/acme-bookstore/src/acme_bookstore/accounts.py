"""Customer accounts. Signing in itself happens in the web layer, outside this project."""

from acme_bookstore.models import Customer, StoreError


class Accounts:
    """Finds customers and checks that someone is signed in."""

    def __init__(self) -> None:
        self._customers: dict[str, Customer] = {}

    def add(self, customer: Customer) -> None:
        """Register a customer."""
        if customer.customer_id in self._customers:
            raise ValueError("the customer already exists")
        self._customers[customer.customer_id] = customer

    def require_signed_in(self, customer_id: str | None) -> Customer:
        """Return the signed-in customer. ``None`` means the visitor is a guest."""
        if customer_id is None or customer_id not in self._customers:
            raise StoreError("Please sign in to continue.")
        return self._customers[customer_id]
