# Architecture

The store core is a set of small Python modules without a framework. A web layer would call these
modules, but it isn't part of this project.

## Modules

| Module | Responsibility |
|---|---|
| `models.py` | Immutable data classes: `Book`, `Customer`, `CartItem`, `OrderLine` and `Order` |
| `catalog.py` | `Catalog`: finds and searches books, and tracks stock |
| `accounts.py` | `Accounts`: finds customers and checks that someone is signed in |
| `cart.py` | `Cart`: the books that one visitor wants to buy |
| `orders.py` | `OrderService`: turns a cart into an order and lists a customer's orders |

`models.py` imports nothing from the project. `catalog.py` and `accounts.py` depend only on
`models.py`. `cart.py` also uses the catalog, and `orders.py` uses all of them.

## Placing an order

1. `OrderService.place_order` receives a customer ID, or `None` for a guest, and a cart.
2. `Accounts.require_signed_in` rejects guests and unknown customers.
3. The service checks the stock for every line before it changes anything.
4. Stock is reduced, the order is stored, and the cart is emptied.

## Conventions

- Books and customers are referred to by ID (`book_id`, `customer_id`), not by object.
- Money is an integer number of cents, in fields that end in `_cents`.
- A broken business rule raises `StoreError` with a message that can be shown to the customer.
- Data is held in memory, so it is lost when the program stops. A new feature should keep its data
  behind one class, as `Catalog` and `Accounts` do, so that a database can replace it later.
- Every business rule has a unit test.
