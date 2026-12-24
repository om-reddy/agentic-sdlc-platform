# Acme Bookstore

A small online bookstore, used as the sample project for the Agentic SDLC Platform.

**Everything here is fictional.** Acme Bookstore, its customers, books and rules were invented for
this repository and describe no real company or system.

The code is a simplified store core: a catalog, customer accounts, a shopping cart and orders. It
keeps its data in memory and uses only the Python standard library. There is no website, database
or payment provider.

## Where to look

| Path | Contents |
|---|---|
| `docs/product.md` | Who the customers are, what the store does today, its business rules and known gaps |
| `docs/architecture.md` | Modules, how an order is placed, and coding conventions |
| `src/acme_bookstore/` | The code |
| `tests/` | Unit tests for the cart and the catalog |

## Running the tests

From this folder, with Python 3.12 or later and pytest installed:

```bash
PYTHONPATH=src python -m pytest tests
```
