# Product overview

Acme Bookstore sells printed books online. Its goal for this year is to help customers come back
and finish purchases that they started thinking about earlier.

## Customers

| Type | What they can do |
|---|---|
| Guest | Browse and search the catalog, and fill a cart |
| Signed-in customer | Everything a guest can do, plus place orders and see the account page |

The account page shows the customer's name, email address and past orders.

## Features today

- **Catalog:** search by title or author, ignoring upper and lower case. Discontinued books don't
  appear in search results, but their pages stay available through a direct link.
- **Cart:** add and remove books, and see the total.
- **Orders:** turn a cart into an order. Stock is reduced when the order is placed.

## Business rules

1. Prices are stored in whole cents, in a single currency.
2. A cart holds at most 10 copies of the same book.
3. A book that is out of stock or discontinued can't be added to a cart.
4. A cart can't hold more copies of a book than are in stock.
5. Only signed-in customers can place an order.
6. An order keeps the price that the customer paid, even if the book's price changes later.

## Known gaps

- Customers can't save a book for later. Support receives regular requests for this.
- A cart belongs to one visit. It isn't saved when the customer leaves.
- The store sends no email or other notifications.
- Nothing has been decided about how saved books should behave when they go out of stock, are
  discontinued or change price.
