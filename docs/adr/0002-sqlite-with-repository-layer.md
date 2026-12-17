# ADR-0002: SQLite storage behind a repository layer

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

Workflow runs, stage executions, agent events, approval decisions and artifacts must be
stored and queried by the dashboard now, and by the orchestrator later. The data volume is
small, the deployment should need no separate database service, and the storage choice must
be replaceable without rewriting the dashboard.

## Decision

- Use **SQLite** through the Python standard library (`sqlite3`). No ORM.
- Keep **all SQL in one module**, `storage/repository.py` (`WorkflowRepository`). Services and
  routes call repository methods and receive Pydantic domain models, never database rows.
- Pass every value as a query parameter (`?` placeholders); table and column names in SQL
  text come only from code, never from input.
- Define the schema in `storage/schema.py` with `CHECK` constraints generated from the
  domain enums, foreign keys with `ON DELETE CASCADE`, and a schema version stored in
  `PRAGMA user_version`.
- The web application opens a **read-only connection per request** (`mode=ro`) through a
  FastAPI dependency, so request handlers cannot write even by mistake.

## Alternatives considered

- **PostgreSQL.** Better for concurrent writers and larger data, but requires a database
  service for local development and for the public demo.
- **An ORM (SQLAlchemy).** Adds a dependency and a second modelling layer alongside
  Pydantic; the schema is small enough for explicit SQL.
- **JSON files.** Simple, but no constraints, transactions or indexed queries.

## Consequences

- Zero-configuration local setup; the database is a single file under `data/` (ignored by
  git) that is recreated at startup.
- SQL is reviewed in one place, and tests use an in-memory database.
- Dashboard metrics currently load the relevant rows and aggregate in Python service
  functions. This is fast at demo scale; larger live datasets will need SQL aggregates and
  additional indexes, which are schema changes recorded in a later ADR.
- Moving to another database means reimplementing one repository class, not the services or
  pages.
