# ADR-0005: Deterministic synthetic demo data

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

The dashboard needs realistic workflow data before live agents exist, and the public demo
must run without API keys or cost. Tests need known values to assert against. All examples
must be fictional and contain no information from any real company.

## Decision

- Generate demo data in code (`demo/seed.py`, `demo/scenarios.py`) for **Acme Bookstore, a
  fictional company**, with eight invented feature requests.
- Use a **fixed random seed** (`random.Random(42)`) and fixed outcome proportions, so the same
  inputs always produce the same records. The default generates 32 runs over the 30 days
  before a reference date: succeeded runs (some with a review-and-rework loop), runs failed at
  testing, runs rejected at the design approval gate, one running and one awaiting approval.
- At startup the application **replaces all simulated records** in one transaction, with
  dates relative to the current UTC date (or `AGENTIC_SDLC_DEMO_DATE`), so the demo always
  looks recent. Live records are never modified.
- Token counts are simulated, and costs use **illustrative** prices ($3 per million input
  tokens and $15 per million output tokens). They are labelled as illustrative wherever they
  appear.
- The interface labels all synthetic data: a site-wide banner, "Simulated" badges on each
  section, and the execution mode on every run.

## Alternatives considered

- **Recorded real agent runs.** Not available yet; planned as the record-and-replay demo mode
  (roadmap Stage 10).
- **Random data on each start.** Looks lively, but makes tests and screenshots unrepeatable.
- **Static fixture files.** Deterministic, but harder to keep consistent with the domain
  rules than generating validated models in code.

## Consequences

- Tests assert exact values (for example a 77% success rate and 6 runs with rework for the
  default seed), so metric regressions are caught.
- Every visitor sees the same data for a given date.
- Metrics describe synthetic behaviour, not real agent performance or real costs. Real
  numbers will only exist once live execution is implemented.
