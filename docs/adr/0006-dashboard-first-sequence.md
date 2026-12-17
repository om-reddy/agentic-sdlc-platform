# ADR-0006: Dashboard-first implementation sequence

- **Status:** Accepted
- **Date:** 2026-12-15

## Context

The [roadmap](../roadmap.md) builds the platform bottom-up: project foundation, then a single
agent, tools, orchestration, specialized agents, review, approvals, observability, and only
then a dashboard (Stage 9) and deployment (Stage 10). That order means nothing can be seen or
evaluated from outside until late in the project.

## Decision

Insert **Stage 1B, a demo dashboard**, immediately after the project foundation. It is
delivered in milestones A–H (tooling; domain and storage; web foundation; overview and runs;
agents, workflow and artifacts; documentation; CI; deployment) using deterministic synthetic
data (ADR-0005).

This changes the **order** of work, not the plan: the original ten stages remain, and the
live-agent stages (2–8) are still to be built. Stage 1B follows these rules:

- It uses the same domain models and database schema that live runs will use (ADR-0003),
  so the dashboard is the real one, not a mock-up.
- All synthetic data is clearly labelled; no page implies that agents are running.
- Items that belong to later stages keep their place: CI is part of Stage 2 and deployment
  part of Stage 10. Stage 1B milestones G and H deliver them early for the demo.

## Alternatives considered

- **Follow the roadmap strictly.** Lowest rework risk, but no visible result for a long time.
- **A static mock-up or slides.** Fast, but proves nothing about the data model or
  architecture.
- **Build live agents and the dashboard together.** Couples two uncertain efforts and delays
  both.

## Consequences

- The data model, storage, security posture and user interface are validated early, and the
  live-agent stages build against a working dashboard.
- Some roadmap items are partially complete ahead of their stage (for example the read-only
  parts of the Stage 9 dashboard); the roadmap marks them as in progress, not done.
- Stage 1 items that were deferred because the demo does not need them (a `check` command,
  `.env.example` and API-key settings) are completed when live agent integration starts.
- Simulated data must stay clearly separated from live data as the live stages land.
