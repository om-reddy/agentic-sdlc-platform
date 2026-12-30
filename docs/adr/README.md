# Architecture Decision Records

Each significant architectural decision is recorded as a short ADR: the context, the
decision, the alternatives considered and the consequences. ADRs are not edited after they
are accepted; a later decision that changes one supersedes it with a new record. A small
correction can instead be added at the end as a dated amendment. The original text stays as it was.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-python-application-stack.md) | Python application stack | Accepted |
| [0002](0002-sqlite-with-repository-layer.md) | SQLite storage behind a repository layer | Accepted |
| [0003](0003-pydantic-domain-models.md) | Pydantic domain models shared by simulated and live runs | Accepted |
| [0004](0004-read-only-dashboard-security.md) | Read-only public dashboard and its security posture | Accepted |
| [0005](0005-deterministic-synthetic-data.md) | Deterministic synthetic demo data | Accepted |
| [0006](0006-dashboard-first-sequence.md) | Dashboard-first implementation sequence | Accepted |
| [0007](0007-render-free-web-service-deployment.md) | Public demo on a Render Free web service | Accepted; plan changed by [0010](0010-paid-instance-and-custom-domain.md) |
| [0008](0008-llm-client-without-agent-framework.md) | Provider-neutral LLM client on the Anthropic SDK, without an agent framework | Accepted |
| [0009](0009-tool-use-loop-and-workspace-sandbox.md) | Tool-use loop, structured output and workspace sandbox | Accepted |
| [0010](0010-paid-instance-and-custom-domain.md) | Paid Render instance and a custom domain for the public demo | Accepted |
| [0011](0011-workflow-orchestration-and-run-state.md) | Sequential workflow orchestration with persistent run state and a run-wide token budget | Accepted; partly superseded by [0012](0012-run-store-connections-and-commit-reconciliation.md) and [0013](0013-workflow-engine-ownership-and-recovery.md) |
| [0012](0012-run-store-connections-and-commit-reconciliation.md) | Run store connections, commit reconciliation and conservative charges | Accepted; amended 2026-12-29 |
| [0013](0013-workflow-engine-ownership-and-recovery.md) | Workflow engine: ownership, compatibility and recovery | Accepted; amended 2026-12-30 |

Decisions planned in [the roadmap](../roadmap.md), such as the observability design, will
receive the next free numbers when they are made.
