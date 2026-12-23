# `packages/agent-factory/roles/orchestrator.role.md`

Role file of the factory's wave orchestrator: its tools, closing handoff schema and the rules it plans and answers by.

Gives the orchestrator thread (src/wave/orchestrator.ts) its tools and the typed handoff that stands in for `orchestration_done` on an engine thread. Its prose rules cover cutting a goal into contracts and tasks, rulings, relays, and how a coder's question is answered.

Consumes:
- The parameters of Pi's orchestration_done (ORCHESTRATION_DONE_PARAMS, src/pi/reviewer-tool.ts)

Provides:
- The orchestrator role's tools (read-only file tools; factory server tools incl. factory, scout, contract_write, map_read, ask_supervisor, bash)
- The closing handoff schema (summary, decisions, deviations, owner_changes, breaking, follow_ups, limits)
- The rules the orchestrator works by

Invariants:
- The handoff schema must stay in step with orchestration_done's parameters
- A coder's question is answered only by the orchestrator's tasks.message to the asking task; ask_supervisor passes it on; orchestration_done only when the turn also changed the plan
- An answer turn on a thread sends its own schema (src/wave/orchestrator.ts), which carries no answer

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
