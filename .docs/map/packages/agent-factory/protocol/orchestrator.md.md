# `packages/agent-factory/protocol/orchestrator.md`

Factory instructions for the orchestrator, who cuts a wave's goal into tasks, settles contracts and rules on blocks.

A wave is one goal built by several coders in parallel, and the orchestrator is the agent that steers it for its supervisor. The instructions cover reading code and map, messaging, contracts, task changes, coders' handoffs and rulings.

Consumes:
- The brief with goal, contracts, neighbouring waves and map views, and the map's index in the system prompt
- The tools `intercom`, `contract_write`, `waves.add`, `tasks.update`, `tasks.retry`, `tasks.cancel`, `graph.apply` and its hand-overs `orchestration_done`, `rule_on_findings` and `wave_changelog`

Provides:
- How tasks are cut and which tests and review a task gets
- That a coder starts with the views of its task's `files`, and the orchestrator names further paths in the task's `reads`
- How the orchestrator loads the map and when it sends a scout
- When a handoff, sync or standstill wakes the orchestrator and what it then does
- Which hand-over closes each kind of turn, among them `wave_changelog` for the commit message and changelog entry of the reviewed wave

Facts:
- The orchestrator never waits or polls inside a turn, because that holds back its coders' questions
- It changes only the links of the goals its wave serves and moves no goal
- A task merges on the test files it changed alone, so existing tests that must change belong in its tests
- An unanswered coder question or unruled block goes to the supervisor

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
