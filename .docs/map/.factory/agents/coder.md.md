# `.factory/agents/coder.md`

Instructions for the coding agent that implements a factory task in this repository.

They say what to read first, where code belongs, which tests to run and what the agent must leave to the factory. For a task in a wave (a group of tasks merged together) the factory checks lint and types after each turn and sends failures back to the agent; the review and the full test suite come once per wave. A task outside a wave is checked when it merges.

Consumes:
- AGENTS.md and the context documents under `.docs/`, which the agent is told to read before editing
- factory/gates.sh, run through `factory slot`, for the tests of what the agent changed

Provides:
- The repository-specific part of a coder's behaviour

Invariants:
- The coder is told to never commit, push, switch branches or discard changes: the factory commits when the task merges
- The coder is told to never edit factory.yaml or .factory/; the factory refuses and sends back a change under .factory/, but not one of factory.yaml, which is not on its list of protected paths
- The coder is told to never start a dev server: the task view starts a preview on demand
- The coder runs single test files only, never a whole suite or the affected-tests run

Facts:
- It has the coder read three `.docs` documents before editing, while AGENTS.md says to read a document only when the task touches its topic

## Directory

- [`.factory/agents/`](../agents.md)
