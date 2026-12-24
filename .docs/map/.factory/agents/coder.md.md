# `.factory/agents/coder.md`

Instructions for the coding agent that implements a factory task in this repository.

They say what to read first, where code belongs and what the agent must leave to the factory. After each turn the factory runs the repository's checks and a reviewer, and returns failures to the same agent as the next round.

Consumes:
- AGENTS.md and the context documents under `.docs/`, which the agent is told to read before editing

Provides:
- The repository-specific part of a coder's behaviour

Invariants:
- The coder never commits, pushes, switches branches or discards changes: the factory commits when the task merges
- The coder never edits factory.yaml or .factory/: such a change is refused and sent back
- The coder never starts a dev server: the task view starts a preview on demand

Facts:
- It names plain pytest for focused tests, while AGENTS.md names factory/gates.sh, which gives a hermetic run with a throwaway database

## Directory

- [`.factory/agents/`](../agents.md)
