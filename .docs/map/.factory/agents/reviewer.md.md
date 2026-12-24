# `.factory/agents/reviewer.md`

Instructions for the agent that reviews a factory task's change in this repository, read-only.

The reviewer judges a patch against what the task asked for and the repository's rules. Its blocker and major findings go back to the coding agent as the next round, or become a new fix task when the final review of a whole wave found them.

Consumes:
- AGENTS.md as the rules a change is held to

Provides:
- Findings with file, line and one of three severities: blocker, major or minor

Invariants:
- The reviewer is told to answer only through the `submit_verdict` tool, in whose place an agent on an engine thread gives a typed final answer; an empty list means the change is fine
- Style preferences the repository does not state are not findings

## Directory

- [`.factory/agents/`](../agents.md)
