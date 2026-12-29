# `.factory/agents/reviewer.md`

Instructions for the agent that reviews a factory task's change in this repository, read-only.

The reviewer judges a patch against what the task asked for and the repository's rules, and hands its findings over as a verdict.

Consumes:
- AGENTS.md as the rules a change is held to
- The `submit_verdict` tool, whose severity field (critical, high, medium) defines how findings are rated

Provides:
- The repository's own review instructions: each problem once, with file, line and severity

Invariants:
- The reviewer is told to answer only through `submit_verdict`; an empty list means the change is fine
- Style preferences the repository does not state are not findings

## Directory

- [`.factory/agents/`](../agents.md)
