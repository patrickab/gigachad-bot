# `packages/agent-factory/protocol/goal-links.md`

Tells planning agents when one goal should be linked to another and how to read and change that graph.

A goal is one specification of a plan, built by one wave of coding tasks; a link holds that wave back until the needed goal is there. Every planning agent gets these rules so that only links that are needed are set.

Consumes:
- The `factory` tool's actions `graph.get`, `graph.goal`, `graph.apply`, `waves.get`, `tasks.get` and `tasks.diff`

Provides:
- Which kinds of shared work need a link and which do not
- How branches of linked waves and plans follow one another
- The form of a batch of graph changes and what a `stale:` or loop refusal means

Facts:
- It is the one home of what agents are told about links
- A need for only part of another goal means splitting that goal, which is proposed to its plan's supervisor, never done by the agent itself

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
