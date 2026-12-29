# `packages/agent-factory/protocol/hand-over.md`

Factory rule that an agent's result counts only when handed over through the named tool.

Consumes:
- The hand-over tool that the agent's instructions or the turn name

Provides:
- That the hand-over call is the last act of a turn, the final message reaches nobody and a refused call is fixed and repeated

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
