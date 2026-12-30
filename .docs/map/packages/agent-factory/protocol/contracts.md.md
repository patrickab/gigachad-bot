# `packages/agent-factory/protocol/contracts.md`

Factory rules for handing work over: checks for cross-repository contracts and naming what the receiver reads first.

Consumes:
- The provider repository's gates
- The map views a receiver is started with from the `reads` of a hand-over

Provides:
- What the check of a contract another repository consumes is: a command that uses the provided entry the way the consumer does, run in the provider's gates
- How `reads` are named: directories and files the receiver should know, reduced views by default, `full` only where it needs interfaces
- That the answer names paths that do not exist, so a typo is corrected while a file still to be created is fine

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
