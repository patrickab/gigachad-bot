# `agents/package.json`

Makes the agent definitions and their hand-over contracts a workspace package that the factory depends on.

Consumes:
- harness-bridge as a workspace dependency, whose schema kit the contracts are written and checked with

Provides:
- The package `agent-definitions`, on which the factory depends, so that a factory release holds it
- The export `agent-definitions/contracts`, the contracts agents hand over their results with

## Directory

- [`agents/`](../agents.md)
