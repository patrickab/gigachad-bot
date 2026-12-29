# `packages/agent-factory/protocol/architect.md`

Factory instructions for the architect, who links a plan's goals and writes their contracts before building starts.

Consumes:
- The brief with the graph of open plans, the plan's specifications, the map views and existing contracts
- The tools `contract_write`, `graph.apply`, `intercom` and `architect_done`

Provides:
- The architect's limits: it sets links of its own plan's goals only, moves no goal and reaches only its plan's supervisor by message

Facts:
- An agreement with the supervisor counts only once it is in the graph, a specification or a contract

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
