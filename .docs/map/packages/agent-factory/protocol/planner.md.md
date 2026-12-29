# `packages/agent-factory/protocol/planner.md`

Factory instructions for the planner, who changes links and goals across all open plans of a repository.

Consumes:
- The brief with the graph of open plans, the asked plans' goals, the request and waiting messages
- The tools `graph.apply`, `intercom` and `planner_done`

Provides:
- That the planner asks nobody, changes the graph itself and writes each reason for the changed plan's supervisor
- That a split is only proposed, to that plan's supervisor and in the hand-over

Facts:
- The factory announces the planner's changes itself
- A message to the planner starts no run; it is read at the next one

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
