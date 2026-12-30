# `packages/agent-factory/protocol/architect.md`

Factory instructions for the architect, who links goals of open plans and writes contracts before building starts.

Consumes:
- The map's index and the reduced view of every directory in the system prompt, without their files
- The brief with the graph of open plans and its revision, the plan with its specifications and the existing contracts
- The tools `contract_write`, `graph.apply`, `graph.get`, `graph.goal`, `waves.list`, `intercom` and `architect_done`

Provides:
- The architect's rights over links: its own plan's goals, started or not, and other open plans' goals that have not started; it moves no goal
- That split or moved goals and changes of a started goal's links go into `proposals`, contradicting goals into `goal_conflicts`
- That the hand-over's `commit` is the message of the commit landing the whole plan: what the plan is for and how it is designed, for a reader of the repository's history
- That the factory tells other changed plans itself, so each link's `reason` is written for that plan's supervisor
- That the `reads` of a specification in the hand-over decide which map views its orchestrator starts with beside the index

Facts:
- A batch refused as `stale:` is rebuilt from a fresh graph, never resent with a new revision
- `intercom` reaches only the plan's supervisor, and an agreement counts only once it is in the graph, a specification or a contract

## Directory

- [`packages/agent-factory/protocol/`](../protocol.md)
