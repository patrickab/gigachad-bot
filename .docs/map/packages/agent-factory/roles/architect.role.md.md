# `packages/agent-factory/roles/architect.role.md`

Prompt and built-in tools of the architect, the agent that defines the interfaces between a plan's parts.

A plan consists of specifications (goals), each built by its own wave. Where the plan's record asks for an architect, it runs before those waves are orchestrated and writes contracts, the agreed interfaces between them, so that all can be built in parallel. It also sets and removes the links (which goal needs which other's result) of its own plan's goals, and ends with its decisions and the contracts each specification provides and consumes.

Consumes:
- Model and thinking level from the factory at each run
- A brief with the graph of open plans, the plan, its specifications, the map's index and the existing contracts
- The goal-link rules (`roles/goal-links.md`), which the file refers to by their heading and does not repeat

Provides:
- The architect's fixed prompt and the built-in tools of its thread

Invariants:
- The architect gets no tool to edit files
- It changes only links of its own plan's goals, moves no goal and never changes what a plan asks for

Facts:
- The prompt gives it no seat in a message pool: what touches another plan goes into the graph, a contract or the decisions of `architect_done`
- Its factory tools are its row of `ROLES` (`src/agents/agent-roles.ts`), its answer format a TypeScript schema, never this file
- Its `bash` is Pi's built-in one, which `src/agents/thread-agent.ts` puts behind the read-only guard; it is not a server tool
- An engine thread's system prompt is the composed one, which holds this file's text; the shell rules come with it, not from the role file
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
