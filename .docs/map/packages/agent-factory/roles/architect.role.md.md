# `packages/agent-factory/roles/architect.role.md`

Prompt and built-in tools of the architect, the agent that defines the interfaces between a plan's parts.

A plan consists of specifications, each built by its own wave (a set of tasks on one branch). Where the plan's record asks for an architect, which is off by default, it runs before those waves are orchestrated and writes contracts, the agreed interfaces between them, so that all can be built in parallel. It ends with its decisions and, per specification, which contracts it provides and consumes.

Consumes:
- Model and thinking level from the factory at each run
- A brief with the plan, its specifications, the map's index and the existing contracts

Provides:
- The architect's fixed prompt and the built-in tools of its thread

Invariants:
- The architect gets no tool to edit files; contracts are the only thing it writes

Facts:
- Its factory tools are its row of `ROLES` (`src/agents/agent-roles.ts`), its answer format a TypeScript schema, never this file
- Its `bash` is Pi's built-in one, which `src/agents/thread-agent.ts` puts behind the read-only guard; it is not a server tool
- An engine thread's system prompt is the composed one, which holds this file's text; the shell rules come with it, not from the role file
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
