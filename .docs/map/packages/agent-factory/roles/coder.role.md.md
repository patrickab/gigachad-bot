# `packages/agent-factory/roles/coder.role.md`

Sets up the coding and documentation agents when they run as engine threads: their tools and a short opening prompt.

A task agent builds one change in its own git worktree. This file applies when the factory runs such agents in the Pi engine, a shared service, instead of in separate Pi processes. It is kept short because the actual role instructions arrive with the first turn's briefing.

Consumes:
- Model and thinking level from the factory at each run
- The coder or documenter prompt from `src/agents/prompts.ts`, delivered in the first turn's briefing with the repository's rules and the map

Provides:
- The built-in and factory tools a task agent has, among them writing files and a full shell

Invariants:
- It declares no answer format: a round ends with the agent's text

Facts:
- One file serves both coder and documenter, so a tool added here reaches both
- A change to the coder's instructions belongs in the prompts module, not here
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
