# `packages/agent-factory/roles/coder.role.md`

Sets up the coding and documentation agents when they run as engine threads: the tools they are given.

A task agent builds one change in its own git worktree. This file applies when the factory runs such agents in the Pi engine, a shared service, instead of in separate Pi processes. It has no prompt text: the thread gets the factory's composed system prompt, the same a Pi agent gets.

Consumes:
- Model and thinking level from the factory at each run

Provides:
- The built-in tools and the factory tools a task agent's thread is granted, among them writing files and a full shell

Invariants:
- It declares no answer format: a round ends with the agent's text
- It grants no `scout`: a Pi coder has none

Facts:
- One file serves both coder and documenter, so a tool added here reaches both
- A change to the coder's instructions belongs in `src/agents/prompts.ts`, not here
- The model named in the file is a placeholder the role file format requires, never the one used

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
