# `agents/coder.md`

General prompt and built-in tools of the coder agent, which builds one described change with its tests.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt; the factory adds its protocol and factory tools

Facts:
- The definition asks for one report once the work is finished, handed over the way the agent is told, else as its last message; the factory's fields for it stand in `agents/contracts/coder-done.ts`

## Directory

- [`agents/`](../agents.md)
