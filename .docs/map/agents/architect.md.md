# `agents/architect.md`

General prompt and built-in tools of the architect agent, which writes a plan's contracts and keeps plan links few.

The architect works before a plan is built: it defines the interfaces between the plan's specifications and towards other open plans, so that as much as possible is built at the same time, and answers for the architecture of the whole codebase.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt; the factory adds its protocol and factory tools

Facts:
- The prompt forbids changing a goal's text, scope or repository and leaves contradicting goals to the owner

## Directory

- [`agents/`](../agents.md)
