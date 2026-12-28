# `agents/reviewer.md`

General prompt of the reviewer agent: the standards it judges a change against and how it rates what it finds.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt, with the standards a change is judged against
- How a structure or efficiency finding is rated high, medium or no finding
- When an improvement is not worth its complexity, which is a high finding

## Directory

- [`agents/`](../agents.md)
