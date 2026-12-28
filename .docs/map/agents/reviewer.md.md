# `agents/reviewer.md`

General prompt of the reviewer agent: the standards it judges a change against and how it rates what it finds.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt, with the standards a change is judged against
- How a structure or efficiency finding is rated major, minor or no finding
- The rule that a blocker or major finding carries its failing scenario or concrete cost and its smallest fix; which verdict fields hold them is not said in this file

## Directory

- [`agents/`](../agents.md)
