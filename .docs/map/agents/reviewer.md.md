# `agents/reviewer.md`

General prompt of the reviewer agent: the standards it judges a change against and how it rates what it finds.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt, with the meaning of blocker, major and minor
- The rule that a blocker or major finding carries its failing scenario or concrete cost and its smallest fix, each in its own verdict field where the verdict has `claim`, `failing_scenario` and `fix`; the verdict's schema is not in this file

## Directory

- [`agents/`](../agents.md)
