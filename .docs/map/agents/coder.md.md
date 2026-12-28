# `agents/coder.md`

General prompt and built-in tools of the coder agent, which builds one described change with its tests.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt: what done means, which tests to run and when an improvement is worth its complexity

Facts:
- It holds only what is special to the coder: the rules on asking, writing files and handing over are not in it, so a run with the definition alone goes without them

## Directory

- [`agents/`](../agents.md)
