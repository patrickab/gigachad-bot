# `agents/scout.md`

General prompt and read-only tools of the scout agent, which answers one concern about a codebase with a report.

Consumes:
- harness-bridge's agent file format

Provides:
- The agent's description, tools and general prompt: result and answers come first, unless the brief names a form for the report

Facts:
- The report's sections are not set here; the factory's scout protocol names them

## Directory

- [`agents/`](../agents.md)
