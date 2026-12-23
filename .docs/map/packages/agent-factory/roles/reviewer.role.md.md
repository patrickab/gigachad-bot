# `packages/agent-factory/roles/reviewer.role.md`

Prompt, tools and answer format of the agent that reviews changes for the factory

Its body holds the standing rules every factory and workspace review judges by, so a single request only names what is special to it. They cover correctness, tests, structure and efficiency, and say which structural problems may reject a change.

Consumes:
- The factory passes model and thinking per run; defaults.model only satisfies the role file format

Provides:
- The reviewer's standing rules, tool list and verdict handoff schema

Invariants:
- The handoff schema stays identical to VERDICT_PARAMS in packages/agent-factory/src/pi/reviewer-tool.ts
- Only blocker and major findings reject; a structure or efficiency finding is major only with a named concrete cost and a better design

## Directory

- [`packages/agent-factory/roles/`](../roles.md)
