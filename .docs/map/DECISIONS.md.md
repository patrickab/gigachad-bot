# `DECISIONS.md`

Generated log of the decisions behind the agent factory, memory store and repository map, with their reasons.

Rendered from the decision log of a factory brainstorm (the place where the owner and the supervising agent shape a plan). It tells why the factory's planning, reviewing, notices, plan cards and stores work the way they do.

Consumes:
- The decision log of the plan's brainstorm, its only source

Provides:
- The reason behind factory behaviour that reads as arbitrary in the code

Invariants:
- Never edited here: a decision is changed in the brainstorm

Facts:
- Later entries overrule earlier ones without marking them: decision-28 replaces decision-2 for the map, decision-24 drops the planner of decision-10, decision-14 replaces the collapsing of decision-11
- Not refreshed by landings: decision-101 ends the commit of this file at landing and decision-126 calls it a stale copy, so check an entry against the code before relying on it
- Several entries repeat under a second number (decision-80, 92 and 99, for example)
- The paths ~/git/agent-factory-dev, ~/git/memory-store and ~/git/repo-map name former repositories; that code lives under packages/ according to AGENTS.md

## Directory

- [`.`](../module-map.md)
