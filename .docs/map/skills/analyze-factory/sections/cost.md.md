# `skills/analyze-factory/sections/cost.md`

Part of the factory analysis skill on why cost per merged task changed, by role and model.

It goes from the role that moved, over whether the rise lasts and whether price or volume caused it, into that role.

Consumes:
- The frames of `frames.py` and `factory insights`

Provides:
- An ordered method with queries, dated baselines per role and the source files that compute costs

Facts:
- The insights summary names only the dearest and cheapest model of a role, so the most used one can be missing
- A wave has one reviewer and one orchestrator: compare them per merged task, not per agent
- A dear model gets the hard tasks, so its cost per task compares no models

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
