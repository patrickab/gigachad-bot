# `skills/analyze-factory/sections/waiting.md`

Part of the factory analysis skill on where wall time goes: queues, gate runs and waits.

Consumes:
- The `waves`, `gates` and `tasks` frames of `frames.py` and `factory insights`

Provides:
- Queries for wall time by part, gate queue and run hours and start-to-merge time, with dated baselines

Facts:
- `orchestrating` is only agent time before a wave's first coder or documenter, not the orchestrators' share
- Parts of a task's time overlap, and older waves lack some of them
- The machine is shared with the user's sessions, so a slow hour is no regression

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
