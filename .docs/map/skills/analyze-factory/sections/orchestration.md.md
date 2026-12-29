# `skills/analyze-factory/sections/orchestration.md`

Part of the factory analysis skill on what orchestrators cost beside the writing and reviewing of code.

An orchestrator is the agent that runs a wave of tasks and is resumed with its whole context for every event.

Consumes:
- The `agents` and `waves` frames of `frames.py` and `factory insights`

Provides:
- Queries for orchestrator share, wake-ups by reason and cost by wave size
- Dated baselines, ideas already ruled out and the source files that wake orchestrators

Facts:
- A turn without a recorded action is not proven waste: it may have made a decision or answered a coder
- The insights' `overhead` covers all time, adds undercounted scouts and holds no supervisor
- Ruled out: one orchestrator for several waves, and small waves merged only to save overhead

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
