# `skills/analyze-factory/SKILL.md`

Skill for analyzing where the agent factory wastes money and time, and for judging its reviews.
Entry: Skill `analyze-factory`, where an analysis of the factory's cost, time or review quality starts

It tells an agent how to get the recorded figures, which section file answers which concern, what misleads in every one and what a report holds. It is also the way from a commit or a line of code back to the goal, agents and recorded decisions behind it.

Consumes:
- The stored factory records (Parquet) written by `perf.factory_export`, described in `perf/README.md`
- The `factory` command: insights, plan reports, release status, and waves, tasks and goals for tracing a commit
- The factory's file of landed commits, which maps a commit to its wave, goals and sessions
- The map-use log, JSON lines the factory writes while agents run, which is not among the stored records
- `.docs/evaluation.md` for the terms and form of an evaluation round

Provides:
- The way into the section files under `sections/` and the duties of a round with `open-measurements.md`
- Where the map-use log lies and what its lines mean: who held or loaded which part of the repository map, at which level, in which run
- The steps from a line to its commit, its record and the agents and decisions behind it
- Traps that hold for every figure: what is not recorded, null is unknown, rows of several releases

Facts:
- The user's first rule: quality is not negotiable; judge by cost per merged task and propose no saving without the quality figures of `sections/rework.md`
- `factory insights` prints hundreds of KB as text and MB as JSON: cut it down in the same command
- Its baselines are dated and nearly all predate the plan `factory-lean`: measure again before comparing

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)
