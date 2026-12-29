# `skills/analyze-factory/SKILL.md`

Skill for analyzing where the agent factory wastes money and time, and for judging its reviews.
Entry: Skill `analyze-factory`, where an analysis of the factory's cost, time or review quality starts

It tells an agent how to get the recorded figures, which section file answers which concern, what misleads in every one and what a report holds.

Consumes:
- The stored factory records (Parquet) written by `perf.factory_export`, described in `perf/README.md`
- The `factory` command: insights, plan reports and release status
- `.docs/evaluation.md` for the terms and form of an evaluation round

Provides:
- The way into the section files under `sections/` and the duties of a round with `open-measurements.md`
- Traps that hold for every figure: what is not recorded, null is unknown, rows of several releases

Facts:
- The user's first rule: quality is not negotiable; judge by cost per merged task and propose no saving without the quality figures of `sections/rework.md`
- `factory insights` prints hundreds of KB as text and MB as JSON: cut it down in the same command
- Its baselines are dated and mostly predate the plan `factory-lean`: measure again before comparing

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)
