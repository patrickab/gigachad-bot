# `skills/analyze-performance/SKILL.md`

Skill for measuring gigachad's speed and data use and finding what makes it slow or stuttering.
Entry: Skill `analyze-performance`, where an analysis of the app's speed starts

It points to the section file for the part of the app in question, gives the report commands to start from and says how to measure a change.

Consumes:
- The records and commands of `perf/`, with `perf/README.md` as their reference
- `.docs/evaluation.md` for the terms and form of an evaluation round

Provides:
- The way into the section files and the duties of a round with `open-measurements.md`
- The rule for a change: same measurement before and after, reverted without a measured gain

Facts:
- In a worktree use `uv run --no-sync`: a plain `uv run` replaces the small `.venv` with a full copy
- Benchmarks cannot measure production, which answers 401 without a Tailscale identity: use its records
- Preview records come from sample data and say nothing about speed

## Directory

- [`skills/analyze-performance/`](../analyze-performance.md)
