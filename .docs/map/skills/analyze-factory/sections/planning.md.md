# `skills/analyze-factory/sections/planning.md`

Part of the factory analysis skill on how well specifications were cut into tasks.

Consumes:
- The `agents` and `waves` frames of `frames.py`, `factory insights` and `factory plans.report`

Provides:
- Queries for dependency chains, parallelism and specification cost, with how to read them and dated baselines

Facts:
- A long chain can be right, and `tasksCut` leaves out fix tasks from reviews and conflicts
- A specification served by several waves counts whole in each: do not sum them

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
