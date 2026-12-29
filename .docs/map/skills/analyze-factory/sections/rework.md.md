# `skills/analyze-factory/sections/rework.md`

Part of the factory analysis skill on redone work and quality, to be read before proposing any saving.

Consumes:
- The `tasks`, `agents`, `gates` and `reviews` frames of `frames.py`

Provides:
- Queries for extra rounds by cause, review verdicts and failed gate runs
- The user's quality limits for undoing a change of the plan `factory-lean`
- Dated baselines and the source files that open rounds

Facts:
- "Sent back" counts cheap map upkeep rounds: split by cause
- `ledToChange` only means the next round changed a named file, which does not prove the review's worth
- Fewer rejections can mean a weaker review, not better code

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
