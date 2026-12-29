# `skills/analyze-factory/open-measurements.md`

Open questions about the agent factory that only later records can answer, each with its baseline and query.

An evaluation round of the factory reads it first, closes the entries that are answerable and adds what a later round has to measure.

Consumes:
- `frames.py` and the stored factory records after a full export
- Wave logs, scout folders and Pi session transcripts for figures the records lack
- `.docs/evaluation.md` for the form of an entry

Provides:
- Entries with state, way of counting, baseline, earliest date and result
- A shared block that defines the compared sides of waves around one plan's landing

Facts:
- The entries on the plan `factory-round-2026-12-28` need the round's block run first with `LANDED` set to the plan's landing commit; it raises below 40 waves on that version
- A wave is on the plan's version only when each of its releases has that commit as an ancestor: landing alone is not enough, a release must be promoted
- The later blocks use names the first block defines (`sides`, `of_side`)

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)
