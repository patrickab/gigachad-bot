# `skills/analyze-factory/open-measurements.md`

Open questions about the agent factory that only later records can answer, each with its baseline and query.

An evaluation round of the factory reads it first, closes the entries that are answerable and adds what a later round has to measure.

Consumes:
- `frames.py` and the stored factory records after a full export
- Wave logs, task logs and inboxes, scout folders, run facts, `thread.json` records and Pi session transcripts for figures the records lack
- The blocks of `sections/reviews.md` for the entries on review findings and judged translations
- `factory plans.report` for the commit a round's plan landed as
- A git checkout that holds the landing commits, the releases the records name and the commits waves began with
- `factory/gates.sh --again <file>`, to time single test files of failed landing runs
- `.docs/evaluation.md` for the form of an entry

Provides:
- Entries with state, way of counting, baseline, earliest date and result
- Per round, a shared block that its entries' blocks build on: compared sides of waves around one plan's landing, or a filter for tasks and sessions that ran on a release holding the plan

Facts:
- The round of `factory-round-2026-12-28` names its plan's landing as two commits, one from before master's history was rewritten; a wave is on the plan's version when each of its releases has one of them as an ancestor
- Its block stops with an error below 40 such waves, and when git does not know a commit or release
- The round of `factory-round-2027-01-01` has its own block, which stops until `ROUND_LANDED` is set to the plan's landing commit; its text speaks of the next two entries, but the three after them (refused orchestrator calls, refused `coder_done` calls, failing landing runs) build on it too
- The blocks on refused calls match the factory's refusal texts and one copies its finding-number pattern (`src/agents/context-map.ts`): a change of either there needs the block changed
- The entry on failing landing runs judges a wave to be on the plan's version by the commit its branch began with, not by its releases, as `factory/gates.sh` comes from the repository
- That entry's block only lists the failed runs: which `rerun:` test files count is judged by hand under the rules below it
- For a baseline of the two runner-fault entries, the `assert` line is deleted, `select` takes everything and the period is limited by hand: task logs by their first runner start, transcripts by the date in their file name
- Landing alone puts nothing on a plan's version where releases decide it: a release that holds it must be promoted
- Later blocks use names their round's first block defines

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)
